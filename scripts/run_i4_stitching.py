#!/usr/bin/env python3
"""Runner for Intervention I4 — Closed-Form Linear Layer Stitching (Methodology Guide §6, pp. 17-18).

Implements the exact Guide §6 protocol:
  * Fits a shared-across-tokens closed-form ridge linear map (W, b) via 5-fold image-level CV
    over lambda in {1e-3..1e3} strictly on an unlabelled TRAIN split (e.g., 10k ImageNet train).
  * Evaluates strictly on a disjoint ImageNet VAL split (1k or 10k).
  * Reports BOTH directions (A -> B and B -> A) across depth layers (default: 2, 5, 7, 8, 9, 10
    for 12-block ViTs) on the matched 14x14 spatial grid.
  * Runs all 3 mandatory Guide §6 controls:
      1. identity    (A -> A upper bound)
      2. shuffled    (image-permuted A -> B lower bound)
      3. random_init (untrained randomly initialized ViT of A's architecture -> B honest floor)
  * Computes primary Guide §6 read-out: transplant depth (layer fraction where stitched box-AUC
    recovers >= 90% of target model B's clean box-AUC).

Resumable per (pair, layer) (`--resume`) and supports `--smoke_random` for local CPU testing.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.metrics import box_auc, corloc, otsu_box
from eval.preprocess import (
    build_image_transform,
    get_transformed_imagenet_gt_mask,
    load_imagenet_val_pilot_split,
)
from interventions.forward_ops import forward_to_block_input
from interventions.i4_stitching import (
    DEFAULT_RIDGE_GRID,
    StreamingRidgeCVFitter,
    compute_transplant_depth,
    extract_matched_tokens,
    forward_stitched_tail,
)
from measures._common import upsample_map_bilinear
from scripts.run_pilot_m1_m2 import _git_sha, load_pilot_model

# Default cross-objective stitching pairs (both directions A->B and B->A evaluated automatically)
DEFAULT_STITCH_PAIRS = (
    "dino_vits16:deit3_small_patch16_224",
    "dino_vits16:openclip_vitb16",
    "dinov2_vitb14:openclip_vitb16",
    "ibot_vits16:deit3_small_patch16_224_in21k",
)
DEFAULT_LAYERS_12 = (2, 5, 7, 8, 9, 10)


def _iter_image_paths(paths: list[Path], transform, batch_size: int):
    for start in range(0, len(paths), batch_size):
        chunk = paths[start : start + batch_size]
        imgs = [transform(Image.open(p).convert("RGB")) for p in chunk]
        yield torch.stack(imgs, dim=0)


def _load_unlabelled_train_paths(train_dir: str, split_file: str | None, n_train: int, seed: int = 0) -> list[Path]:
    root = Path(train_dir)
    exts = (".JPEG", ".jpg", ".jpeg", ".png", ".webp")
    if split_file and Path(split_file).exists():
        lines = [ln.strip() for ln in Path(split_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
        # Build fast stem index only if any line lacks a direct file match
        stem_index: dict[str, Path] | None = None
        paths: list[Path] = []
        for ln in lines:
            p = Path(ln) if Path(ln).is_absolute() else (root / ln)
            if p.is_file():
                paths.append(p)
                continue
            found = None
            for ext in exts:
                cand = root / f"{ln}{ext}"
                if cand.is_file():
                    found = cand
                    break
            if found is None:
                if stem_index is None:
                    ext_set = {e.lower() for e in exts}
                    stem_index = {q.stem: q for q in root.rglob("*") if q.suffix.lower() in ext_set}
                found = stem_index.get(Path(ln).stem)
            if found is not None:
                paths.append(found)
        if not paths:
            raise FileNotFoundError(f"No images from split_file={split_file} found under {train_dir}")
        return paths[:n_train]
    # Deterministic sorted scan + seed=0 subsample if no split file provided
    ext_set = {e.lower() for e in exts}
    all_imgs = sorted(p for p in root.rglob("*") if p.suffix.lower() in ext_set)
    if not all_imgs:
        raise FileNotFoundError(f"No images found under {train_dir}")
    rng = np.random.default_rng(int(seed))
    k = min(int(n_train), len(all_imgs))
    idx = np.sort(rng.choice(len(all_imgs), size=k, replace=False))
    return [all_imgs[int(i)] for i in idx]


@torch.no_grad()
def _forward_collect_block_inputs(
    adapter, model, x: torch.Tensor, target_blocks: Sequence[int]
) -> tuple[dict[int, torch.Tensor], dict]:
    """Single-pass stem + blocks collecting residual stream entering each block in `target_blocks`."""
    wanted = set(int(b) for b in target_blocks)
    max_b = max(wanted) if wanted else 0
    collected: dict[int, torch.Tensor] = {}

    if adapter.family == "timm_vit":
        layout = adapter.token_layout(model, x)
        z = model.patch_embed(x)
        z = model._pos_embed(z)
        z = model.patch_drop(z)
        z = model.norm_pre(z)
        if 0 in wanted:
            collected[0] = z
        for b_idx, blk in enumerate(model.blocks[:max_b]):
            z = blk(z)
            next_b = b_idx + 1
            if next_b in wanted:
                collected[next_b] = z
        return collected, layout

    if adapter.family == "open_clip_vit":
        vt = adapter._visual(model)
        layout = adapter.token_layout(model)
        z = vt.conv1(x).reshape(x.shape[0], vt.conv1.out_channels, -1).permute(0, 2, 1)
        cls = vt.class_embedding.to(z.dtype).expand(z.shape[0], 1, -1)
        z = torch.cat([cls, z], dim=1) + vt.positional_embedding.to(z.dtype)
        z = vt.patch_dropout(z)
        z = vt.ln_pre(z)
        if 0 in wanted:
            collected[0] = z
        for b_idx, blk in enumerate(vt.transformer.resblocks[:max_b]):
            z = blk(z)
            next_b = b_idx + 1
            if next_b in wanted:
                collected[next_b] = z
        return collected, layout

    raise NotImplementedError(f"_forward_collect_block_inputs not implemented for family={adapter.family!r}")


@torch.no_grad()
def run_stitch_direction(
    src_id: str,
    dst_id: str,
    layers: list[int],
    train_paths: list[Path],
    val_samples,
    device: torch.device,
    weights_cache_dir: Path,
    *,
    batch_size: int = 32,
    n_folds: int = 5,
    src_random_init: bool = False,
    smoke_random: bool = False,
) -> dict:
    """Fit 5-fold CV ridge stitch from src_id block l -> dst_id block l+1 and evaluate on val."""
    t0 = time.perf_counter()
    adapter_a, model_a, mean_a, std_a, res_a = load_pilot_model(
        src_id, device, weights_cache_dir, smoke_random=(smoke_random or src_random_init)
    )
    adapter_b, model_b, mean_b, std_b, res_b = load_pilot_model(
        dst_id, device, weights_cache_dir, smoke_random=smoke_random
    )

    tf_a = build_image_transform(res_a, mean_a, std_a)
    tf_b = build_image_transform(res_b, mean_b, std_b)
    n_blocks_b = adapter_b.n_blocks(model_b)

    # Precompute val GT masks & boxes at target resolution res_b
    val_paths = [Path(s.image_path) for s in val_samples]
    gt_masks, gt_boxes = [], []
    for s in val_samples:
        with Image.open(s.image_path) as im:
            orig_w, orig_h = im.size
        m, bs = get_transformed_imagenet_gt_mask(s, orig_w, orig_h, res_b)
        gt_masks.append(m)
        gt_boxes.append(bs)

    # Compute target model B's clean baseline box-AUC & Otsu CorLoc
    clean_aucs, clean_boxes = [], []
    for xb in _iter_image_paths(val_paths, tf_b, batch_size):
        xb = xb.to(device)
        zb0, layout_b = forward_to_block_input(adapter_b, model_b, xb, target_block=0)
        from interventions.forward_ops import forward_from_block_with_interventions
        out_clean = forward_from_block_with_interventions(adapter_b, model_b, zb0, layout_b, start_block=0)
        wmap = out_clean["last_weighted_map"].cpu().numpy()
        gh, gw = layout_b["grid"]
        start_idx = len(clean_aucs)
        for bi in range(wmap.shape[0]):
            m_up = upsample_map_bilinear(wmap[bi].reshape(gh, gw), (res_b, res_b))
            clean_aucs.append(box_auc(m_up, gt_masks[start_idx + bi]))
            clean_boxes.append(otsu_box(m_up)[0])
    target_clean_auc = float(np.nanmean(clean_aucs))
    target_clean_otsu, _ = corloc(clean_boxes, gt_boxes, iou_thresh=0.5)

    # Evaluate all stitch layers l in ONE pass over train_paths and ONE pass over val_paths (~6x faster!)
    valid_layers = [int(l) for l in layers if int(l) + 1 < n_blocks_b]
    target_blocks = [l + 1 for l in valid_layers]
    same_model = (src_id == dst_id) and (not src_random_init)

    # 1. Fit closed-form 5-fold CV ridge maps for ALL layers strictly on TRAIN split in one pass
    fitters: dict[int, StreamingRidgeCVFitter] = {}
    for start in range(0, len(train_paths), batch_size):
        chunk = train_paths[start : start + batch_size]
        imgs_pil = [Image.open(p).convert("RGB") for p in chunk]
        xa = torch.stack([tf_a(im) for im in imgs_pil], dim=0).to(device)
        za_dict, layout_a = _forward_collect_block_inputs(adapter_a, model_a, xa, target_blocks)
        if same_model:
            zb_dict, layout_b = za_dict, layout_a
        else:
            xb = torch.stack([tf_b(im) for im in imgs_pil], dim=0).to(device)
            zb_dict, layout_b = _forward_collect_block_inputs(adapter_b, model_b, xb, target_blocks)

        for l in valid_layers:
            l_next = l + 1
            ta = extract_matched_tokens(za_dict[l_next], layout_a)
            tb = extract_matched_tokens(zb_dict[l_next], layout_b)
            if l not in fitters:
                fitters[l] = StreamingRidgeCVFitter(
                    d_in=ta.shape[-1], d_out=tb.shape[-1], n_folds=n_folds, lambda_grid=DEFAULT_RIDGE_GRID, seed=0
                )
            fitters[l].update(ta, tb)

    stitch_maps = {l: fitters[l].fit() for l in valid_layers}

    # 2. Evaluate strictly on VAL split (normal stitch + shuffled lower-bound control) in one image pass
    aucs_norm_by_l: dict[int, list[float]] = {l: [] for l in valid_layers}
    boxes_norm_by_l: dict[int, list] = {l: [] for l in valid_layers}
    aucs_shuf_by_l: dict[int, list[float]] = {l: [] for l in valid_layers}
    boxes_shuf_by_l: dict[int, list] = {l: [] for l in valid_layers}

    for start in range(0, len(val_paths), batch_size):
        chunk = val_paths[start : start + batch_size]
        imgs_pil = [Image.open(p).convert("RGB") for p in chunk]
        xa = torch.stack([tf_a(im) for im in imgs_pil], dim=0).to(device)
        za_dict, layout_a = _forward_collect_block_inputs(adapter_a, model_a, xa, target_blocks)
        if same_model:
            zb_dict, layout_b = za_dict, layout_a
        else:
            xb = torch.stack([tf_b(im) for im in imgs_pil], dim=0).to(device)
            zb_dict, layout_b = _forward_collect_block_inputs(adapter_b, model_b, xb, target_blocks)
        gh, gw = layout_b["grid"]

        for l in valid_layers:
            l_next = l + 1
            ta = extract_matched_tokens(za_dict[l_next], layout_a)
            zb_in = zb_dict[l_next]
            sm = stitch_maps[l]
            out_n = forward_stitched_tail(
                adapter_b, model_b, zb_in, layout_b, ta, sm, start_block_b=l_next, control_mode="normal"
            )
            out_s = forward_stitched_tail(
                adapter_b, model_b, zb_in, layout_b, ta, sm, start_block_b=l_next, control_mode="shuffled", seed=start
            )
            wn = out_n["last_weighted_map"].cpu().numpy()
            ws = out_s["last_weighted_map"].cpu().numpy()
            for bi in range(wn.shape[0]):
                mn_up = upsample_map_bilinear(wn[bi].reshape(gh, gw), (res_b, res_b))
                ms_up = upsample_map_bilinear(ws[bi].reshape(gh, gw), (res_b, res_b))
                aucs_norm_by_l[l].append(box_auc(mn_up, gt_masks[start + bi]))
                boxes_norm_by_l[l].append(otsu_box(mn_up)[0])
                aucs_shuf_by_l[l].append(box_auc(ms_up, gt_masks[start + bi]))
                boxes_shuf_by_l[l].append(otsu_box(ms_up)[0])

    by_layer = {}
    layer_fracs = []
    stitched_aucs = []
    for l in valid_layers:
        stitch_map = stitch_maps[l]
        auc_n = float(np.nanmean(aucs_norm_by_l[l]))
        otsu_n, _ = corloc(boxes_norm_by_l[l], gt_boxes, iou_thresh=0.5)
        auc_s = float(np.nanmean(aucs_shuf_by_l[l]))
        otsu_s, _ = corloc(boxes_shuf_by_l[l], gt_boxes, iou_thresh=0.5)
        l_frac = float((l + 1) / n_blocks_b)

        layer_fracs.append(l_frac)
        stitched_aucs.append(auc_n)
        by_layer[f"l{l}"] = {
            "layer": int(l),
            "layer_frac": l_frac,
            "best_lambda": stitch_map.best_lambda,
            "best_cv_r2": stitch_map.best_cv_r2,
            "stitched_box_auc": auc_n,
            "recovery_ratio": float(auc_n / max(target_clean_auc, 1e-12)),
            "stitched_otsu_corloc": otsu_n,
            "shuffled_box_auc": auc_s,
            "shuffled_otsu_corloc": otsu_s,
        }

    transplant = compute_transplant_depth(layer_fracs, stitched_aucs, target_clean_auc, threshold_ratio=0.90)
    return {
        "src_model": src_id,
        "dst_model": dst_id,
        "src_random_init": bool(src_random_init),
        "n_train": len(train_paths),
        "n_val": len(val_samples),
        "target_clean_box_auc": target_clean_auc,
        "target_clean_otsu_corloc": target_clean_otsu,
        "by_layer": by_layer,
        "transplant_depth_90pct": transplant,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def format_markdown(results: dict[str, dict]) -> str:
    lines = [
        "# Intervention I4 — Closed-Form Linear Layer Stitching (5-Fold CV Ridge)",
        "",
        "| Run Key | Direction | Target Clean AUC | Best Stitched AUC (Layer) | Max Recovery | 90% Transplant Depth | Shuffled Floor AUC |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for key, r in results.items():
        bl = r["by_layer"]
        best_l = max(bl.keys(), key=lambda k: bl[k]["stitched_box_auc"]) if bl else None
        best_auc = bl[best_l]["stitched_box_auc"] if best_l else float("nan")
        shuf_auc = bl[best_l]["shuffled_box_auc"] if best_l else float("nan")
        td = r["transplant_depth_90pct"]
        td_s = f"{td['interpolated_layer_frac']:.2f}" if td["interpolated_layer_frac"] is not None else "Not reached"
        tag = " (rand-init)" if r["src_random_init"] else ""
        lines.append(
            f"| `{key}` | `{r['src_model']}{tag}` → `{r['dst_model']}` | {r['target_clean_box_auc']:.3f} | "
            f"{best_auc:.3f} ({best_l}) | {100*td['max_recovery_ratio']:.1f}% | {td_s} | {shuf_auc:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Intervention I4: Closed-Form Linear Layer Stitching.")
    ap.add_argument("--train_images_dir", required=True, help="Unlabelled ImageNet train images directory")
    ap.add_argument("--train_split_file", default=None, help="Optional fixed 10k ImageNet train split file")
    ap.add_argument("--n_train", type=int, default=10000, help="Number of train images for ridge fit (Guide: 10,000)")
    ap.add_argument("--val_images_dir", required=True, help="ImageNet val images directory")
    ap.add_argument("--imagenet_xml_dir", required=True, help="ImageNet val XML bounding boxes directory")
    ap.add_argument("--val_split_file", default=str(REPO_ROOT / "configs" / "splits" / "imagenet_pilot_1000_seed0.txt"))
    ap.add_argument("--pairs", default=",".join(DEFAULT_STITCH_PAIRS), help="Comma-separated A:B pairs (both dirs run)")
    ap.add_argument("--layers", default=",".join(str(x) for x in DEFAULT_LAYERS_12))
    ap.add_argument("--out_dir", default="results/i4_stitching")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--limit_val", type=int, default=None)
    ap.add_argument("--weights_cache_dir", default=str(Path.home() / ".cache" / "queryblind_weights"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke_random", action="store_true")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    runs_dir = out_dir / "per_run"
    runs_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_paths = _load_unlabelled_train_paths(args.train_images_dir, args.train_split_file, args.n_train, seed=0)
    val_samples = load_imagenet_val_pilot_split(
        args.val_images_dir, args.imagenet_xml_dir, n_images=args.limit_val or 1000, seed=0, split_file=args.val_split_file
    )
    if args.limit_val is not None:
        val_samples = val_samples[: args.limit_val]
    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]

    # Build full schedule: both directions A->B & B->A + identity A->A & B->B + random-init control
    schedule = []
    seen_ident = set()
    seen_rand = set()
    for p in [s.strip() for s in args.pairs.split(",") if s.strip()]:
        a, b = p.split(":")
        schedule.append((f"{a}__to__{b}", a, b, False))
        schedule.append((f"{b}__to__{a}", b, a, False))
        if a not in seen_ident:
            schedule.append((f"identity__{a}", a, a, False))
            seen_ident.add(a)
        if b not in seen_ident:
            schedule.append((f"identity__{b}", b, b, False))
            seen_ident.add(b)
        if (a, b) not in seen_rand:
            schedule.append((f"randinit__{a}__to__{b}", a, b, True))
            seen_rand.add((a, b))

    results = {}
    for run_key, src_id, dst_id, is_rand in schedule:
        ckpt = runs_dir / f"{run_key}.json"
        if args.resume and ckpt.exists():
            print(f"[I4] Resuming {run_key}", flush=True)
            results[run_key] = json.loads(ckpt.read_text(encoding="utf-8"))
            continue
        print(f"[I4] Running {run_key} (train={len(train_paths)}, val={len(val_samples)}, layers={layers})...", flush=True)
        res = run_stitch_direction(
            src_id, dst_id, layers, train_paths, val_samples, device, Path(args.weights_cache_dir),
            batch_size=args.batch_size, src_random_init=is_rand, smoke_random=args.smoke_random,
        )
        results[run_key] = res
        tmp_c = ckpt.with_suffix(".json.tmp")
        tmp_c.write_text(json.dumps(res, indent=2), encoding="utf-8")
        tmp_c.replace(ckpt)

    payload = {
        "git_sha": _git_sha(),
        "n_train": len(train_paths),
        "n_val": len(val_samples),
        "layers": layers,
        "runs": results,
    }
    tmp_p = out_dir / "i4_stitching_report.json.tmp"
    tmp_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_p.replace(out_dir / "i4_stitching_report.json")

    md = format_markdown(results)
    (out_dir / "summary_i4_stitching.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    return payload


if __name__ == "__main__":
    main()
