#!/usr/bin/env python3
"""Colab Run C: Key-Centered LOST & TokenCut + Fixed Center-Box Baselines.

Directly addresses the reviewer's RALR baseline checks:
  1. Fixed center-box baseline (zero model inference! Evaluates standard 50%-area center box
     [0.146, 0.146, 0.854, 0.854] and 64%-area [0.10, 0.10, 0.90, 0.90] on the exact
     center-cropped 14x14 evaluation boxes of ImageNet-1K, VOC07, VOC12, COCO20k, and CUB).
  2. Key-centered LOST and Key-centered TokenCut (subtracting per-image mean patch key
     before computing L2-normalized cosine affinity) across all 11 non-MAE Zoo-12 models on
     full VOC07 (5,011), VOC12 (11,540), and COCO20k (19,817) on the matched 14x14 grid.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval import metrics as M
from eval.preprocess import (
    build_image_transform,
    load_imagenet_val_pilot_split,
    transform_box_resize_center_crop,
)
from ralr import discovery as D
from scripts.run_discovery_benchmarks import load_coco20k, load_voc_trainval
from scripts.run_pilot_m1_m2 import _git_sha, load_pilot_model, resolve_model_ids


def _box_iou_max(pred_box: tuple[float, float, float, float], gt_boxes: list[tuple[float, float, float, float]]) -> float:
    x1, y1, x2, y2 = pred_box
    area_p = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    best = 0.0
    for gx1, gy1, gx2, gy2 in gt_boxes:
        ix1, iy1 = max(x1, gx1), max(y1, gy1)
        ix2, iy2 = min(x2, gx2), min(y2, gy2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area_g = max(0.0, gx2 - gx1) * max(0.0, gy2 - gy1)
        union = area_p + area_g - inter
        iou = inter / union if union > 0 else 0.0
        if iou > best:
            best = iou
    return best


def eval_center_box_corloc(gt_boxes_list: list[list[tuple[float, float, float, float]]], target_size: int = 224) -> dict:
    """Evaluate fixed parameter-free center boxes (50%-area and 64%-area) on transformed GT boxes."""
    out = {}
    for label, frac in (("center_50pct_area", 0.7071), ("center_64pct_area", 0.80)):
        margin = 0.5 * (1.0 - frac) * target_size
        cbox = (margin, margin, target_size - margin, target_size - margin)
        hits = [1.0 if _box_iou_max(cbox, gts) >= 0.5 else 0.0 for gts in gt_boxes_list]
        out[label] = {
            "n_images": len(hits),
            "corloc_05_pct": round(100.0 * float(np.mean(hits)), 2),
        }
    return out


def _load_voc_samples(voc_root: Path):
    items = D.load_voc07_trainval(voc_root)
    return items


@torch.no_grad()
def run_centered_discovery_one_model(
    model_id: str,
    image_paths: list[Path],
    gt_boxes_orig: list[list[tuple[float, float, float, float]]],
    orig_whs: list[tuple[int, int]],
    device: torch.device,
    weights_cache: Path,
    batch_size: int = 32,
    smoke_random: bool = False,
) -> dict:
    t0 = time.perf_counter()
    adapter, model, mean, std, target_size = load_pilot_model(model_id, device, weights_cache, smoke_random=smoke_random)
    tf = build_image_transform(target_size, mean, std)
    last_l = adapter.n_blocks(model) - 1
    patch_size = 14 if target_size == 196 else 16
    grid = (14, 14)

    # Transform GT boxes to center-cropped target_size frame
    gt_transformed = []
    for gts, (ow, oh) in zip(gt_boxes_orig, orig_whs):
        t_gts = [transform_box_resize_center_crop(b, ow, oh, target_size) for b in gts]
        gt_transformed.append(t_gts)

    hits_lost_raw, hits_lost_ctr, hits_tc_raw, hits_tc_ctr = [], [], [], []
    n = len(image_paths)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        xs = []
        for p in image_paths[start:end]:
            with Image.open(p) as im:
                xs.append(tf(im.convert("RGB")))
        xb = torch.stack(xs, dim=0).to(device)
        if adapter.family == "timm_vit":
            layout = adapter.token_layout(model, xb)
            patch_idx = layout["patch_idx"]
            z = model.norm_pre(model.patch_drop(model._pos_embed(model.patch_embed(xb))))
            for l, blk in enumerate(model.blocks[: last_l + 1]):
                if l == last_l:
                    a = blk.attn
                    B, T, _ = z.shape
                    qkv = a.qkv(blk.norm1(z)).reshape(B, T, 3, a.num_heads, a.head_dim).permute(2, 0, 3, 1, 4)
                    _, k, _ = qkv.unbind(0)
                    k = a.k_norm(k)
                    # (B, N, H*d)
                    k_cat = k[:, :, patch_idx, :].transpose(1, 2).reshape(B, len(patch_idx), -1).float().cpu().numpy()
                else:
                    z = blk(z)
        else:
            vt = adapter._visual(model)
            layout = adapter.token_layout(model)
            patch_idx = layout["patch_idx"]
            z = vt.conv1(xb).reshape(xb.shape[0], vt.conv1.out_channels, -1).permute(0, 2, 1)
            cls_tok = vt.class_embedding.to(z.dtype).expand(z.shape[0], 1, -1)
            z = vt.ln_pre(vt.patch_dropout(torch.cat([cls_tok, z], dim=1) + vt.positional_embedding.to(z.dtype)))
            for l, blk in enumerate(vt.transformer.resblocks[: last_l + 1]):
                if l == last_l:
                    a = blk.attn
                    B, T, _ = z.shape
                    H, d = a.num_heads, a.head_dim
                    zn = blk.ln_1(z)
                    _, Wk, _ = a.in_proj_weight.chunk(3, dim=0)
                    _, bk, _ = a.in_proj_bias.chunk(3, dim=0)
                    k = (zn @ Wk.T + bk).reshape(B, T, H, d).transpose(1, 2)
                    k_cat = k[:, :, patch_idx, :].transpose(1, 2).reshape(B, len(patch_idx), -1).float().cpu().numpy()
                else:
                    z = blk(z)

        for bi in range(end - start):
            gts = gt_transformed[start + bi]
            k_raw = k_cat[bi]
            k_ctr = k_raw - k_raw.mean(axis=0, keepdims=True)
            hw = (target_size, target_size)

            b_lr = D.lost_box_from_keys(k_raw, grid, patch_size, hw)["box_xyxy"]
            b_lc = D.lost_box_from_keys(k_ctr, grid, patch_size, hw)["box_xyxy"]
            b_tr = D.tokencut_box_from_keys(k_raw, grid, patch_size, hw)["box_xyxy"]
            b_tc = D.tokencut_box_from_keys(k_ctr, grid, patch_size, hw)["box_xyxy"]

            hits_lost_raw.append(1.0 if _box_iou_max(b_lr, gts) >= 0.5 else 0.0)
            hits_lost_ctr.append(1.0 if _box_iou_max(b_lc, gts) >= 0.5 else 0.0)
            hits_tc_raw.append(1.0 if _box_iou_max(b_tr, gts) >= 0.5 else 0.0)
            hits_tc_ctr.append(1.0 if _box_iou_max(b_tc, gts) >= 0.5 else 0.0)

    return {
        "model_id": model_id,
        "n_images": n,
        "lost_raw_pct": round(100.0 * float(np.mean(hits_lost_raw)), 2),
        "lost_centered_pct": round(100.0 * float(np.mean(hits_lost_ctr)), 2),
        "tokencut_raw_pct": round(100.0 * float(np.mean(hits_tc_raw)), 2),
        "tokencut_centered_pct": round(100.0 * float(np.mean(hits_tc_ctr)), 2),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Key-centered LOST/TokenCut + fixed center-box baseline.")
    ap.add_argument("--dataset", choices=["imagenet_1k", "voc07", "voc12", "coco20k"], required=True)
    ap.add_argument("--data_root", required=True, help="VOCdevkit root, COCO train2014 images dir, or IN1K val images dir")
    ap.add_argument("--imagenet_xml_dir", default=None)
    ap.add_argument("--coco_instances_json", default=None)
    ap.add_argument("--coco20k_id_file", default=None)
    ap.add_argument("--split_file", default=str(REPO_ROOT / "configs" / "splits" / "imagenet_val_pilot_1000_seed0.txt"))
    ap.add_argument("--models", default="zoo12_no_mae", help="Comma-separated IDs or 'zoo12_no_mae'")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--weights_cache_dir", default=str(Path.home() / ".cache" / "queryblind_weights"))
    ap.add_argument("--center_box_only", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke_random", action="store_true")
    args = ap.parse_args(argv)

    root = Path(args.data_root)
    image_paths, gt_boxes_orig, orig_whs = [], [], []
    if args.dataset == "imagenet_1k":
        samples = load_imagenet_val_pilot_split(root, Path(args.imagenet_xml_dir), n_images=1000, seed=0, split_file=Path(args.split_file))
        for s in samples:
            with Image.open(s.image_path) as im:
                ow, oh = im.size
            image_paths.append(s.image_path)
            gt_boxes_orig.append(list(s.boxes_0based))
            orig_whs.append((ow, oh))
    elif args.dataset in ("voc07", "voc12"):
        year = "2007" if args.dataset == "voc07" else "2012"
        items = load_voc_trainval(root, year=year)
        for it in items:
            image_paths.append(Path(it["image_path"]))
            gt_boxes_orig.append([tuple(b) for b in it["gt_boxes"]])
            orig_whs.append((int(it["xml_w"]), int(it["xml_h"])))
    elif args.dataset == "coco20k":
        items = load_coco20k(root, args.coco_instances_json, coco20k_id_file=args.coco20k_id_file)
        for it in items:
            image_paths.append(Path(it["image_path"]))
            gt_boxes_orig.append([tuple(b) for b in it["gt_boxes"]])
            orig_whs.append((int(it["xml_w"]), int(it["xml_h"])))

    gt_224 = [[transform_box_resize_center_crop(b, ow, oh, 224) for b in gts] for gts, (ow, oh) in zip(gt_boxes_orig, orig_whs)]
    center_res = eval_center_box_corloc(gt_224, target_size=224)
    print(f"[{args.dataset} | N={len(image_paths)}] Center-box baselines: {center_res}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_dir = out_dir / "per_model"
    per_dir.mkdir(parents=True, exist_ok=True)

    models_res = {}
    if not args.center_box_only:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.models.strip() == "zoo12_no_mae":
            model_ids = [m for m in resolve_model_ids("zoo12") if "mae" not in m]
        else:
            model_ids = [m.strip() for m in args.models.split(",") if m.strip()]
        for mid in model_ids:
            ckpt = per_dir / f"{mid}.json"
            if args.resume and ckpt.exists():
                models_res[mid] = json.loads(ckpt.read_text())
                continue
            r = run_centered_discovery_one_model(
                mid, image_paths, gt_boxes_orig, orig_whs, device, Path(args.weights_cache_dir),
                batch_size=args.batch_size, smoke_random=args.smoke_random,
            )
            models_res[mid] = r
            ckpt.write_text(json.dumps(r, indent=2))
            print(
                f"  {mid:32s} | LOST raw->{r['lost_raw_pct']:.1f}% ctr->{r['lost_centered_pct']:.1f}% | "
                f"TCut raw->{r['tokencut_raw_pct']:.1f}% ctr->{r['tokencut_centered_pct']:.1f}%",
                flush=True,
            )

    payload = {
        "git_sha": _git_sha(),
        "dataset": args.dataset,
        "n_images": len(image_paths),
        "center_box": center_res,
        "models": models_res,
    }
    out_p = out_dir / f"{args.dataset}_centered_and_centerbox.json"
    out_p.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print("=== COPY THIS JSON BACK ===")
    print(json.dumps(payload, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
