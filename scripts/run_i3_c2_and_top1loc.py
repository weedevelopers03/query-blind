#!/usr/bin/env python3
"""Runner for Intervention I3 (Test-Time Registers), M4 Condition C2, & Training-Free Top-1 Loc.

Implements Methodology Guide §5.3 (C2), §6 (I3 — Jiang et al. NeurIPS 2025), and §9.1 (Top-1 Loc):
  1. Calibration split (500 disjoint images, e.g. from gallery or separate cal split; NEVER test):
       - Identify top-64 outlier-inducing MLP neurons via streaming fp64 Pearson correlation.
       - Sweep n in {1, 2, 4, 8, 16, 32} redirecting top-n neurons into appended untrained register(s).
       - Select n* maximizing OUT reduction on calibration split.
  2. Evaluation split (ImageNet-1K val 1,000 or 10,000) + disjoint 5,000-image k-NN gallery:
       - Compute baseline & I3: OUT count, k-NN@20 accuracy, native Top-1 accuracy (if head exists),
         box-AUC, Otsu CorLoc@0.5 (= GT-known Loc@0.5), and training-free k-NN@20 Top-1 Loc!
       - Enforce mandatory Guide §6 verification gate:
           out_reduction >= 50% AND task_drop <= 1.0 pt.
         Models failing either gate are logged transparently in the exclusion table and fall back
         to C1 (high-norm masking) for the H3 C2 similarity comparison.
  3. M4 Condition C2 similarity matrices (Debiased CKA, Procrustes, Mutual k-NN) at last-third
     layers (R2 & R3) comparing C0 vs. C2 rankings via Kendall's tau-b!

Resumable per model (`--resume`) and supports `--smoke_random` for fast local CPU testing.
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

from eval.metrics import box_auc, gt_known_loc, knn_predict_labels, otsu_box, top1_loc
from eval.preprocess import (
    build_image_transform,
    get_transformed_imagenet_gt_mask,
    load_imagenet_val_pilot_split,
)
from interventions.i3_test_registers import (
    DEFAULT_I3_N_SWEEP,
    forward_with_test_time_registers,
    identify_outlier_neurons,
    select_best_n_on_calibration,
    verify_i3_gate,
)
from measures._common import upsample_map_bilinear
from measures.similarity import (
    compute_r2_representations,
    debiased_cka_matrix,
    extract_r3_subsampled,
    kendall_tau_b_matrices,
    mutual_knn_matrix,
    procrustes_matrix,
    r3_pairwise_matrices,
    sample_r3_patch_indices,
)
from scripts.run_pilot_interventions_i1_i2 import _imagenet_synset_to_idx, _parse_ilsvrc_xml_synset
from scripts.run_pilot_m1_m2 import _git_sha, load_pilot_model

ZOO12_MODELS = (
    "dino_vits16",
    "ibot_vits16",
    "mocov3_vitb16",
    "dinov2_vits14",
    "dinov2_vits14_reg",
    "dinov2_vitb14",
    "dinov2_vitb14_reg",
    "deit3_small_patch16_224",
    "deit3_small_patch16_224_in21k",
    "openclip_vitb16",
    "metaclip_vitb16",
    "mae_vitb16",
)


def _iter_image_batches(samples, transform, batch_size: int):
    for start in range(0, len(samples), batch_size):
        chunk = samples[start : start + batch_size]
        imgs = [transform(Image.open(s.image_path).convert("RGB")) for s in chunk]
        yield torch.stack(imgs, dim=0)


def _load_gallery_samples(images_dir: str, xml_dir: str, gallery_split_file: str, limit: int | None = None):
    samples = load_imagenet_val_pilot_split(
        images_dir, xml_dir, n_images=limit or 5000, seed=1, split_file=gallery_split_file
    )
    return samples[:limit] if limit is not None else samples


@torch.no_grad()
def _extract_embeddings(adapter, model, samples, transform, device, batch_size: int, selected_neurons=(), n_registers=0):
    embs = []
    logits_all = []
    has_logits = False
    for x in _iter_image_batches(samples, transform, batch_size):
        out = forward_with_test_time_registers(
            adapter,
            model,
            x.to(device),
            selected_neurons=selected_neurons,
            n_registers=n_registers,
            capture_layers=(),
        )
        embs.append(out["emb"].cpu().numpy())
        if out["logits"] is not None:
            has_logits = True
            logits_all.append(out["logits"].argmax(dim=-1).cpu().numpy())
    emb_np = np.concatenate(embs, axis=0)
    preds_head = np.concatenate(logits_all, axis=0) if has_logits else None
    return emb_np, preds_head


@torch.no_grad()
def _eval_split(
    adapter,
    model,
    samples,
    transform,
    device,
    batch_size: int,
    target_size: int,
    *,
    selected_neurons=(),
    n_registers: int = 0,
    capture_layers: list[int],
    r3_patch_idx: np.ndarray | None = None,
    gallery_embs: np.ndarray | None = None,
    gallery_labels: np.ndarray | None = None,
    gt_labels: np.ndarray | None = None,
    gt_boxes_list: list | None = None,
    gt_masks_list: list | None = None,
) -> dict:
    embs = []
    head_preds = []
    has_logits = False
    out_counts = {l: [] for l in capture_layers}
    r2_c0 = {l: [] for l in capture_layers}
    r2_c1 = {l: [] for l in capture_layers}
    r3_feats = {l: [] for l in capture_layers}
    r3_outs = {l: [] for l in capture_layers}
    weighted_maps = []

    offset = 0
    grid = None
    for x in _iter_image_batches(samples, transform, batch_size):
        B = x.shape[0]
        out = forward_with_test_time_registers(
            adapter,
            model,
            x.to(device),
            selected_neurons=selected_neurons,
            n_registers=n_registers,
            capture_layers=capture_layers,
        )
        layout = out["layout"]
        patch_idx = layout["patch_idx"]
        grid = layout["grid"]
        embs.append(out["emb"].cpu().numpy())
        if out["logits"] is not None:
            has_logits = True
            head_preds.append(out["logits"].argmax(dim=-1).cpu().numpy())
        weighted_maps.append(out["last_weighted_map"].cpu().numpy())

        for l in capture_layers:
            out_counts[l].append(out["out_counts_by_l"][l])
            z_p = out["z_by_layer"][l][:, patch_idx, :].numpy()  # (B, N, D)
            c0_b, c1_b, om_b = compute_r2_representations(z_p)
            r2_c0[l].append(c0_b)
            r2_c1[l].append(c1_b)
            if r3_patch_idx is not None:
                sub_idx = r3_patch_idx[offset : offset + B]
                rf, ro = extract_r3_subsampled(z_p, om_b, sub_idx)
                r3_feats[l].append(rf)
                r3_outs[l].append(ro)
        offset += B

    emb_all = np.concatenate(embs, axis=0)
    wmaps = np.concatenate(weighted_maps, axis=0)  # (I, N)
    mean_out_by_l = {f"l{l}": float(np.mean(np.concatenate(out_counts[l]))) for l in capture_layers}
    mean_out_last_third = float(np.mean(list(mean_out_by_l.values())))

    # Localization metrics: box-AUC, Otsu CorLoc / GT-known Loc, and Top-1 Loc!
    aucs = []
    pred_boxes = []
    if gt_masks_list is not None and gt_boxes_list is not None:
        gh, gw = grid
        for i in range(len(samples)):
            m_up = upsample_map_bilinear(wmaps[i].reshape(gh, gw), (target_size, target_size))
            aucs.append(box_auc(m_up, gt_masks_list[i]))
            pbox, _, _ = otsu_box(m_up)
            pred_boxes.append(pbox)

    mean_auc = float(np.nanmean(aucs)) if aucs else float("nan")
    gt_loc_val = float("nan")
    knn_acc = float("nan")
    knn_top1_loc = float("nan")
    head_acc = float("nan")
    head_top1_loc = float("nan")

    if pred_boxes and gt_boxes_list is not None:
        gt_loc_val, _ = gt_known_loc(pred_boxes, gt_boxes_list, iou_thresh=0.5)

    if gallery_embs is not None and gallery_labels is not None and gt_labels is not None:
        knn_preds = knn_predict_labels(emb_all, gallery_embs, gallery_labels, k=20, temperature=0.07)
        knn_acc = float(np.mean(knn_preds == gt_labels))
        if pred_boxes and gt_boxes_list is not None:
            t1 = top1_loc(pred_boxes, gt_boxes_list, knn_preds, gt_labels, iou_thresh=0.5)
            knn_top1_loc = t1["top1_loc"]

    if has_logits and gt_labels is not None:
        hp = np.concatenate(head_preds, axis=0)
        head_acc = float(np.mean(hp == gt_labels))
        if pred_boxes and gt_boxes_list is not None:
            t1_h = top1_loc(pred_boxes, gt_boxes_list, hp, gt_labels, iou_thresh=0.5)
            head_top1_loc = t1_h["top1_loc"]

    feats = {}
    for l in capture_layers:
        feats[f"l{l}_r2_c0"] = np.concatenate(r2_c0[l], axis=0).astype(np.float16)
        feats[f"l{l}_r2_c1"] = np.concatenate(r2_c1[l], axis=0).astype(np.float16)
        if r3_patch_idx is not None:
            feats[f"l{l}_r3"] = np.concatenate(r3_feats[l], axis=0).astype(np.float16)
            feats[f"l{l}_r3_out"] = np.concatenate(r3_outs[l], axis=0)

    return {
        "mean_out_last_third": mean_out_last_third,
        "mean_out_by_layer": mean_out_by_l,
        "box_auc": mean_auc,
        "gt_known_loc_otsu": gt_loc_val,
        "knn20_acc": knn_acc,
        "knn20_top1_loc_otsu": knn_top1_loc,
        "native_head_acc": head_acc,
        "native_head_top1_loc_otsu": head_top1_loc,
        "_features": feats,
    }


def _sample_class_ids(samples) -> np.ndarray:
    syn_to_idx = _imagenet_synset_to_idx()
    labels = []
    for i, s in enumerate(samples):
        if s.xml_path is not None and Path(s.xml_path).is_file():
            syn = _parse_ilsvrc_xml_synset(s.xml_path)
            labels.append(syn_to_idx.get(syn, i % 1000))
        else:
            labels.append(i % 1000)
    return np.asarray(labels, dtype=np.int64)


def run_one_model(
    model_id: str,
    cal_samples,
    eval_samples,
    gallery_samples,
    device: torch.device,
    weights_cache_dir: Path,
    *,
    batch_size: int = 32,
    n_registers: int = 1,
    n_sweep: tuple[int, ...] = DEFAULT_I3_N_SWEEP,
    smoke_random: bool = False,
) -> tuple[dict, dict]:
    t0 = time.perf_counter()
    adapter, model, mean, std, target_size = load_pilot_model(
        model_id, device, weights_cache_dir, smoke_random=smoke_random
    )
    transform = build_image_transform(target_size, mean, std)
    n_blocks = adapter.n_blocks(model)
    last_third = list(range(n_blocks - max(1, n_blocks // 3), n_blocks))

    # Build GT masks, boxes, and canonical ImageNet 0..999 class labels for eval split
    gt_masks, gt_boxes = [], []
    for s in eval_samples:
        with Image.open(s.image_path) as im:
            orig_w, orig_h = im.size
        m, bs = get_transformed_imagenet_gt_mask(s, orig_w, orig_h, target_size)
        gt_masks.append(m)
        gt_boxes.append(bs)
    gt_labels_np = _sample_class_ids(eval_samples)
    cal_labels_np = _sample_class_ids(cal_samples)
    gal_labels_np = _sample_class_ids(gallery_samples)

    # Disjoint gallery embeddings (clean baseline)
    gal_embs, _ = _extract_embeddings(adapter, model, gallery_samples, transform, device, batch_size)

    # Step 1: Identify top-64 outlier-inducing MLP neurons strictly on held-out calibration split
    ident = identify_outlier_neurons(
        adapter,
        model,
        _iter_image_batches(cal_samples, transform, batch_size),
        device=device,
        reference_layer=n_blocks - 1,
        top_k=max(64, max(n_sweep)),
    )
    ranked_neurons = ident["ranked_neurons"]

    # Step 2: Sweep n in {1, 2, 4, 8, 16, 32} on held-out calibration split
    cal_base = _eval_split(
        adapter, model, cal_samples, transform, device, batch_size, target_size,
        capture_layers=last_third, gallery_embs=gal_embs, gallery_labels=gal_labels_np, gt_labels=cal_labels_np,
    )
    sweep_records = []
    for n in n_sweep:
        sel = ranked_neurons[: int(n)]
        cal_i3 = _eval_split(
            adapter, model, cal_samples, transform, device, batch_size, target_size,
            selected_neurons=sel, n_registers=n_registers, capture_layers=last_third,
            gallery_embs=gal_embs, gallery_labels=gal_labels_np, gt_labels=cal_labels_np,
        )
        base_out = cal_base["mean_out_last_third"]
        i3_out = cal_i3["mean_out_last_third"]
        red = float((base_out - i3_out) / base_out) if base_out > 1e-12 else 0.0
        sweep_records.append({
            "n": int(n),
            "cal_base_out": base_out,
            "cal_i3_out": i3_out,
            "out_reduction_frac": red,
            "cal_base_knn": cal_base["knn20_acc"],
            "cal_i3_knn": cal_i3["knn20_acc"],
            "task_drop": float(cal_base["knn20_acc"] - cal_i3["knn20_acc"]),
        })
    best_cal = select_best_n_on_calibration(sweep_records)
    best_n = int(best_cal["n"])
    best_neurons = ranked_neurons[:best_n]

    # Step 3: Evaluate clean (C0) and I3 (C2) on disjoint test split
    r3_idx = sample_r3_patch_indices(len(eval_samples), 196, patches_per_image=8, seed=0)
    eval_base = _eval_split(
        adapter, model, eval_samples, transform, device, batch_size, target_size,
        capture_layers=last_third, r3_patch_idx=r3_idx,
        gallery_embs=gal_embs, gallery_labels=gal_labels_np,
        gt_labels=gt_labels_np, gt_boxes_list=gt_boxes, gt_masks_list=gt_masks,
    )
    # Gallery under I3 for consistent k-NN evaluation under intervention
    gal_embs_i3, _ = _extract_embeddings(
        adapter, model, gallery_samples, transform, device, batch_size,
        selected_neurons=best_neurons, n_registers=n_registers,
    )
    eval_i3 = _eval_split(
        adapter, model, eval_samples, transform, device, batch_size, target_size,
        selected_neurons=best_neurons, n_registers=n_registers,
        capture_layers=last_third, r3_patch_idx=r3_idx,
        gallery_embs=gal_embs_i3, gallery_labels=gal_labels_np,
        gt_labels=gt_labels_np, gt_boxes_list=gt_boxes, gt_masks_list=gt_masks,
    )

    gate = verify_i3_gate(
        baseline_out_count=eval_base["mean_out_last_third"],
        i3_out_count=eval_i3["mean_out_last_third"],
        baseline_task_acc=eval_base["knn20_acc"],
        i3_task_acc=eval_i3["knn20_acc"],
    )

    base_feats = eval_base.pop("_features")
    i3_feats = eval_i3.pop("_features")

    summary = {
        "model_id": model_id,
        "resolution": target_size,
        "n_cal": len(cal_samples),
        "n_eval": len(eval_samples),
        "n_gallery": len(gallery_samples),
        "n_registers_injected": int(n_registers),
        "selected_n_star": best_n,
        "top_10_neurons": ranked_neurons[:10],
        "calibration_sweep": sweep_records,
        "baseline": eval_base,
        "i3": eval_i3,
        "delta_box_auc": float(eval_i3["box_auc"] - eval_base["box_auc"]),
        "delta_gt_known_loc_otsu": float(eval_i3["gt_known_loc_otsu"] - eval_base["gt_known_loc_otsu"]),
        "delta_knn20_top1_loc_otsu": float(eval_i3["knn20_top1_loc_otsu"] - eval_base["knn20_top1_loc_otsu"]),
        "verification_gate": gate,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    feat_bundle = {"c0": base_feats, "c2": i3_feats, "last_third": last_third}
    return summary, feat_bundle


def compute_c2_similarity_summary(model_ids: list[str], summaries: dict, feat_dir: Path, device: torch.device) -> dict:
    """Compute M4 C0 vs C2 Kendall's tau-b across all models (falling back to C1 when I3 fails gate)."""
    if len(model_ids) < 3:
        return {"note": "Need >= 3 models for pairwise rank correlation"}
    # Use relative last-third positions 0..3 (l=8..11 for 12-block ViTs)
    out = {}
    for pos in range(4):
        r2_c0_map, r2_c2_map = {}, {}
        r3_c0_map, r3_c0_out_map = {}, {}
        r3_c2_map, r3_c2_out_map = {}, {}
        for mid in model_ids:
            npz = np.load(feat_dir / f"{mid}.npz")
            layers = sorted({
                int(k.split("_")[1][1:])
                for k in npz.files
                if k.startswith("c0_l") and k.endswith("_r2_c0")
            })
            if pos >= len(layers):
                continue
            l = layers[pos]
            verified = bool(summaries[mid]["verification_gate"]["i3_verified"])
            r2_c0_map[mid] = npz[f"c0_l{l}_r2_c0"].astype(np.float32)
            r3_c0_map[mid] = npz[f"c0_l{l}_r3"].astype(np.float32)
            r3_c0_out_map[mid] = npz[f"c0_l{l}_r3_out"].astype(bool)
            # Guide §6 fallback: use C2 if verified (all patches kept), else C1 (OUT-masked)
            if verified:
                r2_c2_map[mid] = npz[f"c2_l{l}_r2_c0"].astype(np.float32)
                r3_c2_map[mid] = npz[f"c2_l{l}_r3"].astype(np.float32)
                r3_c2_out_map[mid] = np.zeros_like(r3_c0_out_map[mid], dtype=bool)
            else:
                r2_c2_map[mid] = npz[f"c0_l{l}_r2_c1"].astype(np.float32)
                r3_c2_map[mid] = npz[f"c0_l{l}_r3"].astype(np.float32)
                r3_c2_out_map[mid] = r3_c0_out_map[mid]

        mids = list(r2_c0_map.keys())
        if len(mids) < 3:
            continue
        cka_r2_c0 = debiased_cka_matrix(r2_c0_map, mids, device=device)
        cka_r2_c2 = debiased_cka_matrix(r2_c2_map, mids, device=device)
        tau_r2_cka, p_r2_cka = kendall_tau_b_matrices(cka_r2_c0, cka_r2_c2)

        proc_r2_c0, _ = procrustes_matrix(r2_c0_map, mids, device=device)
        proc_r2_c2, _ = procrustes_matrix(r2_c2_map, mids, device=device)
        tau_r2_proc, _ = kendall_tau_b_matrices(proc_r2_c0, proc_r2_c2)

        mknn_r2_c0 = mutual_knn_matrix(r2_c0_map, mids, device=device)
        mknn_r2_c2 = mutual_knn_matrix(r2_c2_map, mids, device=device)
        tau_r2_mknn, _ = kendall_tau_b_matrices(mknn_r2_c0, mknn_r2_c2)

        r3_c0_res = r3_pairwise_matrices(
            r3_c0_map, r3_c0_out_map, mids, condition="C0", device=device, metrics=("cka", "procrustes", "mknn")
        )
        r3_c2_res = r3_pairwise_matrices(
            r3_c2_map, r3_c2_out_map, mids, condition="C1", device=device, metrics=("cka", "procrustes", "mknn")
        )
        tau_r3_cka, p_r3_cka = kendall_tau_b_matrices(r3_c0_res["cka"], r3_c2_res["cka"])
        tau_r3_proc, _ = kendall_tau_b_matrices(r3_c0_res["procrustes"], r3_c2_res["procrustes"])
        tau_r3_mknn, _ = kendall_tau_b_matrices(r3_c0_res["mknn"], r3_c2_res["mknn"])

        out[f"last_third_pos_{pos}"] = {
            "n_models": len(mids),
            "n_i3_verified": int(sum(1 for m in mids if summaries[m]["verification_gate"]["i3_verified"])),
            "r2_cka_tau_c0_c2": float(tau_r2_cka),
            "r2_cka_p": float(p_r2_cka),
            "r2_procrustes_tau_c0_c2": float(tau_r2_proc),
            "r2_mknn_tau_c0_c2": float(tau_r2_mknn),
            "r3_cka_tau_c0_c2": float(tau_r3_cka),
            "r3_cka_p": float(p_r3_cka),
            "r3_procrustes_tau_c0_c2": float(tau_r3_proc),
            "r3_mknn_tau_c0_c2": float(tau_r3_mknn),
        }
    return out


def format_markdown(summaries: dict[str, dict], c2_sim: dict) -> str:
    lines = [
        "# Intervention I3 (Test-Time Registers), M4 Condition C2, & Training-Free Top-1 Loc",
        "",
        "| Model | n* | OUT Base→I3 (Red%) | k-NN Base→I3 (Drop) | Gate | H3 Cond | box-AUC Base→I3 | GT-known Otsu | k-NN Top-1 Loc | Head Top-1 Loc |",
        "|---|---:|---:|---:|---|---|---:|---:|---:|---:|",
    ]
    for mid, r in summaries.items():
        b, i3, g = r["baseline"], r["i3"], r["verification_gate"]
        head_s = f"{100*b['native_head_top1_loc_otsu']:.1f}%" if np.isfinite(b["native_head_top1_loc_otsu"]) else "—"
        lines.append(
            f"| `{mid}` | {r['selected_n_star']} | "
            f"{b['mean_out_last_third']:.2f}→{i3['mean_out_last_third']:.2f} ({100*g['out_reduction_frac']:+.1f}%) | "
            f"{100*b['knn20_acc']:.1f}%→{100*i3['knn20_acc']:.1f}% ({100*g['task_drop']:+.2f}pp) | "
            f"{'PASS' if g['i3_verified'] else 'FAIL'} | {g['h3_condition_used']} | "
            f"{b['box_auc']:.3f}→{i3['box_auc']:.3f} | {100*b['gt_known_loc_otsu']:.1f}% | "
            f"{100*b['knn20_top1_loc_otsu']:.1f}% | {head_s} |"
        )
    if c2_sim:
        lines += ["", "## M4 Condition C2 Pairwise Rank Stability (Kendall's tau-b: C0 vs C2)"]
        for k, v in c2_sim.items():
            if isinstance(v, dict):
                lines.append(
                    f"- `{k}` (n={v['n_models']}): R3 CKA τ={v['r3_cka_tau_c0_c2']:.3f} | "
                    f"R2 CKA τ={v['r2_cka_tau_c0_c2']:.3f}, Proc τ={v['r2_procrustes_tau_c0_c2']:.3f}, "
                    f"mKNN τ={v['r2_mknn_tau_c0_c2']:.3f}"
                )
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="I3 Test-Time Registers, M4 C2, and Training-Free Top-1 Loc.")
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--imagenet_xml_dir", required=True)
    ap.add_argument("--eval_split_file", default=str(REPO_ROOT / "configs" / "splits" / "imagenet_pilot_1000_seed0.txt"))
    ap.add_argument("--gallery_split_file", default=str(REPO_ROOT / "configs" / "splits" / "imagenet_gallery_5000_seed1.txt"))
    ap.add_argument("--n_cal", type=int, default=500, help="Held-out calibration images carved from start of gallery split")
    ap.add_argument("--models", default=",".join(ZOO12_MODELS))
    ap.add_argument("--out_dir", default="results/i3_c2_top1loc")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n_registers", type=int, default=1)
    ap.add_argument("--weights_cache_dir", default=str(Path.home() / ".cache" / "queryblind_weights"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke_random", action="store_true")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    per_model_dir = out_dir / "per_model"
    feat_dir = out_dir / "c2_features"
    per_model_dir.mkdir(parents=True, exist_ok=True)
    feat_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    eval_samples = load_imagenet_val_pilot_split(
        args.images_dir, args.imagenet_xml_dir, n_images=args.limit or 1000, seed=0, split_file=args.eval_split_file
    )
    if args.limit is not None:
        eval_samples = eval_samples[: args.limit]

    # Carve strictly disjoint calibration split (first n_cal) and k-NN gallery (remaining) from gallery_split_file
    all_gal = _load_gallery_samples(args.images_dir, args.imagenet_xml_dir, args.gallery_split_file)
    n_cal = min(int(args.n_cal), max(1, len(all_gal) // 2))
    if args.limit is not None:
        n_cal = min(n_cal, args.limit)
        cal_samples = all_gal[:n_cal]
        gallery_samples = all_gal[n_cal : n_cal + max(args.limit, 20)]
    else:
        cal_samples = all_gal[:n_cal]
        gallery_samples = all_gal[n_cal:]

    model_ids = [m.strip() for m in args.models.split(",") if m.strip()]
    summaries = {}
    for mid in model_ids:
        ckpt_json = per_model_dir / f"{mid}.json"
        ckpt_npz = feat_dir / f"{mid}.npz"
        if args.resume and ckpt_json.exists() and ckpt_npz.exists():
            print(f"[I3] Resuming cached {mid}", flush=True)
            summaries[mid] = json.loads(ckpt_json.read_text(encoding="utf-8"))
            continue
        print(f"[I3] Running {mid} (cal={len(cal_samples)}, eval={len(eval_samples)}, gal={len(gallery_samples)})...", flush=True)
        res, bundle = run_one_model(
            mid, cal_samples, eval_samples, gallery_samples, device, Path(args.weights_cache_dir),
            batch_size=args.batch_size, n_registers=args.n_registers, smoke_random=args.smoke_random,
        )
        summaries[mid] = res
        tmp_j = ckpt_json.with_suffix(".json.tmp")
        tmp_j.write_text(json.dumps(res, indent=2), encoding="utf-8")
        tmp_j.replace(ckpt_json)

        save_dict = {}
        for cond in ("c0", "c2"):
            for k, v in bundle[cond].items():
                save_dict[f"{cond}_{k}"] = v
        np.savez_compressed(ckpt_npz, **save_dict)

    c2_sim = compute_c2_similarity_summary(model_ids, summaries, feat_dir, device)
    payload = {
        "git_sha": _git_sha(),
        "n_cal": len(cal_samples),
        "n_eval": len(eval_samples),
        "n_gallery": len(gallery_samples),
        "models": summaries,
        "c2_similarity": c2_sim,
    }
    tmp_p = out_dir / "i3_c2_top1loc_report.json.tmp"
    tmp_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_p.replace(out_dir / "i3_c2_top1loc_report.json")

    md = format_markdown(summaries, c2_sim)
    (out_dir / "summary_i3_c2_top1loc.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    return payload


if __name__ == "__main__":
    main()
