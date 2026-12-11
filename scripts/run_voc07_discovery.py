#!/usr/bin/env python3
"""Post-thesis Upgrade #1: Official VOC07 trainval (N=5,011) evaluation for LOST, TokenCut & RALR.

Runs BOTH protocols cleanly inside a single crash-safe (--resume) runner:
  Track 1 (native_res): Official native-resolution zero-padded VOC07 trainval (5,011 images)
      * Exact official binary LOST (Siméoni et al., BMVC 2021) — directly comparable to published 61.9% (DINO ViT-S/16)
      * Exact official binary TokenCut (Wang et al., CVPR 2022) — directly comparable to published 68.8% (DINO ViT-S/16)
      * Exact DINO interpolate_pos_encoding (+0.1 epsilon, no antialias) verified via interpolation_path() for dino_vits16
      * Native pretrained pos_embed preserved for DINOv2 (/14) & dynamic bicubic PE interpolation for OpenCLIP
  Track 2 (grid14): Matched 14x14 audit grid VOC07 trainval (5,011 images; 224px for /16, 196px for /14)
      * Unlabelled calibration of (l*, branch) strictly on X_cal = 1,000 images (seed=0); reports BOTH full N=5,011
        and strictly disjoint held-out N=4,011 splits
      * Continuous saliency + Otsu box: cls_last, cls_l_star, cls_l_star_w, cls_l_star_clip98, cls_l_star_no_out,
        lost_l_star_otsu, tokencut_l_star_otsu, ralr_adaptive
      * Exact binary graph discovery on 14x14: lost_last_box, lost_l_star_box, tokencut_last_box, tokencut_l_star_box

Usage:
    # Verify DINO ViT-S/16 first (~4 min on Colab Pro GPU):
    PYTHONPATH=. python3 scripts/run_voc07_discovery.py \\
        --voc_root /content/voc07 --models dino_vits16 --out_dir /content/results/voc07_discovery --resume

    # Scale to all 12 models (automatically resumes and skips dino_vits16):
    PYTHONPATH=. python3 scripts/run_voc07_discovery.py \\
        --voc_root /content/voc07 --models zoo12 --out_dir /content/results/voc07_discovery --resume
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.stats import binomtest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adapters.open_clip_vit import OpenCLIPViTAdapter
from adapters.pos_embed_interp import LABEL_DINO, interpolation_path
from adapters.timm_vit import TimmViTAdapter
from eval import metrics as M
from eval.preprocess import (
    box_to_pixel_mask,
    build_image_transform,
    get_model_norm_stats,
    transform_box_resize_center_crop,
)
from extract.cache import last_third_blocks
from measures import keydom, qii
from measures._common import box_auc_torch
from ralr import discovery as D
from ralr import readout as R
from scripts.run_pilot_m1_m2 import (
    ZOO24_SPECS,
    _download_if_missing,
    _git_sha,
    bootstrap_ci,
    clean_ibot_state_dict,
    clean_mocov3_state_dict,
    load_pilot_model,
    paired_bootstrap_diff_ci,
    resolve_model_ids,
    score_layer_gpu,
)
from scripts.run_pilot_ralr import extract_batch_ralr
from scripts.run_ralr_openimages30k import _lost_continuous_batch, _upsample_norm_batch

CONT_METHODS_VOC = (
    "cls_last",
    "cls_l_star",
    "cls_l_star_w",
    "cls_l_star_clip98",
    "cls_l_star_no_out",
    "lost_l_star_otsu",
    "tokencut_l_star_otsu",
    "ralr_adaptive",
)

BINARY_METHODS_GRID14 = (
    "lost_last_box",
    "lost_l_star_box",
    "tokencut_last_box",
    "tokencut_l_star_box",
)


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, path)


# --------------------------------------------------------------------------- Native-resolution model loader
def load_native_res_model(
    model_id: str,
    device: torch.device,
    weights_cache_dir: Path,
    *,
    smoke_random: bool = False,
):
    """Load a Zoo-12 model configured for arbitrary native-resolution padded inputs.

    - dino_vits16: binds exact facebookresearch/dino interpolate_pos_encoding and asserts LABEL_DINO.
    - dinov2_*: keeps native 518x518 (37x37) pretrained pos_embed with dynamic_img_size=True (no downsample to 196).
    - openclip_vitb16: loads visual tower; extract_native_patch_keys interpolates PE dynamically.
    """
    import timm

    spec = ZOO24_SPECS[model_id]
    patch_size = int(spec["patch_size"])
    loader = spec["loader"]

    if loader == "open_clip":
        import open_clip

        tag = None if smoke_random else spec["pretrained_tag"]
        full_model, _, preprocess = open_clip.create_model_and_transforms(spec["arch"], pretrained=tag)
        model = full_model.visual
        adapter = OpenCLIPViTAdapter()
        adapter.prepare(model)
        mean, std = get_model_norm_stats(model, "open_clip_vit", openclip_preprocess=preprocess)
        interp_meta = {"path": "openclip_bicubic_dynamic", "reference": "ralr/discovery.py::interpolate_openclip_pos_embed"}
        return adapter, model.to(device), mean, std, patch_size, interp_meta

    extra_kw = {"num_classes": 0, "dynamic_img_size": True}
    extra_kw.update(spec.get("model_kwargs", {}))
    if loader == "timm":
        model = timm.create_model(spec["arch"], pretrained=not smoke_random, **extra_kw)
    elif loader in ("ibot_url", "mocov3_url"):
        model = timm.create_model(spec["arch"], pretrained=False, **extra_kw)
        if not smoke_random:
            ckpt_path = _download_if_missing(spec["url"], weights_cache_dir / spec["filename"])
            raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            sd = clean_ibot_state_dict(raw) if loader == "ibot_url" else clean_mocov3_state_dict(raw)
            msg = model.load_state_dict(sd, strict=False)
            if msg.missing_keys:
                raise RuntimeError(f"{model_id}: missing backbone keys after load: {msg.missing_keys}")
    else:
        raise ValueError(f"Unknown loader: {loader}")

    adapter = TimmViTAdapter()
    adapter.prepare(model)
    model = model.to(device)

    if model_id == "dino_vits16":
        D.bind_dino_pos_embed(model)
        interp_meta = interpolation_path(model)
        if interp_meta["path"] != LABEL_DINO:
            raise RuntimeError(f"dino_vits16 interpolation path is not DINO's: {interp_meta}")
    else:
        interp_meta = interpolation_path(model)

    if "norm_override" in spec:
        mean, std = spec["norm_override"]
    else:
        mean, std = get_model_norm_stats(model, "timm_vit")
    return adapter, model, mean, std, patch_size, interp_meta


# --------------------------------------------------------------------------- Track 1: Official Native-Res LOST + TokenCut
@torch.no_grad()
def run_track1_native_res(
    model_id: str,
    items: list[dict],
    device: torch.device,
    weights_cache_dir: Path,
    *,
    seed: int = 0,
    smoke_random: bool = False,
    save_preds_dir: Path | None = None,
) -> dict:
    """Official native-resolution zero-padded VOC07 evaluation for binary LOST & TokenCut."""
    t0 = time.perf_counter()
    adapter, model, mean, std, patch_size, interp_meta = load_native_res_model(
        model_id, device, weights_cache_dir, smoke_random=smoke_random,
    )
    n_img = len(items)
    lost_ious = np.empty(n_img, dtype=np.float64)
    lost_hits = np.empty(n_img, dtype=np.float64)
    tc_ious = np.empty(n_img, dtype=np.float64)
    tc_hits = np.empty(n_img, dtype=np.float64)
    n_size_mismatch = 0

    lost_preds = {} if save_preds_dir is not None else None
    tc_preds = {} if save_preds_dir is not None else None
    csv_rows = [] if save_preds_dir is not None else None

    for idx, it in enumerate(items):
        x, (gh, gw), (img_h, img_w) = D.load_native_padded_tensor(
            it["image_path"], patch_size, mean, std,
        )
        if (img_w, img_h) != (it["xml_w"], it["xml_h"]):
            n_size_mismatch += 1

        k_concat = D.extract_native_patch_keys(adapter, model, x.to(device), (gh, gw))
        gt_boxes = it["gt_boxes"]

        l_out = D.lost_box_from_keys(k_concat, (gh, gw), patch_size, (img_h, img_w))
        l_box = l_out["box_xyxy"]
        assert l_box[2] <= img_w + 1e-6 and l_box[3] <= img_h + 1e-6, (
            f"{it['id']}: LOST box {l_box} exceeds unpadded image {img_w}x{img_h}"
        )
        l_iou = M.max_iou_any_box(l_box, gt_boxes)
        lost_ious[idx] = l_iou
        lost_hits[idx] = 1.0 if l_iou >= 0.5 else 0.0

        t_out = D.tokencut_box_from_keys(k_concat, (gh, gw), patch_size, (img_h, img_w), device=device)
        t_box = t_out["box_xyxy"]
        assert t_box[2] <= img_w + 1e-6 and t_box[3] <= img_h + 1e-6, (
            f"{it['id']}: TokenCut box {t_box} exceeds unpadded image {img_w}x{img_h}"
        )
        t_iou = M.max_iou_any_box(t_box, gt_boxes)
        tc_ious[idx] = t_iou
        tc_hits[idx] = 1.0 if t_iou >= 0.5 else 0.0

        if save_preds_dir is not None:
            fname = Path(it["image_path"]).name
            lost_preds[fname] = np.asarray(l_box, dtype=np.float64)
            tc_preds[fname] = np.asarray(t_box, dtype=np.float64)
            csv_rows.append([
                it["id"], img_w, img_h, gh, gw, len(gt_boxes),
                f"{l_iou:.4f}", int(l_iou >= 0.5), int(l_out["seed"]),
                f"{t_iou:.4f}", int(t_iou >= 0.5), int(t_out["seed"]),
            ])

        if (idx + 1) % 500 == 0 or (idx + 1) == n_img:
            elapsed = time.perf_counter() - t0
            print(
                f"  [{model_id} native] {idx + 1}/{n_img} "
                f"| LOST={100.0 * lost_hits[:idx + 1].mean():.2f}% "
                f"| TokenCut={100.0 * tc_hits[:idx + 1].mean():.2f}% "
                f"| {elapsed:.1f}s",
                flush=True,
            )

    if save_preds_dir is not None:
        save_preds_dir.mkdir(parents=True, exist_ok=True)
        with open(save_preds_dir / f"{model_id}_lost_native_preds.pkl", "wb") as f:
            pickle.dump(lost_preds, f)
        with open(save_preds_dir / f"{model_id}_tokencut_native_preds.pkl", "wb") as f:
            pickle.dump(tc_preds, f)
        with open(save_preds_dir / f"{model_id}_native_per_image.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "image_id", "img_w", "img_h", "gh", "gw", "num_gt",
                "lost_iou", "lost_hit", "lost_seed",
                "tokencut_iou", "tokencut_hit", "tokencut_seed",
            ])
            w.writerows(csv_rows)

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    lm, llo, lhi = bootstrap_ci(lost_hits, seed=seed)
    liou_m, liou_lo, liou_hi = bootstrap_ci(lost_ious, seed=seed)
    tm, tlo, thi = bootstrap_ci(tc_hits, seed=seed)
    tiou_m, tiou_lo, tiou_hi = bootstrap_ci(tc_ious, seed=seed)

    return {
        "protocol": "native_res_zero_padded",
        "patch_size": patch_size,
        "n_images": int(n_img),
        "n_xml_jpeg_size_mismatch": int(n_size_mismatch),
        "pos_embed_interpolation": interp_meta,
        "lost_native": {
            "corloc_05": round(lm, 4),
            "corloc_05_pct": round(100.0 * lm, 2),
            "ci95": [round(llo, 4), round(lhi, 4)],
            "mean_max_iou": round(liou_m, 4),
            "mean_max_iou_ci95": [round(liou_lo, 4), round(liou_hi, 4)],
            "n_correct": int(lost_hits.sum()),
            "tunes_on_boxes": False,
        },
        "tokencut_native": {
            "corloc_05": round(tm, 4),
            "corloc_05_pct": round(100.0 * tm, 2),
            "ci95": [round(tlo, 4), round(thi, 4)],
            "mean_max_iou": round(tiou_m, 4),
            "mean_max_iou_ci95": [round(tiou_lo, 4), round(tiou_hi, 4)],
            "n_correct": int(tc_hits.sum()),
            "tunes_on_boxes": False,
        },
        "paired_diffs": {
            "tokencut_minus_lost_corloc": paired_bootstrap_diff_ci(tc_hits, lost_hits, seed=seed),
            "tokencut_minus_lost_iou": paired_bootstrap_diff_ci(tc_ious, lost_ious, seed=seed),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# --------------------------------------------------------------------------- Track 2: Matched 14x14 Audit Grid
def _prepare_voc_grid14_gt(items: list[dict], target_size: int) -> list[list[tuple[float, float, float, float]]]:
    """Transform all VOC/COCO GT boxes via identical Resize(target_size) + CenterCrop(target_size).

    Returns only the lightweight list of transformed boxes (<5 MB even for 20k images) so we never
    hold a multi-hundred-MB (N, H, W) mask array in RAM; per-batch masks are rasterized on-the-fly.
    """
    boxes_list: list[list[tuple[float, float, float, float]]] = []
    for it in items:
        with Image.open(it["image_path"]) as im:
            orig_w, orig_h = im.size
        t_boxes = []
        for b in it["gt_boxes"]:
            tb = transform_box_resize_center_crop(b, orig_w, orig_h, target_size)
            if tb[2] > tb[0] and tb[3] > tb[1]:
                t_boxes.append(tb)
        boxes_list.append(t_boxes)
    return boxes_list


def _rasterize_batch_gt_masks(
    gt_boxes_batch: list[list[tuple[float, float, float, float]]],
    target_size: int,
) -> np.ndarray:
    """Rasterize union binary GT masks (B, target_size, target_size) bool for one small batch."""
    masks = np.zeros((len(gt_boxes_batch), target_size, target_size), dtype=bool)
    for bi, t_boxes in enumerate(gt_boxes_batch):
        union_m = np.zeros((target_size, target_size), dtype=np.uint8)
        for tb in t_boxes:
            union_m |= box_to_pixel_mask(tb, target_size)
        masks[bi] = union_m.astype(bool)
    return masks


@torch.no_grad()
def run_track2_grid14(
    model_id: str,
    items: list[dict],
    gt_cache: dict[int, tuple],
    device: torch.device,
    weights_cache_dir: Path,
    *,
    batch_size: int = 64,
    cal_n: int = 1000,
    tau_q: float = R.FROZEN_TAU_Q,
    seed: int = 0,
    smoke_random: bool = False,
) -> dict:
    """Matched 14x14 grid VOC07 evaluation: RALR vs [CLS] vs continuous & exact binary LOST/TokenCut."""
    t0 = time.perf_counter()
    adapter, model, mean, std, target_size = load_pilot_model(
        model_id, device, weights_cache_dir, smoke_random=smoke_random,
    )
    patch_size = int(ZOO24_SPECS[model_id]["patch_size"])
    tf = build_image_transform(target_size, mean, std)
    n_img = len(items)

    if target_size not in gt_cache:
        gt_cache[target_size] = _prepare_voc_grid14_gt(items, target_size)
    gt_boxes_list = gt_cache[target_size]

    # Deterministic X_cal (1,000 unlabelled images, seed=0) vs strictly disjoint held-out split
    rng_cal = np.random.default_rng(int(seed))
    cal_k = min(int(cal_n), n_img)
    cal_idx = np.sort(rng_cal.choice(n_img, size=cal_k, replace=False))
    cal_pos_map = {int(gi): pos for pos, gi in enumerate(cal_idx)}
    cal_mask_bool = np.zeros(n_img, dtype=bool)
    cal_mask_bool[cal_idx] = True
    heldout_idx = np.where(~cal_mask_bool)[0]

    layers = last_third_blocks(adapter.n_blocks(model))
    last_l = layers[-1]

    # Pass 1: Unlabelled calibration on X_cal (zero GT boxes used; fp16 patch buffers keep RAM < 2 GB)
    t_cal = time.perf_counter()
    cal_buf = {l: {k: [] for k in ("q_g", "k_patch", "q_patches", "head_weights")} for l in layers}
    scales, grids = {}, {}
    for st in range(0, len(cal_idx), batch_size):
        batch_ids = cal_idx[st : st + batch_size]
        xb = torch.stack([tf(Image.open(items[i]["image_path"]).convert("RGB")) for i in batch_ids], dim=0).to(device)
        ex = extract_batch_ralr(adapter, model, xb, layers)
        for l in layers:
            for k in cal_buf[l]:
                t_val = ex[l][k]
                cal_buf[l][k].append(t_val.half() if k in ("k_patch", "q_patches") else t_val)
            scales[l] = ex[l]["scale"]
            grids[l] = ex[l]["grid"]

    layer_stats = {}
    qg_cal_by_l = {}
    dummy_masks = np.ones((len(cal_idx), target_size, target_size), dtype=np.uint8)
    dummy_masks[:, 0, 0] = 0
    for l in layers:
        qg = torch.cat(cal_buf[l].pop("q_g"), 0).float().numpy()
        kp = torch.cat(cal_buf[l].pop("k_patch"), 0).float().numpy()
        qp = torch.cat(cal_buf[l].pop("q_patches"), 0).float().numpy()
        wh = torch.cat(cal_buf[l].pop("head_weights"), 0).float().numpy()
        qg_cal_by_l[l] = qg
        pca = qii.fit_query_pca(qg, k=min(qii.DEFAULT_PCA_K, qg.shape[-1], max(1, len(cal_idx) - 1)))
        sc = score_layer_gpu(
            qg, kp, qp, wh, dummy_masks, scales[l], grids[l], pca,
            device=device, seeds=(seed,),
        )
        layer_stats[l] = {
            "kd": float(np.nanmean(sc["omega2_weighted"])),
            "qii_s4": float(np.nanmean(sc["qii_weighted_by_s"]["S4"])),
            "entropy": float(np.nanmean(sc["ent_weighted"])),
        }
        del kp, qp, wh, sc
        gc.collect()
    del cal_buf, dummy_masks
    gc.collect()
    cal_sel = R.select_layer_and_branch(layer_stats, tau_q=tau_q)
    l_star = int(cal_sel["l_star"])
    branch = str(cal_sel["branch"])
    qg_cal_lstar = qg_cal_by_l[l_star]  # (cal_k, H, d_h) ~3 MB: unlabelled calibration query pool
    del qg_cal_by_l
    gc.collect()
    cal_sec = time.perf_counter() - t_cal
    print(f"  [{model_id} grid14] calibrated on {len(cal_idx)} unlabelled imgs in {cal_sec:.1f}s -> l*={l_star}, branch={branch}", flush=True)

    # Pass 2: Streaming batch-by-batch extraction + scoring (<100 MB RAM regardless of dataset size!)
    extract_layers = sorted({l_star, last_l})
    gh, gw = grids[l_star]
    orig_hw_14 = (target_size, target_size)

    bin_hits = {m: np.full(n_img, np.nan, dtype=np.float64) for m in BINARY_METHODS_GRID14}
    bin_ious = {m: np.full(n_img, np.nan, dtype=np.float64) for m in BINARY_METHODS_GRID14}
    per_img_auc = {m: np.full(n_img, np.nan, dtype=np.float64) for m in CONT_METHODS_VOC}
    per_img_pt = {m: np.full(n_img, np.nan, dtype=np.float64) for m in CONT_METHODS_VOC}
    per_img_otsu_hit = {m: np.full(n_img, np.nan, dtype=np.float64) for m in CONT_METHODS_VOC}
    per_img_otsu_fg = {m: np.full(n_img, np.nan, dtype=np.float64) for m in CONT_METHODS_VOC}

    t_ext = time.perf_counter()
    extract_sec_acc = 0.0
    for st in range(0, n_img, batch_size):
        en = min(n_img, st + batch_size)
        B_cur = en - st

        t_f0 = time.perf_counter()
        xb = torch.stack([tf(Image.open(items[i]["image_path"]).convert("RGB")) for i in range(st, en)], dim=0).to(device)
        ex = extract_batch_ralr(adapter, model, xb, extract_layers)
        extract_sec_acc += time.perf_counter() - t_f0

        qg_b = ex[l_star]["q_g"].float()                 # (B, H, d_h) CPU
        kp_b = ex[l_star]["k_patch"].float()             # (B, H, N, d_h) CPU
        qp_b = ex[l_star]["q_patches"].float()           # (B, H, N, d_h) CPU
        wh_b = ex[l_star]["head_weights"].float()        # (B, H) CPU
        ca_ls_b = ex[l_star]["cls_attn_patch"].float()   # (B, H, N) CPU
        pn_b = ex[l_star]["patch_norms"].float()         # (B, N) CPU
        ca_last_b = ca_ls_b if last_l == l_star else ex[last_l]["cls_attn_patch"].float()
        kp_last_b = kp_b if last_l == l_star else ex[last_l]["k_patch"].float()
        _, H_n, N_p, d_h = kp_b.shape

        # Binary LOST & TokenCut boxes (at l_star and last_l) + continuous TokenCut map at l_star
        tc_cont_b = torch.empty((B_cur, N_p), dtype=torch.float32)
        for bi in range(B_cur):
            gi = st + bi
            gt_b_boxes = gt_boxes_list[gi]
            k_ls_i = kp_b[bi].transpose(0, 1).reshape(N_p, H_n * d_h).numpy()
            l_ls = D.lost_box_from_keys(k_ls_i, (gh, gw), patch_size, orig_hw_14)
            t_ls = D.tokencut_box_from_keys(k_ls_i, (gh, gw), patch_size, orig_hw_14, device=device)
            tc_cont_b[bi] = torch.from_numpy(t_ls["eigvec"].astype(np.float32))

            if gt_b_boxes:
                iou_lls = M.max_iou_any_box(l_ls["box_xyxy"], gt_b_boxes)
                bin_ious["lost_l_star_box"][gi] = iou_lls
                bin_hits["lost_l_star_box"][gi] = 1.0 if iou_lls >= 0.5 else 0.0
                iou_tls = M.max_iou_any_box(t_ls["box_xyxy"], gt_b_boxes)
                bin_ious["tokencut_l_star_box"][gi] = iou_tls
                bin_hits["tokencut_l_star_box"][gi] = 1.0 if iou_tls >= 0.5 else 0.0

            if last_l == l_star:
                bin_ious["lost_last_box"][gi] = bin_ious["lost_l_star_box"][gi]
                bin_hits["lost_last_box"][gi] = bin_hits["lost_l_star_box"][gi]
                bin_ious["tokencut_last_box"][gi] = bin_ious["tokencut_l_star_box"][gi]
                bin_hits["tokencut_last_box"][gi] = bin_hits["tokencut_l_star_box"][gi]
            else:
                k_last_i = kp_last_b[bi].transpose(0, 1).reshape(N_p, H_n * d_h).numpy()
                l_la = D.lost_box_from_keys(k_last_i, (gh, gw), patch_size, orig_hw_14)
                t_la = D.tokencut_box_from_keys(k_last_i, (gh, gw), patch_size, orig_hw_14, device=device)
                if gt_b_boxes:
                    iou_lla = M.max_iou_any_box(l_la["box_xyxy"], gt_b_boxes)
                    bin_ious["lost_last_box"][gi] = iou_lla
                    bin_hits["lost_last_box"][gi] = 1.0 if iou_lla >= 0.5 else 0.0
                    iou_tla = M.max_iou_any_box(t_la["box_xyxy"], gt_b_boxes)
                    bin_ious["tokencut_last_box"][gi] = iou_tla
                    bin_hits["tokencut_last_box"][gi] = 1.0 if iou_tla >= 0.5 else 0.0

        # Continuous saliency maps on GPU
        gt_masks_b = _rasterize_batch_gt_masks(gt_boxes_list[st:en], target_size)
        gt_b = torch.from_numpy(gt_masks_b).to(device)

        m_last = ca_last_b.mean(dim=1).to(device)
        m_ls = ca_ls_b.mean(dim=1).to(device)
        m_lsw = (ca_ls_b * wh_b.unsqueeze(-1)).sum(dim=1).to(device)
        q98 = torch.quantile(m_ls, 0.98, dim=1, keepdim=True)
        m_clip98 = torch.minimum(m_ls, q98)

        med = pn_b.median(dim=1, keepdim=True).values
        mad = (pn_b - med).abs().median(dim=1, keepdim=True).values
        out_b = ((mad > 0) & (pn_b > (med + 5.0 * mad))).to(device)
        m_noout = m_ls.masked_fill(out_b, 0.0)

        m_lost = _lost_continuous_batch(kp_b.to(device))
        m_tc = tc_cont_b.to(device)

        if branch == "HIGH":
            qg_b_np = qg_b.numpy()
            qp_b_np = qp_b.numpy()
            Q_c = np.empty((B_cur, H_n, keydom.NUM_QUERIES, d_h), dtype=np.float32)
            for bi in range(B_cur):
                gi = st + bi
                excl = cal_pos_map[gi] if gi in cal_pos_map else (len(qg_cal_lstar) + gi)
                Q_c[bi] = keydom.build_query_set_64(qg_b_np[bi], qp_b_np[bi], qg_cal_lstar, image_idx=excl, seed=seed + gi)
            Qt = torch.as_tensor(Q_c, dtype=torch.float32, device=device)
            Kt = kp_b.to(device)
            logits = (torch.einsum("bhqd,bhnd->bhqn", Qt, Kt) * float(scales[l_star])).to(torch.float64)
            mu = logits.mean(dim=(-2, -1), keepdim=True)
            betas_b = (logits.mean(dim=-2, keepdim=True) - mu).squeeze(-2).float()
            m_ralr = (betas_b * wh_b.to(device).unsqueeze(-1)).sum(dim=1)
        else:
            m_ralr = R.compute_ralr_low_batch(
                ca_ls_b, wh_b, pn_b, kp_b, seed=seed,
            ).to(device)

        raw_dict = {
            "cls_last": m_last,
            "cls_l_star": m_ls,
            "cls_l_star_w": m_lsw,
            "cls_l_star_clip98": m_clip98,
            "cls_l_star_no_out": m_noout,
            "lost_l_star_otsu": m_lost,
            "tokencut_l_star_otsu": m_tc,
            "ralr_adaptive": m_ralr,
        }
        for meth, grid_flat in raw_dict.items():
            maps_t = _upsample_norm_batch(grid_flat.reshape(-1, gh, gw), target_size)
            per_img_auc[meth][st:en] = box_auc_torch(maps_t, gt_b.float()).cpu().numpy()
            argm = maps_t.reshape(B_cur, -1).argmax(dim=1)
            gt_flat = gt_b.reshape(B_cur, -1)
            has_fg = gt_flat.any(dim=1).cpu().numpy()
            pt_vals = gt_flat[torch.arange(B_cur, device=device), argm].float().cpu().numpy()
            pt_vals[~has_fg] = np.nan
            per_img_pt[meth][st:en] = pt_vals

            maps_np = maps_t.cpu().numpy()
            for bi in range(B_cur):
                gi = st + bi
                if not gt_boxes_list[gi]:
                    continue
                obox, omask, _ = M.otsu_box(maps_np[bi])
                per_img_otsu_fg[meth][gi] = float(omask.mean())
                per_img_otsu_hit[meth][gi] = 1.0 if M.max_iou_any_box(obox, gt_boxes_list[gi]) >= 0.5 else 0.0

        if en % 2048 < batch_size or en == n_img:
            print(
                f"  [{model_id} grid14] {en}/{n_img} "
                f"| RALR AUC={float(np.nanmean(per_img_auc['ralr_adaptive'][:en])):.4f} "
                f"| {time.perf_counter() - t_ext:.1f}s",
                flush=True,
            )

    extract_sec = extract_sec_acc
    del qg_cal_lstar, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    def _summarize_cont(idx_sel: np.ndarray | None = None) -> dict:
        out = {}
        for meth in CONT_METHODS_VOC:
            a = per_img_auc[meth] if idx_sel is None else per_img_auc[meth][idx_sel]
            pt = per_img_pt[meth] if idx_sel is None else per_img_pt[meth][idx_sel]
            oh = per_img_otsu_hit[meth] if idx_sel is None else per_img_otsu_hit[meth][idx_sel]
            of = per_img_otsu_fg[meth] if idx_sel is None else per_img_otsu_fg[meth][idx_sel]
            am, alo, ahi = bootstrap_ci(a, seed=seed)
            ptm, ptlo, pthi = bootstrap_ci(pt, seed=seed)
            om, olo, ohi = bootstrap_ci(oh, seed=seed)
            of_valid = of[np.isfinite(of)]
            degen_rate = float(np.mean((of_valid < 0.02) | (of_valid > 0.80))) if of_valid.size else float("nan")
            out[meth] = {
                "box_auc": {"mean": round(am, 4), "ci95": [round(alo, 4), round(ahi, 4)], "tunes_on_boxes": False},
                "pointing": {"mean": round(ptm, 4), "ci95": [round(ptlo, 4), round(pthi, 4)], "tunes_on_boxes": False},
                "corloc_otsu": {
                    "mean": round(om, 4),
                    "ci95": [round(olo, 4), round(ohi, 4)],
                    "mean_fg_frac": round(float(np.nanmean(of)), 4),
                    "degen_frac_outside_002_080": round(degen_rate, 4),
                    "tunes_on_boxes": False,
                },
            }
        return out

    def _summarize_bin(idx_sel: np.ndarray | None = None) -> dict:
        out = {}
        for meth in BINARY_METHODS_GRID14:
            h = bin_hits[meth] if idx_sel is None else bin_hits[meth][idx_sel]
            iou = bin_ious[meth] if idx_sel is None else bin_ious[meth][idx_sel]
            hm, hlo, hhi = bootstrap_ci(h, seed=seed)
            im, ilo, ihi = bootstrap_ci(iou, seed=seed)
            out[meth] = {
                "corloc_05": round(hm, 4),
                "corloc_05_pct": round(100.0 * hm, 2),
                "ci95": [round(hlo, 4), round(hhi, 4)],
                "mean_max_iou": round(im, 4),
                "mean_max_iou_ci95": [round(ilo, 4), round(ihi, 4)],
                "tunes_on_boxes": False,
            }
        return out

    def _paired(idx_sel: np.ndarray | None = None) -> dict:
        out_p = {}
        for base_m in ("cls_l_star", "cls_l_star_w", "cls_last", "cls_l_star_clip98", "cls_l_star_no_out", "lost_l_star_otsu", "tokencut_l_star_otsu"):
            a1 = per_img_auc["ralr_adaptive"] if idx_sel is None else per_img_auc["ralr_adaptive"][idx_sel]
            a0 = per_img_auc[base_m] if idx_sel is None else per_img_auc[base_m][idx_sel]
            o1 = per_img_otsu_hit["ralr_adaptive"] if idx_sel is None else per_img_otsu_hit["ralr_adaptive"][idx_sel]
            o0 = per_img_otsu_hit[base_m] if idx_sel is None else per_img_otsu_hit[base_m][idx_sel]
            out_p[f"ralr_adaptive_minus_{base_m}"] = {
                "box_auc": paired_bootstrap_diff_ci(a1, a0, seed=seed),
                "corloc_otsu": paired_bootstrap_diff_ci(o1, o0, seed=seed),
            }
        # Layer-selection effect on exact binary LOST & TokenCut at 14x14
        for alg in ("lost", "tokencut"):
            h_ls = bin_hits[f"{alg}_l_star_box"] if idx_sel is None else bin_hits[f"{alg}_l_star_box"][idx_sel]
            h_la = bin_hits[f"{alg}_last_box"] if idx_sel is None else bin_hits[f"{alg}_last_box"][idx_sel]
            out_p[f"{alg}_l_star_minus_{alg}_last_box"] = {
                "corloc_05": paired_bootstrap_diff_ci(h_ls, h_la, seed=seed),
            }
        return out_p

    return {
        "protocol": "matched_14x14_grid",
        "resolution": int(target_size),
        "n_images_full": int(n_img),
        "n_images_cal": int(len(cal_idx)),
        "n_images_heldout": int(len(heldout_idx)),
        "calibration": cal_sel,
        "layer_stats": {str(k): v for k, v in layer_stats.items()},
        "continuous_methods": _summarize_cont(None),
        "binary_graph_methods": _summarize_bin(None),
        "paired_diffs": _paired(None),
        "continuous_methods_heldout": _summarize_cont(heldout_idx) if len(heldout_idx) >= 50 else {},
        "binary_graph_methods_heldout": _summarize_bin(heldout_idx) if len(heldout_idx) >= 50 else {},
        "paired_diffs_heldout": _paired(heldout_idx) if len(heldout_idx) >= 50 else {},
        "extract_sec": round(extract_sec, 2),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# --------------------------------------------------------------------------- Main CLI
def _print_summary_table(results: dict[str, dict]) -> None:
    print("\n" + "=" * 108)
    print(f"{'Model':<30} | {'LOST Nat%':>9} | {'TCut Nat%':>9} | {'LOST 14%':>8} | {'TCut 14%':>8} | {'CLS@l* AUC':>10} | {'RALR AUC':>8} | {'l*':>3}")
    print("-" * 108)
    for mid, r in results.items():
        nat = r.get("track1_native_res") or {}
        g14 = r.get("track2_grid14") or {}
        ln = f"{nat['lost_native']['corloc_05_pct']:.2f}" if nat else "—"
        tn = f"{nat['tokencut_native']['corloc_05_pct']:.2f}" if nat else "—"
        l14 = f"{g14['binary_graph_methods']['lost_last_box']['corloc_05_pct']:.2f}" if g14 else "—"
        t14 = f"{g14['binary_graph_methods']['tokencut_last_box']['corloc_05_pct']:.2f}" if g14 else "—"
        c_auc = f"{g14['continuous_methods']['cls_l_star']['box_auc']['mean']:.4f}" if g14 else "—"
        r_auc = f"{g14['continuous_methods']['ralr_adaptive']['box_auc']['mean']:.4f}" if g14 else "—"
        ls = str(g14["calibration"]["l_star"]) if g14 else "—"
        print(f"{mid:<30} | {ln:>9} | {tn:>9} | {l14:>8} | {t14:>8} | {c_auc:>10} | {r_auc:>8} | {ls:>3}")
    print("=" * 108 + "\n", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Official VOC07 trainval LOST, TokenCut & RALR dual-track runner.")
    ap.add_argument("--voc_root", required=True, help="Path containing VOC2007/ or VOCdevkit/VOC2007/")
    ap.add_argument("--split", default="trainval", help="VOC ImageSets/Main split (default: trainval = 5,011 images)")
    ap.add_argument("--out_dir", default="/content/results/voc07_discovery")
    ap.add_argument("--models", default="dino_vits16", help="'dino_vits16', 'all' (pilot8), 'expansion4', 'zoo12', or comma list")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--cal_n", type=int, default=1000)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weights_cache_dir", default=str(Path.home() / ".cache/queryblind_weights"))
    ap.add_argument("--skip_native", action="store_true", help="Skip Track 1 (native-resolution padded LOST/TokenCut)")
    ap.add_argument("--skip_grid14", action="store_true", help="Skip Track 2 (matched 14x14 RALR + graph baselines)")
    ap.add_argument("--save_preds", action="store_true", help="Save per-image CSV and official preds.pkl files for Track 1")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke_random", action="store_true")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    items = D.load_voc_split(args.voc_root, split=args.split, limit=args.limit, seed=args.seed)
    model_ids = resolve_model_ids(args.models)
    print(
        f"VOC07 Discovery Runner ({args.split}): {len(items)} images, {len(model_ids)} models on {device} "
        f"[native={not args.skip_native}, grid14={not args.skip_grid14}]",
        flush=True,
    )

    gt_cache = {}
    results = {}
    preds_dir = (out_dir / "preds") if args.save_preds else None

    for mid in model_ids:
        done_path = out_dir / "models" / f"{mid}.json"
        if args.resume and done_path.exists():
            cached = json.loads(done_path.read_text())
            need_nat = (not args.skip_native) and (cached.get("track1_native_res") is None)
            need_g14 = (not args.skip_grid14) and (cached.get("track2_grid14") is None)
            if not need_nat and not need_g14:
                print(f"[{mid}] --resume: reusing {done_path}", flush=True)
                results[mid] = cached
                continue
        else:
            cached = {"model_id": mid}

        t_model = time.perf_counter()
        if not args.skip_native and cached.get("track1_native_res") is None:
            print(f"\n[{mid}] Running Track 1 (official native-resolution padded LOST & TokenCut)...", flush=True)
            cached["track1_native_res"] = run_track1_native_res(
                mid, items, device, Path(args.weights_cache_dir),
                seed=args.seed, smoke_random=args.smoke_random, save_preds_dir=preds_dir,
            )
            _atomic_write_json(done_path, cached)

        if not args.skip_grid14 and cached.get("track2_grid14") is None:
            print(f"\n[{mid}] Running Track 2 (matched 14x14 audit grid: RALR + LOST/TokenCut)...", flush=True)
            cached["track2_grid14"] = run_track2_grid14(
                mid, items, gt_cache, device, Path(args.weights_cache_dir),
                batch_size=args.batch_size, cal_n=args.cal_n, seed=args.seed, smoke_random=args.smoke_random,
            )

        cached["total_sec"] = round(time.perf_counter() - t_model, 2)
        _atomic_write_json(done_path, cached)
        results[mid] = cached

    # Cross-model summary (n=11 excl. MAE where Track 2 ran)
    non_mae_g14 = [m for m in results if m != "mae_vitb16" and results[m].get("track2_grid14") is not None]
    n_nd = len(non_mae_g14)
    wins_auc = sum(
        1 for m in non_mae_g14
        if results[m]["track2_grid14"]["paired_diffs"]["ralr_adaptive_minus_cls_l_star"]["box_auc"]["mean_diff"] > 0
    )
    wins_otsu = sum(
        1 for m in non_mae_g14
        if results[m]["track2_grid14"]["paired_diffs"]["ralr_adaptive_minus_cls_l_star"]["corloc_otsu"]["mean_diff"] > 0
    )

    non_mae_nat = [m for m in results if m != "mae_vitb16" and results[m].get("track1_native_res") is not None]
    n_nat = len(non_mae_nat)
    wins_tc_over_lost = sum(
        1 for m in non_mae_nat
        if results[m]["track1_native_res"]["paired_diffs"]["tokencut_minus_lost_corloc"]["mean_diff"] > 0
    )

    payload = {
        "git_sha": _git_sha(),
        "dataset": f"pascal_voc2007_{args.split}",
        "n_images": len(items),
        "published_references_dino_vits16": {
            "lost_bmvc2021_voc07_trainval_corloc_pct": 61.9,
            "tokencut_cvpr2022_voc07_trainval_corloc_pct": 68.8,
        },
        "models": results,
        "summary_non_mae": {
            "n_models_native": n_nat,
            "tokencut_beats_lost_native": wins_tc_over_lost,
            "p_tokencut_vs_lost_two_sided": float(binomtest(wins_tc_over_lost, n_nat, 0.5, alternative="two-sided").pvalue) if n_nat else None,
            "n_models_grid14": n_nd,
            "ralr_beats_cls_l_star_box_auc": wins_auc,
            "p_ralr_box_auc_two_sided": float(binomtest(wins_auc, n_nd, 0.5, alternative="two-sided").pvalue) if n_nd else None,
            "ralr_beats_cls_l_star_otsu": wins_otsu,
            "p_ralr_otsu_two_sided": float(binomtest(wins_otsu, n_nd, 0.5, alternative="two-sided").pvalue) if n_nd else None,
        },
    }
    _atomic_write_json(out_dir / "voc07_discovery_report.json", payload)
    _print_summary_table(results)
    return payload


if __name__ == "__main__":
    main()
