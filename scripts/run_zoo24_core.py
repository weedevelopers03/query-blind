#!/usr/bin/env python3
"""Post-Thesis Upgrade #2: Unified Zoo-24 Core Runner (M1 QII + M2 Key Dominance + OUT Mass + RALR).

Computes all core paper metrics for any model in ZOO24_SPECS (including 24-block ViT-Large models)
under the exact matched 14x14 protocol (224px for /16, 196px for /14) on:
  - --dataset cub       (exact 500-image CUB pilot split or full 5,794 with --split_file none)
  - --dataset imagenet  (exact 1,000-image ImageNet-1K val pilot split)

Per model, computes:
  1. All last-third layers (4 layers for 12-block ViT-S/B; 8 layers for 24-block ViT-L):
       * M1: QII_S1..S4 (+ 95% CI), normalized entropy (+ 95% CI), status_s4 (eligible / degenerate_invariance)
       * M2: Key Dominance omega^2_key (+ 95% CI), clean [CLS] box-AUC (+ 95% CI), key-map box-AUC (+ 95% CI)
       * R1/A2/M3 Mechanistic OUT diagnostics: out_token_count_mean, out_attn_mass_mean (% [CLS] mass on OUT),
         out_share_kobayashi (M3 share_out), residual_ratio_out / residual_ratio_non_out (§4.5)
  2. Unlabelled RALR (l*, branch via frozen tau_q=0.5):
       * cls_last, cls_l_star, cls_l_star_w, cls_l_star_clip98, cls_l_star_no_out, ralr_adaptive
       * box-AUC, Pointing, Otsu CorLoc@0.5 + mean_fg_frac + degen_frac_outside_002_080 + paired bootstrap CIs
  3. Low-RAM layer chunking (scores <= 4 layers per pass so 304M ViT-Large models stay < 3 GB CPU RAM!)
  4. Atomic per-model JSON writes + --resume + cross-model H1 (Mann-Whitney U), R1 & Floor-Raiser summaries.

Usage:
    # Verify 1 fast model first (~60-90s on Colab Pro GPU):
    PYTHONPATH=. python3 scripts/run_zoo24_core.py \\
        --dataset imagenet --images_dir /content/in1k/val --imagenet_xml_dir /content/in1k/val_xml \\
        --models augreg_vits16_in21k --out_dir /content/results/zoo24_core_in1k --resume
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from scipy.stats import binomtest, linregress, mannwhitneyu

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adapters.base import attn_probs
from eval import metrics as M
from eval.preprocess import (
    build_image_transform,
    get_transformed_gt_mask,
    get_transformed_imagenet_gt_mask,
    load_cub_pilot_split,
    load_imagenet_val_pilot_split,
)
from extract.cache import last_third_blocks
from measures import keydom, qii, routing
from measures._common import (
    box_auc_torch,
    compute_head_weights,
    get_output_proj_and_layerscale,
    patch_attention,
)
from ralr import readout as R
from scripts.run_pilot_m1_m2 import (
    ZOO24_SPECS,
    _git_sha,
    bootstrap_ci,
    load_pilot_model,
    paired_bootstrap_diff_ci,
    resolve_model_ids,
    score_layer_gpu,
)
from scripts.run_ralr_openimages30k import _upsample_norm_batch

CORE_METHODS = (
    "cls_last",
    "cls_l_star",
    "cls_l_star_w",
    "cls_l_star_clip98",
    "cls_l_star_no_out",
    "ralr_adaptive",
)


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, path)


def _load_registry_meta() -> dict[str, dict]:
    reg_path = REPO_ROOT / "configs" / "checkpoints.yaml"
    rows = yaml.safe_load(reg_path.read_text())
    return {r["id"]: r for r in rows}


def _objective_group(obj: str) -> str:
    if obj in ("self_distillation", "contrastive"):
        return "SSL"
    if obj in ("label_supervised", "image_text_contrastive"):
        return "Label/Text"
    return "Other"


# --------------------------------------------------------------------------- Single-pass extractor (M1 + M2 + OUT mass + RR)
@torch.no_grad()
def extract_batch_core(
    adapter,
    model,
    x: torch.Tensor,
    layers: list[int],
    *,
    k_mad: float = 5.0,
) -> dict[int, dict]:
    """Extract M1/M2 inputs + exact OUT token mask, [CLS]->OUT attention mass, Kobayashi share_out & residual ratio."""
    layer_set = set(layers)
    max_l = max(layers)
    out: dict[int, dict] = {}

    if adapter.family == "timm_vit":
        layout = adapter.token_layout(model, x)
        cls_idx = layout["cls_idx"]
        patch_idx = layout["patch_idx"]
        z = model.patch_embed(x)
        z = model._pos_embed(z)
        z = model.patch_drop(z)
        z = model.norm_pre(z)

        for l, blk in enumerate(model.blocks[: max_l + 1]):
            z_in = z
            if l in layer_set:
                a = blk.attn
                B, T, _ = z.shape
                qkv = a.qkv(blk.norm1(z)).reshape(B, T, 3, a.num_heads, a.head_dim).permute(2, 0, 3, 1, 4)
                q, k, v = qkv.unbind(0)
                q, k = a.q_norm(q), a.k_norm(k)
                scale = float(a.scale)
                attn_row = attn_probs(q[:, :, cls_idx : cls_idx + 1], k, scale).squeeze(2)  # (B, H, T)
                W_O, _, gamma = get_output_proj_and_layerscale(adapter, model, l)
                w_h = compute_head_weights(attn_row, v, W_O, gamma=gamma)  # (B, H)
                p_attn = patch_attention(q[:, :, cls_idx, :], k[:, :, patch_idx, :], scale)  # (B, H, N)

                # Full block output for exact M3 high-norm OUT tokens & §4.5 residual ratio
                z_out = blk(z_in)
                p_in = z_in[:, patch_idx, :].float()                 # (B, N, D)
                p_out = z_out[:, patch_idx, :].float()               # (B, N, D)
                p_norms_in = torch.linalg.norm(p_in, dim=-1)         # (B, N)
                p_norms_out = torch.linalg.norm(p_out, dim=-1)       # (B, N)

                med = p_norms_out.median(dim=1, keepdim=True).values
                mad = (p_norms_out - med).abs().median(dim=1, keepdim=True).values
                out_mask = p_norms_out > (med + float(k_mad) * mad)  # (B, N) bool

                # Exact [CLS] attention mass on OUT tokens (over full sequence T, matching A2/R1!)
                attn_patch_raw = attn_row[:, :, patch_idx].mean(dim=1)  # (B, N)
                out_attn_mass = (attn_patch_raw * out_mask.float()).sum(dim=1)  # (B,)

                # Exact M3 Kobayashi contribution norm c_i via measures/routing.py
                c_all = routing.token_contributions(attn_row, v, W_O, gamma=gamma, return_vectors=False).float()  # (B, T)
                c_i = c_all[:, patch_idx]
                c_tot = torch.clamp(c_all.sum(dim=1), min=1e-12)
                share_out = (c_i * out_mask.float()).sum(dim=1) / c_tot

                # Residual ratio ||x_out|| / ||x_in|| on OUT vs non-OUT
                rr = p_norms_out / torch.clamp(p_norms_in, min=1e-12)
                n_out_f = out_mask.float().sum(dim=1)
                n_non_f = (~out_mask).float().sum(dim=1)
                rr_out = torch.where(
                    n_out_f > 0,
                    (rr * out_mask.float()).sum(dim=1) / torch.clamp(n_out_f, min=1.0),
                    torch.full_like(n_out_f, float("nan")),
                )
                rr_non = (rr * (~out_mask).float()).sum(dim=1) / torch.clamp(n_non_f, min=1.0)

                out[l] = {
                    "q_g": q[:, :, cls_idx, :].float().cpu(),
                    "k_patch": k[:, :, patch_idx, :].half().cpu(),
                    "q_patches": q[:, :, patch_idx, :].half().cpu(),
                    "cls_attn_patch": p_attn.float().cpu(),
                    "head_weights": w_h.float().cpu(),
                    "patch_norms": p_norms_out.float().cpu(),
                    "out_mask": out_mask.cpu(),
                    "out_token_count": n_out_f.cpu(),
                    "out_attn_mass": out_attn_mass.float().cpu(),
                    "out_share_kobayashi": share_out.float().cpu(),
                    "rr_out": rr_out.float().cpu(),
                    "rr_non_out": rr_non.float().cpu(),
                    "scale": scale,
                    "grid": layout["grid"],
                }
                z = z_out
            else:
                z = blk(z_in)
        return out

    if adapter.family == "open_clip_vit":
        vt = adapter._visual(model)
        layout = adapter.token_layout(model)
        cls_idx = layout["cls_idx"]
        patch_idx = layout["patch_idx"]
        z = vt.conv1(x).reshape(x.shape[0], vt.conv1.out_channels, -1).permute(0, 2, 1)
        cls = vt.class_embedding.to(z.dtype).expand(z.shape[0], 1, -1)
        z = torch.cat([cls, z], dim=1) + vt.positional_embedding.to(z.dtype)
        z = vt.patch_dropout(z)
        z = vt.ln_pre(z)

        for l, blk in enumerate(vt.transformer.resblocks[: max_l + 1]):
            z_in = z
            if l in layer_set:
                a = blk.attn
                B, T, _ = z.shape
                H_n, d_h = a.num_heads, a.head_dim
                zn = blk.ln_1(z)
                Wq, Wk, Wv = a.in_proj_weight.chunk(3, dim=0)
                bq, bk, bv = a.in_proj_bias.chunk(3, dim=0)
                q = (zn @ Wq.T + bq).reshape(B, T, H_n, d_h).transpose(1, 2)
                k = (zn @ Wk.T + bk).reshape(B, T, H_n, d_h).transpose(1, 2)
                v = (zn @ Wv.T + bv).reshape(B, T, H_n, d_h).transpose(1, 2)
                scale = float(d_h ** -0.5)
                attn_row = attn_probs(q[:, :, cls_idx : cls_idx + 1], k, scale).squeeze(2)
                W_O, _, gamma = get_output_proj_and_layerscale(adapter, model, l)
                w_h = compute_head_weights(attn_row, v, W_O, gamma=gamma)
                p_attn = patch_attention(q[:, :, cls_idx, :], k[:, :, patch_idx, :], scale)

                z_out = blk(z_in)
                p_in = z_in[:, patch_idx, :].float()
                p_out = z_out[:, patch_idx, :].float()
                p_norms_in = torch.linalg.norm(p_in, dim=-1)
                p_norms_out = torch.linalg.norm(p_out, dim=-1)

                med = p_norms_out.median(dim=1, keepdim=True).values
                mad = (p_norms_out - med).abs().median(dim=1, keepdim=True).values
                out_mask = p_norms_out > (med + float(k_mad) * mad)

                attn_patch_raw = attn_row[:, :, patch_idx].mean(dim=1)
                out_attn_mass = (attn_patch_raw * out_mask.float()).sum(dim=1)

                c_all = routing.token_contributions(attn_row, v, W_O, gamma=gamma, return_vectors=False).float()
                c_i = c_all[:, patch_idx]
                share_out = (c_i * out_mask.float()).sum(dim=1) / torch.clamp(c_all.sum(dim=1), min=1e-12)

                rr = p_norms_out / torch.clamp(p_norms_in, min=1e-12)
                n_out_f = out_mask.float().sum(dim=1)
                n_non_f = (~out_mask).float().sum(dim=1)
                rr_out = torch.where(
                    n_out_f > 0,
                    (rr * out_mask.float()).sum(dim=1) / torch.clamp(n_out_f, min=1.0),
                    torch.full_like(n_out_f, float("nan")),
                )
                rr_non = (rr * (~out_mask).float()).sum(dim=1) / torch.clamp(n_non_f, min=1.0)

                out[l] = {
                    "q_g": q[:, :, cls_idx, :].float().cpu(),
                    "k_patch": k[:, :, patch_idx, :].half().cpu(),
                    "q_patches": q[:, :, patch_idx, :].half().cpu(),
                    "cls_attn_patch": p_attn.float().cpu(),
                    "head_weights": w_h.float().cpu(),
                    "patch_norms": p_norms_out.float().cpu(),
                    "out_mask": out_mask.cpu(),
                    "out_token_count": n_out_f.cpu(),
                    "out_attn_mass": out_attn_mass.float().cpu(),
                    "out_share_kobayashi": share_out.float().cpu(),
                    "rr_out": rr_out.float().cpu(),
                    "rr_non_out": rr_non.float().cpu(),
                    "scale": scale,
                    "grid": layout["grid"],
                }
                z = z_out
            else:
                z = blk(z_in)
        return out

    raise NotImplementedError(f"Unsupported adapter family: {adapter.family!r}")


# --------------------------------------------------------------------------- Dataset loading & GT preparation
def load_dataset_samples(args):
    if args.dataset == "cub":
        if not args.cub_dir:
            raise ValueError("--cub_dir is required for --dataset cub")
        split_f = None if (args.split_file and args.split_file.lower() == "none") else args.split_file
        samples = load_cub_pilot_split(
            args.cub_dir,
            n_images=args.limit or (5794 if split_f is None else 500),
            seed=args.seed,
            split_file=split_f,
        )
        return [{"id": str(s.cub_id), "image_path": s.image_path, "kind": "cub", "raw": s} for s in samples]

    if args.dataset == "imagenet":
        if not args.images_dir or not args.imagenet_xml_dir:
            raise ValueError("--images_dir and --imagenet_xml_dir are required for --dataset imagenet")
        split_f = args.split_file
        if split_f == str(REPO_ROOT / "configs" / "splits" / "cub_pilot_500_seed0.txt"):
            split_f = str(REPO_ROOT / "configs" / "splits" / "imagenet_pilot_1000_seed0.txt")
        samples = load_imagenet_val_pilot_split(
            args.images_dir,
            args.imagenet_xml_dir,
            n_images=args.limit or 1000,
            seed=args.seed,
            split_file=split_f,
        )
        return [{"id": s.image_id, "image_path": s.image_path, "kind": "imagenet", "raw": s} for s in samples]

    raise ValueError(f"Unsupported dataset: {args.dataset!r}")


def prepare_gt(items: list[dict], target_size: int) -> tuple[np.ndarray, list[list[tuple[float, float, float, float]]]]:
    masks = np.zeros((len(items), target_size, target_size), dtype=bool)
    boxes_list = []
    for i, it in enumerate(items):
        with Image.open(it["image_path"]) as im:
            ow, oh = im.size
        if it["kind"] == "cub":
            m, t_box = get_transformed_gt_mask(it["raw"], ow, oh, target_size, prefer_seg=True)
            masks[i] = m.astype(bool)
            boxes_list.append([t_box])
        else:
            m, t_boxes = get_transformed_imagenet_gt_mask(it["raw"], ow, oh, target_size)
            masks[i] = m.astype(bool)
            boxes_list.append(t_boxes)
    return masks, boxes_list


# --------------------------------------------------------------------------- Single-model unified core runner
@torch.no_grad()
def run_one_model_core(
    model_id: str,
    items: list[dict],
    gt_cache: dict[int, tuple],
    reg_meta: dict[str, dict],
    device: torch.device,
    weights_cache_dir: Path,
    *,
    dataset_name: str,
    batch_size: int = 32,
    layer_chunk: int = 4,
    seed: int = 0,
    smoke_random: bool = False,
) -> dict:
    t0 = time.perf_counter()
    adapter, model, mean, std, target_size = load_pilot_model(
        model_id, device, weights_cache_dir, smoke_random=smoke_random,
    )
    tf = build_image_transform(target_size, mean, std)
    n_img = len(items)

    if target_size not in gt_cache:
        gt_cache[target_size] = prepare_gt(items, target_size)
    gt_masks_np, gt_boxes_list = gt_cache[target_size]
    gt_masks_u8 = gt_masks_np.astype(np.uint8)

    n_blocks = adapter.n_blocks(model)
    layers = last_third_blocks(n_blocks)
    last_l = layers[-1]

    # Process layers in chunks of <= layer_chunk (1 pass for 12-block ViTs; 2 passes for 24-block ViT-L -> low RAM!)
    layer_summaries: dict[int, dict] = {}
    layer_stats_for_cal: dict[int, dict] = {}
    cached_for_ralr: dict[int, dict] = {}  # keep lightweight arrays + betas for candidate layers

    extract_sec_total = 0.0
    for c_start in range(0, len(layers), layer_chunk):
        sub_layers = layers[c_start : c_start + layer_chunk]
        buf = {
            l: {
                k: []
                for k in (
                    "q_g", "k_patch", "q_patches", "cls_attn_patch", "head_weights",
                    "patch_norms", "out_token_count", "out_attn_mass", "out_share_kobayashi",
                    "rr_out", "rr_non_out",
                )
            }
            for l in sub_layers
        }
        scales, grids = {}, {}

        t_ext = time.perf_counter()
        for st in range(0, n_img, batch_size):
            en = min(n_img, st + batch_size)
            xb = torch.stack([tf(Image.open(items[i]["image_path"]).convert("RGB")) for i in range(st, en)], dim=0).to(device)
            ex = extract_batch_core(adapter, model, xb, sub_layers)
            for l in sub_layers:
                for k in buf[l]:
                    buf[l][k].append(ex[l][k])
                scales[l] = ex[l]["scale"]
                grids[l] = ex[l]["grid"]
        extract_sec_total += time.perf_counter() - t_ext

        for l in sub_layers:
            qg_t = torch.cat(buf[l].pop("q_g"), 0).float()
            kp_t = torch.cat(buf[l].pop("k_patch"), 0)        # fp16 on CPU
            qp_t = torch.cat(buf[l].pop("q_patches"), 0)      # fp16 on CPU
            ca_t = torch.cat(buf[l].pop("cls_attn_patch"), 0).float()
            wh_t = torch.cat(buf[l].pop("head_weights"), 0).float()
            pn_t = torch.cat(buf[l].pop("patch_norms"), 0).float()
            oc_np = torch.cat(buf[l].pop("out_token_count"), 0).numpy()
            om_np = torch.cat(buf[l].pop("out_attn_mass"), 0).numpy()
            os_np = torch.cat(buf[l].pop("out_share_kobayashi"), 0).numpy()
            rro_np = torch.cat(buf[l].pop("rr_out"), 0).numpy()
            rrn_np = torch.cat(buf[l].pop("rr_non_out"), 0).numpy()

            qg_np = qg_t.numpy()
            kp_np = kp_t.float().numpy()
            qp_np = qp_t.float().numpy()
            wh_np = wh_t.numpy()

            pca = qii.fit_query_pca(qg_np, k=min(qii.DEFAULT_PCA_K, qg_np.shape[-1], max(1, n_img - 1)))
            sc = score_layer_gpu(
                qg_np, kp_np, qp_np, wh_np, gt_masks_u8, scales[l], grids[l], pca,
                device=device, seeds=(seed,),
            )

            # Reuse exact M2 key-effect betas already computed inside score_layer_gpu!
            I_n, H_n, N_p, _ = kp_t.shape
            betas_l = torch.from_numpy(sc["keymaps_fp16"].astype(np.float32)).reshape(I_n, H_n, N_p)

            qii_s4_m, qii_s4_lo, qii_s4_hi = bootstrap_ci(sc["qii_weighted_by_s"]["S4"], seed=seed)
            ent_m, ent_lo, ent_hi = bootstrap_ci(sc["ent_weighted"], seed=seed)
            auc_m, auc_lo, auc_hi = bootstrap_ci(sc["auc_attn_weighted"], seed=seed)
            kd_m, kd_lo, kd_hi = bootstrap_ci(sc["omega2_weighted"], seed=seed)
            kauc_m, kauc_lo, kauc_hi = bootstrap_ci(sc["auc_km_weighted"], seed=seed)
            om_m, om_lo, om_hi = bootstrap_ci(om_np, seed=seed)
            os_m, os_lo, os_hi = bootstrap_ci(os_np, seed=seed)
            oc_m, _, _ = bootstrap_ci(oc_np, seed=seed)

            status_s4 = "degenerate_invariance" if ent_m > R.ENTROPY_CEILING else "eligible"
            layer_summaries[l] = {
                "layer": int(l),
                "layer_frac": round((l + 1) / float(n_blocks), 4),
                "qii_s1": round(float(np.nanmean(sc["qii_weighted_by_s"]["S1"])), 4),
                "qii_s2": round(float(np.nanmean(sc["qii_weighted_by_s"]["S2"])), 4),
                "qii_s3": round(float(np.nanmean(sc["qii_weighted_by_s"]["S3"])), 4),
                "qii_s4": round(qii_s4_m, 4),
                "qii_s4_ci95": [round(qii_s4_lo, 4), round(qii_s4_hi, 4)],
                "entropy_norm": round(ent_m, 4),
                "entropy_ci95": [round(ent_lo, 4), round(ent_hi, 4)],
                "box_auc_attn": round(auc_m, 4),
                "box_auc_attn_ci95": [round(auc_lo, 4), round(auc_hi, 4)],
                "omega2_key": round(kd_m, 4),
                "omega2_key_ci95": [round(kd_lo, 4), round(kd_hi, 4)],
                "box_auc_keymap": round(kauc_m, 4),
                "box_auc_keymap_ci95": [round(kauc_lo, 4), round(kauc_hi, 4)],
                "status_s4": status_s4,
                "out_token_count_mean": round(oc_m, 4),
                "out_attn_mass_mean": round(om_m, 4),
                "out_attn_mass_ci95": [round(om_lo, 4), round(om_hi, 4)],
                "out_share_kobayashi_mean": round(os_m, 4),
                "out_share_kobayashi_ci95": [round(os_lo, 4), round(os_hi, 4)],
                "residual_ratio_out_mean": round(float(np.nanmean(rro_np)), 4) if np.isfinite(rro_np).any() else None,
                "residual_ratio_non_out_mean": round(float(np.nanmean(rrn_np)), 4),
            }
            layer_stats_for_cal[l] = {
                "kd": kd_m,
                "qii_s4": qii_s4_m,
                "entropy": ent_m,
            }
            # Keep only lightweight tensors needed for RALR evaluation (~15 MB per layer!)
            cached_for_ralr[l] = {
                "cls_attn_patch": ca_t,
                "head_weights": wh_t,
                "patch_norms": pn_t,
                "betas": betas_l,
                "grid": grids[l],
            }
            del kp_t, qp_t, kp_np, qp_np, qg_t, qg_np
            gc.collect()
        del buf
        gc.collect()

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Unlabelled RALR selection & evaluation
    cal_sel = R.select_layer_and_branch(layer_stats_for_cal, tau_q=R.FROZEN_TAU_Q)
    l_star = int(cal_sel["l_star"])
    branch = str(cal_sel["branch"])
    gh, gw = cached_for_ralr[l_star]["grid"]

    ca_last = cached_for_ralr[last_l]["cls_attn_patch"]
    ca_ls = cached_for_ralr[l_star]["cls_attn_patch"]
    wh_ls = cached_for_ralr[l_star]["head_weights"]
    pn_ls = cached_for_ralr[l_star]["patch_norms"]
    betas_ls = cached_for_ralr[l_star]["betas"]

    per_img_auc = {m: np.full(n_img, np.nan, dtype=np.float64) for m in CORE_METHODS}
    per_img_pt = {m: np.full(n_img, np.nan, dtype=np.float64) for m in CORE_METHODS}
    per_img_otsu_hit = {m: np.full(n_img, np.nan, dtype=np.float64) for m in CORE_METHODS}
    per_img_otsu_fg = {m: np.full(n_img, np.nan, dtype=np.float64) for m in CORE_METHODS}

    score_bs = 128
    for st in range(0, n_img, score_bs):
        en = min(n_img, st + score_bs)
        gt_b = torch.from_numpy(gt_masks_np[st:en]).to(device)

        m_last = ca_last[st:en].mean(dim=1).to(device)
        m_ls = ca_ls[st:en].mean(dim=1).to(device)
        m_lsw = (ca_ls[st:en] * wh_ls[st:en].unsqueeze(-1)).sum(dim=1).to(device)
        q98 = torch.quantile(m_ls, 0.98, dim=1, keepdim=True)
        m_clip98 = torch.minimum(m_ls, q98)

        pn_b = pn_ls[st:en]
        med = pn_b.median(dim=1, keepdim=True).values
        mad = (pn_b - med).abs().median(dim=1, keepdim=True).values
        out_b = (pn_b > (med + 5.0 * mad)).to(device)
        m_noout = m_ls.masked_fill(out_b, 0.0)
        m_ralr = (betas_ls[st:en].to(device) * wh_ls[st:en].to(device).unsqueeze(-1)).sum(dim=1) if branch == "HIGH" else m_noout

        raw_dict = {
            "cls_last": m_last,
            "cls_l_star": m_ls,
            "cls_l_star_w": m_lsw,
            "cls_l_star_clip98": m_clip98,
            "cls_l_star_no_out": m_noout,
            "ralr_adaptive": m_ralr,
        }
        for meth, grid_flat in raw_dict.items():
            maps_t = _upsample_norm_batch(grid_flat.reshape(-1, gh, gw), target_size)
            per_img_auc[meth][st:en] = box_auc_torch(maps_t, gt_b.float()).cpu().numpy()
            B_cur = maps_t.shape[0]
            argm = maps_t.reshape(B_cur, -1).argmax(dim=1)
            gt_flat = gt_b.reshape(B_cur, -1)
            per_img_pt[meth][st:en] = gt_flat[torch.arange(B_cur, device=device), argm].float().cpu().numpy()
            maps_np = maps_t.cpu().numpy()
            for bi in range(B_cur):
                gi = st + bi
                obox, omask, _ = M.otsu_box(maps_np[bi])
                per_img_otsu_fg[meth][gi] = float(omask.mean())
                per_img_otsu_hit[meth][gi] = 1.0 if M.max_iou_any_box(obox, gt_boxes_list[gi]) >= 0.5 else 0.0

    del cached_for_ralr
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    methods_out = {}
    for meth in CORE_METHODS:
        am, alo, ahi = bootstrap_ci(per_img_auc[meth], seed=seed)
        ptm, ptlo, pthi = bootstrap_ci(per_img_pt[meth], seed=seed)
        om, olo, ohi = bootstrap_ci(per_img_otsu_hit[meth], seed=seed)
        of = per_img_otsu_fg[meth]
        degen = float(np.mean((of < 0.02) | (of > 0.80)))
        methods_out[meth] = {
            "box_auc": {"mean": round(am, 4), "ci95": [round(alo, 4), round(ahi, 4)], "tunes_on_boxes": False},
            "pointing": {"mean": round(ptm, 4), "ci95": [round(ptlo, 4), round(pthi, 4)], "tunes_on_boxes": False},
            "corloc_otsu": {
                "mean": round(om, 4),
                "ci95": [round(olo, 4), round(ohi, 4)],
                "mean_fg_frac": round(float(np.nanmean(of)), 4),
                "degen_frac_outside_002_080": round(degen, 4),
                "tunes_on_boxes": False,
            },
        }

    paired_diffs = {}
    for base_m in ("cls_l_star", "cls_last", "cls_l_star_w", "cls_l_star_clip98", "cls_l_star_no_out"):
        paired_diffs[f"ralr_adaptive_minus_{base_m}"] = {
            "box_auc": paired_bootstrap_diff_ci(per_img_auc["ralr_adaptive"], per_img_auc[base_m], seed=seed),
            "corloc_otsu": paired_bootstrap_diff_ci(per_img_otsu_hit["ralr_adaptive"], per_img_otsu_hit[base_m], seed=seed),
        }

    # Headline model-level aggregates (matching thesis H1/R1 conventions)
    max_clean_auc = max(v["box_auc_attn"] for v in layer_summaries.values())
    max_out_attn = max(v["out_attn_mass_mean"] for v in layer_summaries.values())
    max_out_share = max(v["out_share_kobayashi_mean"] for v in layer_summaries.values())
    rm = reg_meta.get(model_id, {})

    res = {
        "model_id": model_id,
        "dataset": dataset_name,
        "objective": rm.get("objective", "unknown"),
        "objective_group": _objective_group(rm.get("objective", "unknown")),
        "arch": rm.get("arch", "unknown"),
        "params_m": rm.get("params_m"),
        "depth": int(n_blocks),
        "registers": rm.get("registers", 0),
        "resolution": int(target_size),
        "n_images": int(n_img),
        "layers": {str(k): v for k, v in layer_summaries.items()},
        "calibration": cal_sel,
        "ralr_methods": methods_out,
        "ralr_paired_diffs": paired_diffs,
        "model_summary": {
            "l_star": l_star,
            "qii_s4_at_l_star": layer_summaries[l_star]["qii_s4"],
            "omega2_key_at_l_star": layer_summaries[l_star]["omega2_key"],
            "clean_box_auc_at_l_star": methods_out["cls_l_star"]["box_auc"]["mean"],
            "clean_box_auc_max_last_third": round(max_clean_auc, 4),
            "ralr_box_auc": methods_out["ralr_adaptive"]["box_auc"]["mean"],
            "delta_box_auc_ralr": round(methods_out["ralr_adaptive"]["box_auc"]["mean"] - methods_out["cls_l_star"]["box_auc"]["mean"], 4),
            "cls_otsu_corloc": methods_out["cls_l_star"]["corloc_otsu"]["mean"],
            "ralr_otsu_corloc": methods_out["ralr_adaptive"]["corloc_otsu"]["mean"],
            "out_attn_mass_at_l_star": layer_summaries[l_star]["out_attn_mass_mean"],
            "out_attn_mass_max_last_third": round(max_out_attn, 4),
            "out_share_kobayashi_max_last_third": round(max_out_share, 4),
            "out_token_count_last": layer_summaries[last_l]["out_token_count_mean"],
        },
        "extract_sec": round(extract_sec_total, 2),
        "total_sec": round(time.perf_counter() - t0, 2),
    }
    print(
        f"[{model_id}] DONE in {res['total_sec']:.1f}s | l*={l_star} | "
        f"QII_S4={res['model_summary']['qii_s4_at_l_star']:.3f} | "
        f"OUT_mass={100*res['model_summary']['out_attn_mass_at_l_star']:.1f}% | "
        f"AUC: {res['model_summary']['clean_box_auc_at_l_star']:.4f}->{res['model_summary']['ralr_box_auc']:.4f} | "
        f"Otsu: {100*res['model_summary']['cls_otsu_corloc']:.1f}%->{100*res['model_summary']['ralr_otsu_corloc']:.1f}%",
        flush=True,
    )
    return res


def _compute_cross_model_stats(results: dict[str, dict]) -> dict:
    non_mae = [r for m, r in results.items() if m != "mae_vitb16"]
    ssl = [r for r in non_mae if r["objective_group"] == "SSL"]
    sup = [r for r in non_mae if r["objective_group"] == "Label/Text"]

    stats: dict = {
        "n_models_total": len(results),
        "n_non_mae": len(non_mae),
        "n_ssl": len(ssl),
        "n_label_text": len(sup),
    }

    if ssl and sup:
        ssl_auc = [r["model_summary"]["clean_box_auc_at_l_star"] for r in ssl]
        sup_auc = [r["model_summary"]["clean_box_auc_at_l_star"] for r in sup]
        u_auc = mannwhitneyu(ssl_auc, sup_auc, alternative="two-sided")

        ssl_out = [r["model_summary"]["out_attn_mass_max_last_third"] for r in ssl]
        sup_out = [r["model_summary"]["out_attn_mass_max_last_third"] for r in sup]
        u_out = mannwhitneyu(sup_out, ssl_out, alternative="two-sided")

        stats["h1_clean_box_auc_ssl_vs_labeltext"] = {
            "ssl_mean": round(float(np.mean(ssl_auc)), 4),
            "ssl_min": round(float(np.min(ssl_auc)), 4),
            "label_text_mean": round(float(np.mean(sup_auc)), 4),
            "label_text_max": round(float(np.max(sup_auc)), 4),
            "zero_overlap": bool(np.min(ssl_auc) > np.max(sup_auc)),
            "mann_whitney_u": float(u_auc.statistic),
            "u_max": int(len(ssl) * len(sup)),
            "p_two_sided": float(u_auc.pvalue),
        }
        stats["out_attn_mass_labeltext_vs_ssl"] = {
            "ssl_mean": round(float(np.mean(ssl_out)), 4),
            "label_text_mean": round(float(np.mean(sup_out)), 4),
            "mann_whitney_u": float(u_out.statistic),
            "p_two_sided": float(u_out.pvalue),
        }

    if len(non_mae) >= 3:
        xs_auc = np.array([r["model_summary"]["clean_box_auc_at_l_star"] for r in non_mae], dtype=float)
        xs_out = np.array([r["model_summary"]["out_attn_mass_max_last_third"] for r in non_mae], dtype=float)
        ys_d = np.array([r["model_summary"]["delta_box_auc_ralr"] for r in non_mae], dtype=float)
        if np.std(xs_auc) > 1e-9:
            lr_fr = linregress(xs_auc, ys_d)
            stats["floor_raiser_regression"] = {
                "slope": round(float(lr_fr.slope), 4),
                "r2": round(float(lr_fr.rvalue ** 2), 4),
                "p_value": float(lr_fr.pvalue),
            }
        if np.std(xs_out) > 1e-9:
            lr_r1 = linregress(xs_out, ys_d)
            stats["r1_out_mass_regression"] = {
                "slope": round(float(lr_r1.slope), 4),
                "r2": round(float(lr_r1.rvalue ** 2), 4),
                "p_value": float(lr_r1.pvalue),
            }

    if non_mae:
        w_auc = sum(1 for r in non_mae if r["model_summary"]["delta_box_auc_ralr"] > 0)
        w_otsu = sum(1 for r in non_mae if r["model_summary"]["ralr_otsu_corloc"] > r["model_summary"]["cls_otsu_corloc"])
        stats["ralr_sign_tests"] = {
            "wins_box_auc": w_auc,
            "p_box_auc_two_sided": float(binomtest(w_auc, len(non_mae), 0.5, alternative="two-sided").pvalue),
            "wins_otsu": w_otsu,
            "p_otsu_two_sided": float(binomtest(w_otsu, len(non_mae), 0.5, alternative="two-sided").pvalue),
        }
    return stats


def _write_layer_csv(out_path: Path, results: dict[str, dict]) -> None:
    cols = [
        "model_id", "objective", "objective_group", "params_m", "depth", "registers",
        "layer", "layer_frac", "resolution", "n_images",
        "qii_s1", "qii_s2", "qii_s3", "qii_s4", "entropy_norm", "status_s4",
        "omega2_key", "box_auc_attn", "box_auc_keymap",
        "out_token_count_mean", "out_attn_mass_mean", "out_share_kobayashi_mean",
        "residual_ratio_out_mean", "residual_ratio_non_out_mean",
    ]
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for mid, r in results.items():
            for _, lv in sorted(r["layers"].items(), key=lambda kv: int(kv[0])):
                row = {
                    "model_id": mid,
                    "objective": r["objective"],
                    "objective_group": r["objective_group"],
                    "params_m": r["params_m"],
                    "depth": r["depth"],
                    "registers": r["registers"],
                    "resolution": r["resolution"],
                    "n_images": r["n_images"],
                    **{k: lv.get(k) for k in cols if k in lv},
                }
                w.writerow(row)


def _print_table(results: dict[str, dict], stats: dict) -> None:
    print("\n" + "=" * 118)
    print(f"{'Model':<32} | {'Group':<10} | {'l*':>2} | {'QII_S4':>6} | {'OUT%':>6} | {'CLS AUC':>7} | {'RALR AUC':>8} | {'dAUC':>7} | {'Otsu C->R':>13}")
    print("-" * 118)
    for mid, r in results.items():
        ms = r["model_summary"]
        otsu_s = f"{100*ms['cls_otsu_corloc']:4.1f}->{100*ms['ralr_otsu_corloc']:4.1f}%"
        print(
            f"{mid:<32} | {r['objective_group']:<10} | {ms['l_star']:>2} | {ms['qii_s4_at_l_star']:6.3f} | "
            f"{100*ms['out_attn_mass_max_last_third']:5.1f}% | {ms['clean_box_auc_at_l_star']:7.4f} | "
            f"{ms['ralr_box_auc']:8.4f} | {ms['delta_box_auc_ralr']:+7.4f} | {otsu_s:>13}"
        )
    print("=" * 118)
    if "h1_clean_box_auc_ssl_vs_labeltext" in stats:
        h1 = stats["h1_clean_box_auc_ssl_vs_labeltext"]
        print(
            f"H1 Clean box-AUC ({stats['n_ssl']} SSL vs {stats['n_label_text']} Label/Text): "
            f"U = {h1['mann_whitney_u']:.0f}/{h1['u_max']}, p = {h1['p_two_sided']:.6g}, "
            f"zero_overlap={h1['zero_overlap']} (SSL min={h1['ssl_min']:.4f} vs Label/Text max={h1['label_text_max']:.4f})"
        )
    if "floor_raiser_regression" in stats:
        fr = stats["floor_raiser_regression"]
        print(f"Floor-Raiser: slope={fr['slope']:.3f}, R²={fr['r2']:.3f}, p={fr['p_value']:.5g}")
    if "r1_out_mass_regression" in stats:
        r1 = stats["r1_out_mass_regression"]
        print(f"R1 OUT mass -> ΔAUC: slope={r1['slope']:.3f}, R²={r1['r2']:.3f}, p={r1['p_value']:.5g}")
    print("", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Post-Thesis Upgrade #2: Unified Zoo-24 Core Suite Runner.")
    ap.add_argument("--dataset", choices=("cub", "imagenet"), required=True)
    ap.add_argument("--cub_dir", default=None)
    ap.add_argument("--images_dir", default=None)
    ap.add_argument("--imagenet_xml_dir", default=None)
    ap.add_argument("--split_file", default=str(REPO_ROOT / "configs" / "splits" / "cub_pilot_500_seed0.txt"))
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--models", default="augreg_vits16_in21k", help="'expansion12', 'zoo24', 'zoo12', or comma list")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--layer_chunk", type=int, default=4, help="Max layers buffered per forward pass (keeps ViT-L RAM < 3GB)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weights_cache_dir", default=str(Path.home() / ".cache/queryblind_weights"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke_random", action="store_true")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    items = load_dataset_samples(args)
    model_ids = resolve_model_ids(args.models)
    reg_meta = _load_registry_meta()
    print(f"Zoo-24 Core Suite ({args.dataset}): {len(items)} images, {len(model_ids)} models on {device}", flush=True)

    gt_cache = {}
    results = {}
    for mid in model_ids:
        done_path = out_dir / "models" / f"{mid}.json"
        if args.resume and done_path.exists():
            print(f"[{mid}] --resume: reusing {done_path}", flush=True)
            results[mid] = json.loads(done_path.read_text())
            continue
        res = run_one_model_core(
            mid, items, gt_cache, reg_meta, device, Path(args.weights_cache_dir),
            dataset_name=args.dataset, batch_size=args.batch_size, layer_chunk=args.layer_chunk,
            seed=args.seed, smoke_random=args.smoke_random,
        )
        _atomic_write_json(done_path, res)
        results[mid] = res

    stats = _compute_cross_model_stats(results)
    payload = {
        "git_sha": _git_sha(),
        "dataset": args.dataset,
        "n_images": len(items),
        "models": results,
        "cross_model_stats": stats,
    }
    _atomic_write_json(out_dir / "zoo24_core_report.json", payload)
    _write_layer_csv(out_dir / "summary_by_model_layer.csv", results)
    _print_table(results, stats)
    return payload


if __name__ == "__main__":
    main()
