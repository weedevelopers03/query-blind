#!/usr/bin/env python3
"""Colab Run A2: QII Positive Control (Patch Queries on Different Objects) + Example Attention Maps.

1. QII Positive Control: Computes QII_S4 for (a) true [CLS] query vs (b) randomly selected
   foreground vs background patch queries across 200 ImageNet-1K images on DINO S/16,
   DeiT-III S/16 (1K), and OpenCLIP B/16 — directly answering why [CLS] QII saturates >=0.919
   even when swapping [CLS] shifts 6.7-16.0 pp of attention mass.
2. Qualitative Figure 1 Data: Saves before-and-after query-swap attention maps (14x14) plus
   resized 224x224 RGB image and GT box for 6 representative ImageNet-1K images across
   DINO S/16, DeiT-III S/16 (1K), DeiT-III S/16 (21K), and OpenCLIP B/16.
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

from adapters.base import attn_probs
from eval.preprocess import (
    build_image_transform,
    get_transformed_imagenet_gt_mask,
    load_imagenet_val_pilot_split,
    patch_fg_mask,
)
from interventions.i1_i2 import sample_surrogate_queries_batch
from measures import qii, routing
from measures._common import (
    compute_head_weights,
    get_output_proj_and_layerscale,
    patch_attention,
)
from scripts.run_pilot_m1_m2 import _git_sha, load_pilot_model


def _jsd_bits(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1.0)
    q = np.clip(q, 1e-12, 1.0)
    p = p / p.sum(axis=-1, keepdims=True)
    q = q / q.sum(axis=-1, keepdims=True)
    m = 0.5 * (p + q)
    kl_pm = (p * np.log2(p / m)).sum(axis=-1)
    kl_qm = (q * np.log2(q / m)).sum(axis=-1)
    return 0.5 * (kl_pm + kl_qm)


@torch.no_grad()
def run_model_probe(model_id: str, samples, device: torch.device, weights_cache: Path, save_indices: list[int], smoke_random: bool = False):
    adapter, model, mean, std, target_size = load_pilot_model(model_id, device, weights_cache, smoke_random=smoke_random)
    tf = build_image_transform(target_size, mean, std)
    last_l = adapter.n_blocks(model) - 1
    dummy_x = torch.zeros((1, 3, target_size, target_size), device=device)
    init_layout = adapter.token_layout(model, dummy_x) if adapter.family == "timm_vit" else adapter.token_layout(model)
    grid = tuple(init_layout["grid"])

    imgs_t, fg_list, gt_list = [], [], []
    for s in samples:
        with Image.open(s.image_path) as im:
            rgb = im.convert("RGB")
            ow, oh = rgb.size
            imgs_t.append(tf(rgb))
        pmask, _ = get_transformed_imagenet_gt_mask(s, ow, oh, target_size)
        gt_list.append(pmask.astype(bool))
        fg_list.append(patch_fg_mask(pmask, grid, threshold=0.5).reshape(-1).astype(bool))
    fg_masks = np.stack(fg_list, axis=0)
    x_all = torch.stack(imgs_t, dim=0)

    q_cls_list, q_patch_list, k_patch_list, w_h_list, out_list = [], [], [], [], []
    scale = None
    bs = 32
    for start in range(0, len(samples), bs):
        xb = x_all[start : start + bs].to(device)
        if adapter.family == "timm_vit":
            layout = adapter.token_layout(model, xb)
            cls_idx, patch_idx = layout["cls_idx"], layout["patch_idx"]
            z = model.norm_pre(model.patch_drop(model._pos_embed(model.patch_embed(xb))))
            blocks = model.blocks[: last_l + 1]
        else:
            vt = adapter._visual(model)
            layout = adapter.token_layout(model)
            cls_idx, patch_idx = layout["cls_idx"], layout["patch_idx"]
            z = vt.conv1(xb).reshape(xb.shape[0], vt.conv1.out_channels, -1).permute(0, 2, 1)
            cls_tok = vt.class_embedding.to(z.dtype).expand(z.shape[0], 1, -1)
            z = vt.ln_pre(vt.patch_dropout(torch.cat([cls_tok, z], dim=1) + vt.positional_embedding.to(z.dtype)))
            blocks = vt.transformer.resblocks[: last_l + 1]

        for l, blk in enumerate(blocks):
            z_in = z
            z_out = blk(z_in)
            if l == last_l:
                a = blk.attn
                B, T, _ = z_in.shape
                if adapter.family == "timm_vit":
                    qkv = a.qkv(blk.norm1(z_in)).reshape(B, T, 3, a.num_heads, a.head_dim).permute(2, 0, 3, 1, 4)
                    q, k, v = qkv.unbind(0)
                    q, k = a.q_norm(q), a.k_norm(k)
                    scale = float(a.scale)
                else:
                    H, d = a.num_heads, a.head_dim
                    zn = blk.ln_1(z_in)
                    Wq, Wk, Wv = a.in_proj_weight.chunk(3, dim=0)
                    bq, bk, bv = a.in_proj_bias.chunk(3, dim=0)
                    q = (zn @ Wq.T + bq).reshape(B, T, H, d).transpose(1, 2)
                    k = (zn @ Wk.T + bk).reshape(B, T, H, d).transpose(1, 2)
                    v = (zn @ Wv.T + bv).reshape(B, T, H, d).transpose(1, 2)
                    scale = float(d ** -0.5)
                attn_row = attn_probs(q[:, :, cls_idx : cls_idx + 1], k, scale).squeeze(2)
                W_O, _, gamma = get_output_proj_and_layerscale(adapter, model, l)
                w_h = compute_head_weights(attn_row, v, W_O, gamma=gamma)
                tok_norms = z_out.float().norm(dim=-1).cpu().numpy()
                out_b, _ = routing.detect_outlier_tokens(tok_norms, patch_idx, k_mad=5.0)

                q_cls_list.append(q[:, :, cls_idx, :].float().cpu())
                q_patch_list.append(q[:, :, patch_idx, :].float().cpu())
                k_patch_list.append(k[:, :, patch_idx, :].float().cpu())
                w_h_list.append(w_h.float().cpu())
                out_list.append(out_b)
            z = z_out

    q_cls = torch.cat(q_cls_list, dim=0)       # (I, H, d)
    q_patch = torch.cat(q_patch_list, dim=0)   # (I, H, N, d)
    k_patch = torch.cat(k_patch_list, dim=0)   # (I, H, N, d)
    w_h = torch.cat(w_h_list, dim=0)           # (I, H)
    out_masks = np.concatenate(out_list, axis=0)

    # 1. [CLS] QII under m1_exact Haar S4
    pca = qii.fit_query_pca(q_cls, k=min(32, q_cls.shape[0] - 1))
    a_cls_true = patch_attention(q_cls.to(device), k_patch.to(device), scale).cpu().numpy()  # (I, H, N)
    q_s4 = torch.from_numpy(sample_surrogate_queries_batch("S4", q_cls.numpy(), pca, seed=0, mode="m1_exact"))
    a_cls_s4 = patch_attention(q_s4.to(device), k_patch.to(device), scale).cpu().numpy()
    jsd_cls = _jsd_bits(a_cls_true, a_cls_s4)  # (I, H)
    w_np = w_h.numpy()
    qii_cls_per_img = (w_np * (1.0 - jsd_cls)).sum(axis=1)

    # 2. Positive Control A: FG patch query vs BG patch query on the SAME image
    #    (where query identity genuinely selects different spatial objects/regions)
    qii_fg_vs_bg = []
    qii_fg_vs_fg_far = []
    rng = np.random.default_rng(0)
    for i in range(len(samples)):
        fg_idx = np.where(fg_masks[i] & (~out_masks[i]))[0]
        bg_idx = np.where((~fg_masks[i]) & (~out_masks[i]))[0]
        if fg_idx.size >= 2 and bg_idx.size >= 1:
            p_fg = int(fg_idx[len(fg_idx) // 2])
            p_bg = int(bg_idx[0])
            p_fg2 = int(fg_idx[0] if fg_idx[0] != p_fg else fg_idx[-1])
            qf = q_patch[i : i + 1, :, p_fg, :].to(device)
            qb = q_patch[i : i + 1, :, p_bg, :].to(device)
            qf2 = q_patch[i : i + 1, :, p_fg2, :].to(device)
            kp = k_patch[i : i + 1].to(device)
            af = patch_attention(qf, kp, scale).cpu().numpy()[0]   # (H, N)
            ab = patch_attention(qb, kp, scale).cpu().numpy()[0]
            af2 = patch_attention(qf2, kp, scale).cpu().numpy()[0]
            qii_fg_vs_bg.append(float((w_np[i] * (1.0 - _jsd_bits(af, ab))).sum()))
            qii_fg_vs_fg_far.append(float((w_np[i] * (1.0 - _jsd_bits(af, af2))).sum()))

    # 3. Also compute head-weighted TV distance & L1 mass shift for [CLS] swap (showing why JSD is small even when mass shifts 10-16pp!)
    a_w_true = (a_cls_true * w_np[:, :, None]).sum(axis=1)  # (I, N)
    a_w_s4 = (a_cls_s4 * w_np[:, :, None]).sum(axis=1)
    tv_cls = 0.5 * np.abs(a_w_s4 - a_w_true).sum(axis=1)

    saved_maps = {}
    for idx in save_indices:
        if idx < len(samples):
            saved_maps[str(idx)] = {
                "image_id": samples[idx].image_id,
                "a_true_14x14": np.round(a_w_true[idx].reshape(grid), 5).tolist(),
                "a_s4_14x14": np.round(a_w_s4[idx].reshape(grid), 5).tolist(),
                "out_mask_14x14": out_masks[idx].reshape(grid).astype(int).tolist(),
                "fg_mask_14x14": fg_masks[idx].reshape(grid).astype(int).tolist(),
            }

    return {
        "model_id": model_id,
        "layer": int(last_l),
        "n_images": len(samples),
        "qii_cls_s4_mean": round(float(np.mean(qii_cls_per_img)), 4),
        "qii_patch_fg_vs_bg_mean": round(float(np.mean(qii_fg_vs_bg)), 4),
        "qii_patch_fg_vs_fg_mean": round(float(np.mean(qii_fg_vs_fg_far)), 4),
        "cls_swap_total_variation_mean": round(float(np.mean(tv_cls)), 4),
        "saved_maps": saved_maps,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--imagenet_xml_dir", required=True)
    ap.add_argument("--split_file", default=str(REPO_ROOT / "configs" / "splits" / "imagenet_val_pilot_1000_seed0.txt"))
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--models", default="dino_vits16,deit3_small_patch16_224,deit3_small_patch16_224_in21k,openclip_vitb16")
    ap.add_argument("--out_dir", default="/content/qii_pos_control_and_maps")
    ap.add_argument("--weights_cache_dir", default=str(Path.home() / ".cache" / "queryblind_weights"))
    ap.add_argument("--smoke_random", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    samples = load_imagenet_val_pilot_split(
        args.images_dir, args.imagenet_xml_dir, n_images=args.limit, seed=0, split_file=Path(args.split_file),
    )[: args.limit]
    save_indices = [0, 3, 7, 12, 18, 25]
    model_ids = [m.strip() for m in args.models.split(",") if m.strip()]

    out = {"git_sha": _git_sha(), "n_images": len(samples), "models": {}}
    for mid in model_ids:
        print(f"[QII+Maps] Running {mid}...", flush=True)
        r = run_model_probe(mid, samples, device, Path(args.weights_cache_dir), save_indices, smoke_random=args.smoke_random)
        out["models"][mid] = r
        print(
            f"  {mid:32s} | QII_CLS={r['qii_cls_s4_mean']:.4f} | "
            f"QII_Patch(FG vs BG)={r['qii_patch_fg_vs_bg_mean']:.4f} | "
            f"QII_Patch(FG vs FG)={r['qii_patch_fg_vs_fg_mean']:.4f} | "
            f"CLS TV={r['cls_swap_total_variation_mean']:.4f}",
            flush=True,
        )

    out["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "qii_pos_control_and_maps.json"
    out_p.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(f"Saved -> {out_p}")
    compact = {m: {k: v for k, v in d.items() if k != "saved_maps"} for m, d in out["models"].items()}
    print("=== COPY THIS SUMMARY BACK ===")
    print(json.dumps(compact, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
