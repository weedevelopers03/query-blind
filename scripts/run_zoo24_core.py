#!/usr/bin/env python3
"""Post-Thesis Upgrade #2: Unified Zoo-24 Core Runner (100% Methodology Guide compliant).

Computes all core paper metrics for any model in ZOO24_SPECS (including 24-block ViT-Large models)
under the exact matched 14x14 protocol (Guide §1.5: 224px for /16, 196px for /14) on:
  - --dataset cub       (exact 500-image CUB pilot split or full 5,794 with --split_file none)
  - --dataset imagenet  (exact 1,000-image ImageNet-1K val pilot split)

Guide compliance verified per model:
  0. Automatic §1.3 correctness gate before extraction (refuses to run if violated):
       * Test 1: Attention reconstruction max abs err < 1e-4 in fp32
       * Test 2: Attention-branch + LayerScale reconstruction max abs err < 1e-4
       * Test 3: Token-layout bright-square spatial check (catches row/col transposition)
       * Test 4: Register norm ratio check when registers > 0
  1. All last-third layers (4 layers for 12-block ViT-S/B; 8 layers for 24-block ViT-L):
       * M1 (§2): QII_S1..S4 over 5 fixed surrogate seeds (0..4) + 95% CI, normalized entropy + CI, status_s4
       * M2 (§3): Key Dominance omega^2_key (|Q|=64 fixed) + 95% CI, clean [CLS] box-AUC + CI, key-map box-AUC + CI
       * M3 (§4): Exact routing.routing_decomposition_batch (OUT overrides FG/BG, >=50% patch FG overlap):
         bss_raw, bss_norm (+ CI), bss_norm_alt, share_fg/bg/out/reg/self, exact residual_ratio = ||x_g|| / ||Delta_g||,
         out_token_count_mean, and A2/R1 out_attn_mass_mean (% [CLS] attention mass on OUT tokens)
  2. Unlabelled RALR (§7 & §9.2): l*, branch (frozen tau_q=0.5), cls_last, cls_l_star, cls_l_star_w,
     cls_l_star_clip98, cls_l_star_no_out, ralr_adaptive -> box-AUC, Pointing, Otsu CorLoc@0.5 + degeneracy rate + CIs.
  3. Proposal p.5 & Guide §10.1/§13.1 set separation: tags every model with its Proposal set (A/B/C/E/F) and
     reports H1 Mann-Whitney U both across all non-MAE sets and strictly within Sets A-C (excluding Set E).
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
    patch_fg_mask,
)
from extract.cache import last_third_blocks
from measures import qii, routing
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
CORRECTNESS_TOL = 1e-4


def _sanitize_rfc8259(obj):
    if isinstance(obj, float):
        if not np.isfinite(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_rfc8259(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_rfc8259(v) for v in obj]
    return obj


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_sanitize_rfc8259(payload), indent=2, allow_nan=False))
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


# --------------------------------------------------------------------------- Guide §1.3 Automatic Correctness Gate
@torch.no_grad()
def verify_checkpoint_correctness(
    adapter,
    model,
    target_size: int,
    device: torch.device,
    *,
    expected_registers: int = 0,
    tol: float = CORRECTNESS_TOL,
    enforce_register_norm: bool = False,
) -> dict:
    """Run Guide §1.3 Tests 1-4 on the live loaded checkpoint before extraction. Raises on any failure."""
    g = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn((1, 3, target_size, target_size), generator=g).to(device)
    l_mid = adapter.n_blocks(model) // 2
    l_last = adapter.n_blocks(model) - 1

    # Test 1: Attention reconstruction (< 1e-4 in fp32)
    if adapter.family == "open_clip_vit":
        z = adapter.residual_in(model, x, l_mid)
        blk = adapter._visual(model).transformer.resblocks[l_mid]
        zn = blk.ln_1(z)
        if isinstance(blk.attn, torch.nn.MultiheadAttention):
            _, real_attn = blk.attn(zn, zn, zn, need_weights=True, average_attn_weights=False)
        else:
            # open_clip 3.x custom Attention module: use PyTorch functional eager MHA directly
            a = blk.attn
            zn_lnd = zn.transpose(0, 1)
            _, real_attn = torch.nn.functional.multi_head_attention_forward(
                zn_lnd, zn_lnd, zn_lnd,
                embed_dim_to_check=zn.shape[-1],
                num_heads=a.num_heads,
                in_proj_weight=a.in_proj_weight,
                in_proj_bias=a.in_proj_bias,
                bias_k=None, bias_v=None, add_zero_attn=False, dropout_p=0.0,
                out_proj_weight=a.out_proj.weight, out_proj_bias=a.out_proj.bias,
                training=False, need_weights=True, average_attn_weights=False,
            )
        real_upd = blk.ls_1(blk.attention(q_x=zn))[:, 0]
    elif adapter.family == "timm_vit":
        blk = model.blocks[l_mid]
        captured: dict[str, torch.Tensor] = {}
        h = blk.attn.attn_drop.register_forward_pre_hook(lambda _m, inp: captured.setdefault("p", inp[0]))
        try:
            adapter.residual_in(model, x, l_mid + 1)
        finally:
            h.remove()
        real_attn = captured["p"]
        z = adapter.residual_in(model, x, l_mid)
        real_upd = blk.ls1(blk.attn(blk.norm1(z)))[:, adapter._cls(model)]
    elif adapter.family == "map_head":
        ap = model.attn_pool
        l_probe = adapter.n_blocks(model)
        z_final = adapter._patch_stream(model, x, l_probe)
        ours_upd = adapter.global_update(model, x, l_probe)
        ours_full = ours_upd + ap.mlp(ap.norm(ours_upd)) if ap.mlp is not None else ours_upd
        real_full = ap(z_final)
        upd_err = float((ours_full.float() - real_full.float()).abs().max().item())
        attn_err = upd_err  # end-to-end MAP-head check verifies attention + value + proj simultaneously
        if upd_err >= tol:
            raise RuntimeError(f"Guide §1.3 Test 1+2 FAILED (map_head): end-to-end err={upd_err:.2e} >= {tol}")
        real_attn = None  # already verified above
    elif adapter.family == "dinov3_hf":
        layers_mod = model.model.layer if hasattr(model, "model") and hasattr(model.model, "layer") else model.layer
        layer = layers_mod[l_mid]
        ls1_cap = {}
        h_ls1 = layer.layer_scale1.register_forward_hook(lambda _m, _i, o: ls1_cap.setdefault("upd", o.detach()))
        try:
            out_hf = model(x, output_attentions=True, output_hidden_states=True)
        finally:
            h_ls1.remove()
        real_attn = out_hf.attentions[l_mid]
        q_p, k_p, _ = adapter.get_qkv(model, x, l_mid)
        scaling = float(layer.attention.scaling)
        ours_attn = attn_probs(q_p, k_p, scaling)
        attn_err = float((ours_attn.float() - real_attn.float()).abs().max().item())
        if attn_err >= tol:
            raise RuntimeError(f"Guide §1.3 Test 1 FAILED (dinov3_hf post-RoPE): attention err={attn_err:.2e} >= {tol}")
        real_upd = ls1_cap["upd"][:, 0]
        ours_upd = adapter.global_update(model, x, l_mid)
        upd_err = float((ours_upd.float() - real_upd.float()).abs().max().item())
        if upd_err >= tol:
            raise RuntimeError(f"Guide §1.3 Test 2 FAILED (dinov3_hf): global_update err={upd_err:.2e} >= {tol}")
        real_attn = None  # already verified above
    else:
        raise NotImplementedError(f"Correctness gate not implemented for family {adapter.family!r}")

    if real_attn is not None:
        ours_attn = adapter.attention_probs(model, x, l_mid)
        attn_err = float((ours_attn.float() - real_attn.float()).abs().max().item())
        if attn_err >= tol:
            raise RuntimeError(f"Guide §1.3 Test 1 FAILED: attention reconstruction err={attn_err:.2e} >= {tol}")

        # Test 2: Attention-branch + LayerScale reconstruction (< 1e-4)
        ours_upd = adapter.global_update(model, x, l_mid)
        upd_err = float((ours_upd.float() - real_upd.float()).abs().max().item())
        if upd_err >= tol:
            raise RuntimeError(f"Guide §1.3 Test 2 FAILED: global_update reconstruction err={upd_err:.2e} >= {tol}")

    # Test 3: Token layout bright-square check (catches row/col transposition)
    layout = adapter.token_layout(model, x) if adapter.family == "timm_vit" else adapter.token_layout(model)
    gh, gw = layout["grid"]
    ps = target_size // gh
    # Place a bright 2x2-patch square strictly off-diagonal (row 2..4, col 9..11) to detect transposition!
    img_sq = torch.zeros((1, 3, target_size, target_size), device=device)
    r0, c0 = 2, min(9, gw - 2)
    img_sq[:, :, r0 * ps : (r0 + 2) * ps, c0 * ps : (c0 + 2) * ps] = 10.0
    if adapter.family in ("timm_vit", "map_head"):
        pe_out = model.patch_embed(img_sq)
        if pe_out.ndim == 4:  # dynamic_img_size=True returns (B, H, W, C)
            pe_out = pe_out.reshape(1, gh * gw, -1)
        patch_energy = (pe_out - model.patch_embed(torch.zeros_like(img_sq)).reshape(1, gh * gw, -1)).norm(dim=-1)[0]
    elif adapter.family == "dinov3_hf":
        emb = model.embeddings if hasattr(model, "embeddings") else model.model.embeddings
        pe = emb.patch_embeddings
        pe_out = pe(img_sq).flatten(2).transpose(1, 2)
        pe_zero = pe(torch.zeros_like(img_sq)).flatten(2).transpose(1, 2)
        patch_energy = (pe_out - pe_zero).norm(dim=-1)[0]
    else:
        vt = adapter._visual(model)
        pe_out = vt.conv1(img_sq).reshape(1, vt.conv1.out_channels, -1).permute(0, 2, 1)
        pe_zero = vt.conv1(torch.zeros_like(img_sq)).reshape(1, vt.conv1.out_channels, -1).permute(0, 2, 1)
        patch_energy = (pe_out - pe_zero).norm(dim=-1)[0]
    grid_energy = patch_energy.reshape(gh, gw).cpu().numpy()
    peak_r, peak_c = np.unravel_index(int(np.argmax(grid_energy)), (gh, gw))
    layout_ok = bool(r0 <= peak_r < r0 + 2 and c0 <= peak_c < c0 + 2)
    if not layout_ok:
        raise RuntimeError(
            f"Guide §1.3 Test 3 FAILED: bright-square peak at ({peak_r},{peak_c}), expected in [{r0}..{r0+1}]x[{c0}..{c0+1}]"
        )

    # Test 4: Register indexing check (verify count matches registry and log reg/patch norm ratio)
    reg_idx = list(layout.get("register_idx", []))
    if len(reg_idx) != int(expected_registers):
        raise RuntimeError(f"Guide §1.3 Test 4 FAILED: found {len(reg_idx)} registers, registry expects {expected_registers}")
    reg_ratio = None
    if reg_idx:
        z_last = adapter.residual_in(model, x, l_last)
        norms_last = z_last[0].float().norm(dim=-1)
        reg_mean = float(norms_last[reg_idx].mean().item())
        patch_med = float(norms_last[layout["patch_idx"]].median().item())
        reg_ratio = round(reg_mean / max(patch_med, 1e-12), 4)
        if enforce_register_norm and reg_mean <= patch_med:
            raise RuntimeError(
                f"Guide §1.3 Test 4 FAILED: register mean norm ({reg_mean:.3f}) <= patch median ({patch_med:.3f})"
            )

    try:
        from adapters.pos_embed_interp import interpolation_path
        pe_interp = interpolation_path(model)
    except Exception:
        pe_interp = {"path": "not_applicable"}

    return {
        "attn_recon_max_err": attn_err,
        "attn_recon_pass": True,
        "branch_recon_max_err": upd_err,
        "branch_recon_pass": True,
        "bright_square_peak_rc": [int(peak_r), int(peak_c)],
        "bright_square_pass": True,
        "n_registers_verified": len(reg_idx),
        "register_norm_ratio_random_img": reg_ratio,
        "pos_embed_interpolation": pe_interp,
    }


# --------------------------------------------------------------------------- Single-pass extractor (M1 + M2 + M3 exact)
@torch.no_grad()
def extract_batch_core(
    adapter,
    model,
    x: torch.Tensor,
    layers: list[int],
    *,
    k_mad: float = 5.0,
) -> dict[int, dict]:
    """Extract M1/M2 inputs + exact M3 (Kobayashi c_all, token_norms, x_g_in_norm, delta_g_norm) + OUT attn mass."""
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
            z_out = blk(z_in) if (l < max_l or l in layer_set) else z_in
            if l in layer_set:
                a = blk.attn
                B, T, _ = z_in.shape
                qkv = a.qkv(blk.norm1(z_in)).reshape(B, T, 3, a.num_heads, a.head_dim).permute(2, 0, 3, 1, 4)
                q, k, v = qkv.unbind(0)
                q, k = a.q_norm(q), a.k_norm(k)
                scale = float(a.scale)
                attn_row = attn_probs(q[:, :, cls_idx : cls_idx + 1], k, scale).squeeze(2)  # (B, H, T)
                W_O, b_O, gamma = get_output_proj_and_layerscale(adapter, model, l)
                w_h = compute_head_weights(attn_row, v, W_O, gamma=gamma)  # (B, H)
                p_attn = patch_attention(q[:, :, cls_idx, :], k[:, :, patch_idx, :], scale)  # (B, H, N)

                # Exact Guide §4.1-§4.3 M3 quantities:
                # 1. Kobayashi token contributions c_all (B, T) (summed over heads BEFORE norm, with LayerScale)
                c_all = routing.token_contributions(attn_row, v, W_O, gamma=gamma, return_vectors=False).float()
                # 2. Exact post-block token L2 norms (B, T)
                token_norms_all = z_out.float().norm(dim=-1)
                # 3. Exact Guide §4.3 Residual Ratio inputs: ||x_g^(l)||_2 (entering block l) & ||Delta_g^(l)||_2
                x_g_in_norm = z_in[:, cls_idx, :].float().norm(dim=-1)  # (B,)
                o = (attn_row.unsqueeze(2) @ v.float()).transpose(1, 2).reshape(B, 1, -1)
                o = a.proj(a.norm(o.to(v.dtype)))
                delta_g = blk.ls1(o)[:, 0].float()                      # (B, D) exact global_update
                delta_g_norm = delta_g.norm(dim=-1)                     # (B,)

                # 4. Exact A2/R1 [CLS] attention mass parked on OUT tokens (over full sequence T)
                p_norms_out = token_norms_all[:, patch_idx]
                med = p_norms_out.median(dim=1, keepdim=True).values
                mad = (p_norms_out - med).abs().median(dim=1, keepdim=True).values
                out_mask = torch.where(mad > 0.0, p_norms_out > (med + float(k_mad) * mad), torch.zeros_like(p_norms_out, dtype=torch.bool))
                attn_patch_raw = attn_row[:, :, patch_idx].mean(dim=1)  # (B, N)
                out_attn_mass = (attn_patch_raw * out_mask.float()).sum(dim=1)  # (B,)

                out[l] = {
                    "q_g": q[:, :, cls_idx, :].float().cpu(),
                    "k_patch": k[:, :, patch_idx, :].half().cpu(),
                    "q_patches": q[:, :, patch_idx, :].half().cpu(),
                    "cls_attn_patch": p_attn.float().cpu(),
                    "head_weights": w_h.float().cpu(),
                    "patch_norms": p_norms_out.float().cpu(),
                    "c_all": c_all.cpu(),
                    "token_norms_all": token_norms_all.cpu(),
                    "x_g_in_norm": x_g_in_norm.cpu(),
                    "delta_g_norm": delta_g_norm.cpu(),
                    "out_attn_mass": out_attn_mass.float().cpu(),
                    "scale": scale,
                    "grid": layout["grid"],
                    "layout": layout,
                }
            z = z_out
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
            z_out = blk(z_in) if (l < max_l or l in layer_set) else z_in
            if l in layer_set:
                a = blk.attn
                B, T, _ = z_in.shape
                H_n, d_h = a.num_heads, a.head_dim
                zn = blk.ln_1(z_in)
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

                c_all = routing.token_contributions(attn_row, v, W_O, gamma=gamma, return_vectors=False).float()
                token_norms_all = z_out.float().norm(dim=-1)
                x_g_in_norm = z_in[:, cls_idx, :].float().norm(dim=-1)
                o = (attn_row.unsqueeze(2) @ v.float()).transpose(1, 2).reshape(B, 1, -1)
                o = o.to(v.dtype) @ a.out_proj.weight.T + a.out_proj.bias
                delta_g = blk.ls_1(o)[:, 0].float()
                delta_g_norm = delta_g.norm(dim=-1)

                p_norms_out = token_norms_all[:, patch_idx]
                med = p_norms_out.median(dim=1, keepdim=True).values
                mad = (p_norms_out - med).abs().median(dim=1, keepdim=True).values
                out_mask = torch.where(mad > 0.0, p_norms_out > (med + float(k_mad) * mad), torch.zeros_like(p_norms_out, dtype=torch.bool))
                attn_patch_raw = attn_row[:, :, patch_idx].mean(dim=1)
                out_attn_mass = (attn_patch_raw * out_mask.float()).sum(dim=1)

                out[l] = {
                    "q_g": q[:, :, cls_idx, :].float().cpu(),
                    "k_patch": k[:, :, patch_idx, :].half().cpu(),
                    "q_patches": q[:, :, patch_idx, :].half().cpu(),
                    "cls_attn_patch": p_attn.float().cpu(),
                    "head_weights": w_h.float().cpu(),
                    "patch_norms": p_norms_out.float().cpu(),
                    "c_all": c_all.cpu(),
                    "token_norms_all": token_norms_all.cpu(),
                    "x_g_in_norm": x_g_in_norm.cpu(),
                    "delta_g_norm": delta_g_norm.cpu(),
                    "out_attn_mass": out_attn_mass.float().cpu(),
                    "scale": scale,
                    "grid": layout["grid"],
                    "layout": layout,
                }
            z = z_out
        return out

    if adapter.family == "map_head":
        layout = adapter.token_layout(model)
        patch_idx = layout["patch_idx"]
        ap = model.attn_pool
        n_blk = adapter.n_blocks(model)
        z = model.patch_embed(x)
        z = model._pos_embed(z)
        z = model.patch_drop(z)
        z = model.norm_pre(z)

        B = x.shape[0]
        q_lat = ap.q(ap.latent).reshape(1, ap.latent_len, ap.num_heads, ap.head_dim).transpose(1, 2)
        q_g_fixed = ap.q_norm(q_lat)[:, :, 0, :].expand(B, -1, -1)  # (B, H, d_h)
        W_O, _, gamma = get_output_proj_and_layerscale(adapter, model, n_blk - 1)
        scale = float(ap.scale)

        for l, blk in enumerate(model.blocks[: max_l + 1]):
            z_out = blk(z)
            if l in layer_set:
                # Probe the post-block stream (with final model.norm at the last block, matching forward_features)
                z_probe = model.norm(z_out) if l == n_blk - 1 else z_out
                T = z_probe.shape[1]
                kv = ap.kv(z_probe).reshape(B, T, 2, ap.num_heads, ap.head_dim).permute(2, 0, 3, 1, 4)
                k, v = kv.unbind(0)
                k = ap.k_norm(k)
                q_p_all = ap.q(z_probe).reshape(B, T, ap.num_heads, ap.head_dim).transpose(1, 2)
                q_p_all = ap.q_norm(q_p_all)

                attn_row = attn_probs(q_g_fixed.unsqueeze(2), k, scale).squeeze(2)  # (B, H, T)
                w_h = compute_head_weights(attn_row, v, W_O, gamma=gamma)
                p_attn = patch_attention(q_g_fixed, k[:, :, patch_idx, :], scale)

                c_all = routing.token_contributions(attn_row, v, W_O, gamma=gamma, return_vectors=False).float()
                token_norms_all = z_out.float().norm(dim=-1)
                x_g_in_norm = ap.latent.float().norm(dim=-1).squeeze(0).expand(B)
                o = (attn_row.unsqueeze(2) @ v.float()).transpose(1, 2).reshape(B, 1, -1)
                delta_g = ap.proj(o.to(v.dtype))[:, 0].float()
                delta_g_norm = delta_g.norm(dim=-1)

                p_norms_out = token_norms_all[:, patch_idx]
                med = p_norms_out.median(dim=1, keepdim=True).values
                mad = (p_norms_out - med).abs().median(dim=1, keepdim=True).values
                out_mask = torch.where(mad > 0.0, p_norms_out > (med + float(k_mad) * mad), torch.zeros_like(p_norms_out, dtype=torch.bool))
                attn_patch_raw = attn_row[:, :, patch_idx].mean(dim=1)
                out_attn_mass = (attn_patch_raw * out_mask.float()).sum(dim=1)

                out[l] = {
                    "q_g": q_g_fixed.float().cpu(),
                    "k_patch": k[:, :, patch_idx, :].half().cpu(),
                    "q_patches": q_p_all[:, :, patch_idx, :].half().cpu(),
                    "cls_attn_patch": p_attn.float().cpu(),
                    "head_weights": w_h.float().cpu(),
                    "patch_norms": p_norms_out.float().cpu(),
                    "c_all": c_all.cpu(),
                    "token_norms_all": token_norms_all.cpu(),
                    "x_g_in_norm": x_g_in_norm.cpu(),
                    "delta_g_norm": delta_g_norm.cpu(),
                    "out_attn_mass": out_attn_mass.float().cpu(),
                    "scale": scale,
                    "grid": layout["grid"],
                    "layout": layout,
                }
            z = z_out
        return out

    if adapter.family == "dinov3_hf":
        import transformers.models.dinov3_vit.modeling_dinov3_vit as _dinov3_mod

        layout = adapter.token_layout(model)
        cls_idx = layout["cls_idx"]
        patch_idx = layout["patch_idx"]
        B = x.shape[0]
        H_n = model.config.num_attention_heads

        # Capture post-RoPE (q, k) and v across ALL requested layers in ONE forward pass!
        orig_rope = _dinov3_mod.apply_rotary_pos_emb
        call_n = {"n": 0}
        qk_cap: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        v_cap: dict[int, torch.Tensor] = {}

        def _wrap_rope(q, k, cos, sin, **kwargs):
            q_o, k_o = orig_rope(q, k, cos, sin, **kwargs)
            idx = call_n["n"]
            if idx in layer_set:
                qk_cap[idx] = (q_o.detach(), k_o.detach())
            call_n["n"] += 1
            return q_o, k_o

        layers_mod = model.model.layer if hasattr(model, "model") and hasattr(model.model, "layer") else model.layer
        handles = []
        for l in layers:
            def _make_vhook(li: int):
                return lambda _m, _i, o: v_cap.setdefault(li, o.detach())
            handles.append(layers_mod[l].attention.v_proj.register_forward_hook(_make_vhook(l)))

        _dinov3_mod.apply_rotary_pos_emb = _wrap_rope
        try:
            hf_out = model(x, output_attentions=True, output_hidden_states=True)
        finally:
            _dinov3_mod.apply_rotary_pos_emb = orig_rope
            for h in handles:
                h.remove()

        for l in layers:
            layer_mod = layers_mod[l]
            q, k = qk_cap[l]
            v_raw = v_cap[l]
            T = v_raw.shape[1]
            v = v_raw.reshape(B, T, H_n, -1).transpose(1, 2)
            scale = float(layer_mod.attention.scaling)
            attn_row = attn_probs(q[:, :, cls_idx : cls_idx + 1], k, scale).squeeze(2)
            W_O, _, gamma = get_output_proj_and_layerscale(adapter, model, l)
            w_h = compute_head_weights(attn_row, v, W_O, gamma=gamma)
            p_attn = patch_attention(q[:, :, cls_idx, :], k[:, :, patch_idx, :], scale)

            c_all = routing.token_contributions(attn_row, v, W_O, gamma=gamma, return_vectors=False).float()
            z_in = hf_out.hidden_states[l]
            z_out = hf_out.hidden_states[l + 1]
            token_norms_all = z_out.float().norm(dim=-1)
            x_g_in_norm = z_in[:, cls_idx, :].float().norm(dim=-1)
            o = (attn_row.unsqueeze(2) @ v.float()).transpose(1, 2).reshape(B, 1, -1)
            o = layer_mod.attention.o_proj(o.to(v.dtype))
            delta_g = layer_mod.layer_scale1(o)[:, 0].float()
            delta_g_norm = delta_g.norm(dim=-1)

            p_norms_out = token_norms_all[:, patch_idx]
            med = p_norms_out.median(dim=1, keepdim=True).values
            mad = (p_norms_out - med).abs().median(dim=1, keepdim=True).values
            out_mask = torch.where(mad > 0.0, p_norms_out > (med + float(k_mad) * mad), torch.zeros_like(p_norms_out, dtype=torch.bool))
            attn_patch_raw = attn_row[:, :, patch_idx].mean(dim=1)
            out_attn_mass = (attn_patch_raw * out_mask.float()).sum(dim=1)

            out[l] = {
                "q_g": q[:, :, cls_idx, :].float().cpu(),
                "k_patch": k[:, :, patch_idx, :].half().cpu(),
                "q_patches": q[:, :, patch_idx, :].half().cpu(),
                "cls_attn_patch": p_attn.float().cpu(),
                "head_weights": w_h.float().cpu(),
                "patch_norms": p_norms_out.float().cpu(),
                "c_all": c_all.cpu(),
                "token_norms_all": token_norms_all.cpu(),
                "x_g_in_norm": x_g_in_norm.cpu(),
                "delta_g_norm": delta_g_norm.cpu(),
                "out_attn_mass": out_attn_mass.float().cpu(),
                "scale": scale,
                "grid": layout["grid"],
                "layout": layout,
            }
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
    seeds: tuple[int, ...] = qii.DEFAULT_SEEDS,
    seed: int = 0,
    smoke_random: bool = False,
) -> dict:
    t0 = time.perf_counter()
    adapter, model, mean, std, target_size = load_pilot_model(
        model_id, device, weights_cache_dir, smoke_random=smoke_random,
    )
    rm = reg_meta.get(model_id, {})

    # Guide §1.3 mandatory pre-run correctness gate (Tests 1-4)
    correctness = verify_checkpoint_correctness(
        adapter,
        model,
        target_size,
        device,
        expected_registers=int(rm.get("registers", 0)),
        enforce_register_norm=(not smoke_random),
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

    layer_summaries: dict[int, dict] = {}
    layer_stats_for_cal: dict[int, dict] = {}
    cached_for_ralr: dict[int, dict] = {}
    fg_patch_cache: dict[tuple[int, int], np.ndarray] = {}

    extract_sec_total = 0.0
    for c_start in range(0, len(layers), layer_chunk):
        sub_layers = layers[c_start : c_start + layer_chunk]
        buf = {
            l: {
                k: []
                for k in (
                    "q_g", "k_patch", "q_patches", "cls_attn_patch", "head_weights",
                    "patch_norms", "c_all", "token_norms_all", "x_g_in_norm", "delta_g_norm",
                    "out_attn_mass",
                )
            }
            for l in sub_layers
        }
        scales, grids, layouts = {}, {}, {}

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
                layouts[l] = ex[l]["layout"]
        extract_sec_total += time.perf_counter() - t_ext

        for l in sub_layers:
            qg_t = torch.cat(buf[l].pop("q_g"), 0).float()
            kp_t = torch.cat(buf[l].pop("k_patch"), 0)        # fp16 on CPU
            qp_t = torch.cat(buf[l].pop("q_patches"), 0)      # fp16 on CPU
            ca_t = torch.cat(buf[l].pop("cls_attn_patch"), 0).float()
            wh_t = torch.cat(buf[l].pop("head_weights"), 0).float()
            pn_t = torch.cat(buf[l].pop("patch_norms"), 0).float()
            c_all_t = torch.cat(buf[l].pop("c_all"), 0)
            tn_all_t = torch.cat(buf[l].pop("token_norms_all"), 0)
            xg_n_t = torch.cat(buf[l].pop("x_g_in_norm"), 0)
            dg_n_t = torch.cat(buf[l].pop("delta_g_norm"), 0)
            om_np = torch.cat(buf[l].pop("out_attn_mass"), 0).numpy()

            qg_np = qg_t.numpy()
            kp_np = kp_t.float().numpy()
            qp_np = qp_t.float().numpy()
            wh_np = wh_t.numpy()

            # Guide §2 (5 surrogate seeds by default) & §3 (|Q|=64 omega^2_key)
            pca = qii.fit_query_pca(qg_np, k=min(qii.DEFAULT_PCA_K, qg_np.shape[-1], max(1, n_img - 1)))
            sc = score_layer_gpu(
                qg_np, kp_np, qp_np, wh_np, gt_masks_u8, scales[l], grids[l], pca,
                device=device, seeds=seeds,
            )

            # Guide §4 exact M3 routing decomposition via measures/routing.py
            grid_l = grids[l]
            if grid_l not in fg_patch_cache:
                fg_patch_cache[grid_l] = np.stack([patch_fg_mask(gt_masks_u8[i], grid_l) for i in range(n_img)], axis=0)
            m3 = routing.routing_decomposition_batch(
                c_all_t, tn_all_t, layouts[l], fg_patch_cache[grid_l], xg_n_t, dg_n_t,
            )

            I_n, H_n, N_p, _ = kp_t.shape
            betas_l = torch.from_numpy(sc["keymaps_fp16"].astype(np.float32)).reshape(I_n, H_n, N_p)

            qii_s4_m, qii_s4_lo, qii_s4_hi = bootstrap_ci(sc["qii_weighted_by_s"]["S4"], seed=seed)
            ent_m, ent_lo, ent_hi = bootstrap_ci(sc["ent_weighted"], seed=seed)
            auc_m, auc_lo, auc_hi = bootstrap_ci(sc["auc_attn_weighted"], seed=seed)
            kd_m, kd_lo, kd_hi = bootstrap_ci(sc["omega2_weighted"], seed=seed)
            kauc_m, kauc_lo, kauc_hi = bootstrap_ci(sc["auc_km_weighted"], seed=seed)
            om_m, om_lo, om_hi = bootstrap_ci(om_np, seed=seed)
            bss_m, bss_lo, bss_hi = bootstrap_ci(m3["bss_norm"], seed=seed)
            rr_m, rr_lo, rr_hi = bootstrap_ci(m3["residual_ratio"], seed=seed)
            sout_m, sout_lo, sout_hi = bootstrap_ci(m3["share_out"], seed=seed)

            status_s4 = "degenerate_invariance" if ent_m > R.ENTROPY_CEILING else "eligible"
            layer_summaries[l] = {
                "layer": int(l),
                "layer_frac": round((l + 1) / float(n_blocks), 4),
                "n_surrogate_seeds": len(seeds),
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
                "bss_raw": round(float(np.nanmean(m3["bss_raw"])), 4),
                "bss_norm": round(bss_m, 4),
                "bss_norm_ci95": [round(bss_lo, 4), round(bss_hi, 4)],
                "bss_norm_alt": round(float(np.nanmean(m3["bss_norm_alt"])), 4),
                "share_fg": round(float(np.nanmean(m3["share_fg"])), 4),
                "share_bg": round(float(np.nanmean(m3["share_bg"])), 4),
                "share_out": round(sout_m, 4),
                "share_out_ci95": [round(sout_lo, 4), round(sout_hi, 4)],
                "share_reg": round(float(np.nanmean(m3["share_reg"])), 4),
                "share_self": round(float(np.nanmean(m3["share_self"])), 4),
                "residual_ratio": round(rr_m, 4),
                "residual_ratio_ci95": [round(rr_lo, 4), round(rr_hi, 4)],
                "out_token_count_mean": round(float(np.nanmean(m3["n_out_tokens"])), 4),
                "out_attn_mass_mean": round(om_m, 4),
                "out_attn_mass_ci95": [round(om_lo, 4), round(om_hi, 4)],
            }
            # For MAP-head fixed probes, S2/S4 cross-image query swaps are structurally N/A (fixed probe => 1.0 across images)
            qii_s4_cal = 1.0 if (adapter.family == "map_head" and not np.isfinite(qii_s4_m)) else qii_s4_m
            keep_low_cache = not (np.isfinite(qii_s4_cal) and qii_s4_cal >= R.FROZEN_TAU_Q)
            layer_stats_for_cal[l] = {
                "kd": kd_m,
                "qii_s4": qii_s4_cal,
                "entropy": ent_m,
            }
            cached_for_ralr[l] = {
                "cls_attn_patch": ca_t,
                "head_weights": wh_t,
                "patch_norms": pn_t,
                "betas": betas_l,
                "k_patch": kp_t if keep_low_cache else None,
                "c_patch": c_all_t[:, layouts[l]["patch_idx"]] if keep_low_cache else None,
                "grid": grids[l],
            }
            del kp_t, qp_t, kp_np, qp_np, qg_t, qg_np, c_all_t, tn_all_t
            gc.collect()
        del buf
        gc.collect()

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Unlabelled RALR selection & evaluation (Guide §7)
    cal_sel = R.select_layer_and_branch(layer_stats_for_cal, tau_q=R.FROZEN_TAU_Q)
    l_star = int(cal_sel["l_star"])
    branch = str(cal_sel["branch"])
    gh, gw = cached_for_ralr[l_star]["grid"]

    ca_last = cached_for_ralr[last_l]["cls_attn_patch"]
    ca_ls = cached_for_ralr[l_star]["cls_attn_patch"]
    wh_ls = cached_for_ralr[l_star]["head_weights"]
    pn_ls = cached_for_ralr[l_star]["patch_norms"]
    betas_ls = cached_for_ralr[l_star]["betas"]
    kp_ls_low = cached_for_ralr[l_star]["k_patch"]
    cp_ls_low = cached_for_ralr[l_star]["c_patch"]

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
        out_b = torch.where(mad > 0.0, pn_b > (med + 5.0 * mad), torch.zeros_like(pn_b, dtype=torch.bool)).to(device)
        m_noout = m_ls.masked_fill(out_b, 0.0)
        if branch == "HIGH":
            m_ralr = (betas_ls[st:en].to(device) * wh_ls[st:en].to(device).unsqueeze(-1)).sum(dim=1)
        else:
            m_ralr = R.compute_ralr_low_batch(
                ca_ls[st:en],
                wh_ls[st:en],
                pn_ls[st:en],
                kp_ls_low[st:en],
                patch_contrib_lstar=cp_ls_low[st:en] if cp_ls_low is not None else None,
                seed=seed,
            ).to(device)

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

    max_clean_auc = max(v["box_auc_attn"] for v in layer_summaries.values())
    max_out_attn = max(v["out_attn_mass_mean"] for v in layer_summaries.values())
    max_share_out = max(v["share_out"] for v in layer_summaries.values())

    res = {
        "model_id": model_id,
        "dataset": dataset_name,
        "set": str(rm.get("set", "unknown")),
        "objective": rm.get("objective", "unknown"),
        "objective_group": _objective_group(rm.get("objective", "unknown")),
        "arch": rm.get("arch", "unknown"),
        "params_m": rm.get("params_m"),
        "depth": int(n_blocks),
        "registers": int(rm.get("registers", 0)),
        "resolution": int(target_size),
        "n_images": int(n_img),
        "n_surrogate_seeds": len(seeds),
        "correctness_tests": correctness,
        "layers": {str(k): v for k, v in layer_summaries.items()},
        "calibration": cal_sel,
        "ralr_methods": methods_out,
        "ralr_paired_diffs": paired_diffs,
        "model_summary": {
            "l_star": l_star,
            "qii_s4_at_l_star": layer_summaries[l_star]["qii_s4"],
            "omega2_key_at_l_star": layer_summaries[l_star]["omega2_key"],
            "bss_norm_at_l_star": layer_summaries[l_star]["bss_norm"],
            "residual_ratio_at_l_star": layer_summaries[l_star]["residual_ratio"],
            "clean_box_auc_at_l_star": methods_out["cls_l_star"]["box_auc"]["mean"],
            "clean_box_auc_max_last_third": round(max_clean_auc, 4),
            "ralr_box_auc": methods_out["ralr_adaptive"]["box_auc"]["mean"],
            "delta_box_auc_ralr": round(methods_out["ralr_adaptive"]["box_auc"]["mean"] - methods_out["cls_l_star"]["box_auc"]["mean"], 4),
            "cls_otsu_corloc": methods_out["cls_l_star"]["corloc_otsu"]["mean"],
            "ralr_otsu_corloc": methods_out["ralr_adaptive"]["corloc_otsu"]["mean"],
            "out_attn_mass_at_l_star": layer_summaries[l_star]["out_attn_mass_mean"],
            "out_attn_mass_max_last_third": round(max_out_attn, 4),
            "share_out_max_last_third": round(max_share_out, 4),
            "out_token_count_last": layer_summaries[last_l]["out_token_count_mean"],
        },
        "extract_sec": round(extract_sec_total, 2),
        "total_sec": round(time.perf_counter() - t0, 2),
    }
    print(
        f"[{model_id} | Set {res['set']}] DONE in {res['total_sec']:.1f}s | "
        f"§1.3 OK (attn={correctness['attn_recon_max_err']:.1e}, upd={correctness['branch_recon_max_err']:.1e}) | "
        f"l*={l_star} | QII_S4={res['model_summary']['qii_s4_at_l_star']:.3f} | "
        f"OUT_mass={100*res['model_summary']['out_attn_mass_at_l_star']:.1f}% | "
        f"RR={res['model_summary']['residual_ratio_at_l_star']:.2f} | "
        f"BSS_norm={res['model_summary']['bss_norm_at_l_star']:.2f} | "
        f"AUC: {res['model_summary']['clean_box_auc_at_l_star']:.4f}->{res['model_summary']['ralr_box_auc']:.4f} | "
        f"Otsu: {100*res['model_summary']['cls_otsu_corloc']:.1f}%->{100*res['model_summary']['ralr_otsu_corloc']:.1f}%",
        flush=True,
    )
    return res


def _h1_block(subset: list[dict]) -> dict | None:
    ssl = [r for r in subset if r["objective_group"] == "SSL"]
    sup = [r for r in subset if r["objective_group"] == "Label/Text"]
    if not ssl or not sup:
        return None
    ssl_qii = [r["model_summary"]["qii_s4_at_l_star"] for r in ssl]
    sup_qii = [r["model_summary"]["qii_s4_at_l_star"] for r in sup]
    u_qii = mannwhitneyu(ssl_qii, sup_qii, alternative="two-sided")

    ssl_auc = [r["model_summary"]["clean_box_auc_at_l_star"] for r in ssl]
    sup_auc = [r["model_summary"]["clean_box_auc_at_l_star"] for r in sup]
    u_auc = mannwhitneyu(ssl_auc, sup_auc, alternative="two-sided")

    ssl_out = [r["model_summary"]["out_attn_mass_max_last_third"] for r in ssl]
    sup_out = [r["model_summary"]["out_attn_mass_max_last_third"] for r in sup]
    u_out = mannwhitneyu(sup_out, ssl_out, alternative="two-sided")
    return {
        "n_ssl": len(ssl),
        "n_label_text": len(sup),
        "ssl_mean_qii_s4": round(float(np.mean(ssl_qii)), 4),
        "label_text_mean_qii_s4": round(float(np.mean(sup_qii)), 4),
        "qii_s4_mann_whitney_u": float(u_qii.statistic),
        "qii_s4_p_two_sided": float(u_qii.pvalue),
        "ssl_mean_auc": round(float(np.mean(ssl_auc)), 4),
        "ssl_min_auc": round(float(np.min(ssl_auc)), 4),
        "label_text_mean_auc": round(float(np.mean(sup_auc)), 4),
        "label_text_max_auc": round(float(np.max(sup_auc)), 4),
        "zero_overlap": bool(np.min(ssl_auc) > np.max(sup_auc)),
        "mann_whitney_u": float(u_auc.statistic),
        "u_max": int(len(ssl) * len(sup)),
        "p_two_sided": float(u_auc.pvalue),
        "ssl_mean_out_mass": round(float(np.mean(ssl_out)), 4),
        "label_text_mean_out_mass": round(float(np.mean(sup_out)), 4),
        "out_mass_u": float(u_out.statistic),
        "out_mass_p_two_sided": float(u_out.pvalue),
    }


def _compute_cross_model_stats(results: dict[str, dict]) -> dict:
    non_mae = [r for m, r in results.items() if m != "mae_vitb16"]
    sets_ac = [r for r in non_mae if r.get("set") in ("A", "B", "C")]

    stats: dict = {
        "n_models_total": len(results),
        "n_non_mae": len(non_mae),
        "n_sets_ac_non_mae": len(sets_ac),
    }
    h1_all = _h1_block(non_mae)
    if h1_all is not None:
        stats["h1_all_sets_non_mae"] = h1_all
    h1_ac = _h1_block(sets_ac)
    if h1_ac is not None:
        stats["h1_sets_abc_only_excl_set_e_f"] = h1_ac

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
        "model_id", "set", "objective", "objective_group", "params_m", "depth", "registers",
        "layer", "layer_frac", "resolution", "n_images", "n_surrogate_seeds",
        "qii_s1", "qii_s2", "qii_s3", "qii_s4", "entropy_norm", "status_s4",
        "omega2_key", "box_auc_attn", "box_auc_keymap",
        "bss_raw", "bss_norm", "bss_norm_alt", "share_fg", "share_bg", "share_out",
        "share_reg", "share_self", "residual_ratio", "out_token_count_mean", "out_attn_mass_mean",
    ]
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for mid, r in results.items():
            for _, lv in sorted(r["layers"].items(), key=lambda kv: int(kv[0])):
                row = {
                    "model_id": mid,
                    "set": r["set"],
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
    print("\n" + "=" * 134)
    print(f"{'Model':<32} | {'Set':>3} | {'Group':<10} | {'l*':>2} | {'QII_S4':>6} | {'OUT%':>6} | {'BSS_n':>5} | {'RR':>5} | {'CLS AUC':>7} | {'RALR AUC':>8} | {'Otsu C->R':>13}")
    print("-" * 134)
    for mid, r in results.items():
        ms = r["model_summary"]
        otsu_s = f"{100*ms['cls_otsu_corloc']:4.1f}->{100*ms['ralr_otsu_corloc']:4.1f}%"
        print(
            f"{mid:<32} | {r['set']:>3} | {r['objective_group']:<10} | {ms['l_star']:>2} | {ms['qii_s4_at_l_star']:6.3f} | "
            f"{100*ms['out_attn_mass_max_last_third']:5.1f}% | {ms['bss_norm_at_l_star']:5.2f} | {ms['residual_ratio_at_l_star']:5.2f} | "
            f"{ms['clean_box_auc_at_l_star']:7.4f} | {ms['ralr_box_auc']:8.4f} | {otsu_s:>13}"
        )
    print("=" * 134)
    for label, key in [("All non-MAE sets", "h1_all_sets_non_mae"), ("Sets A-C only (excl. Set E/F)", "h1_sets_abc_only_excl_set_e_f")]:
        if key in stats:
            h1 = stats[key]
            print(
                f"H1 [{label}] ({h1['n_ssl']} SSL vs {h1['n_label_text']} Label/Text): "
                f"U = {h1['mann_whitney_u']:.0f}/{h1['u_max']}, p = {h1['p_two_sided']:.6g}, "
                f"zero_overlap={h1['zero_overlap']} (SSL min={h1['ssl_min_auc']:.4f} vs Label/Text max={h1['label_text_max_auc']:.4f})"
            )
    if "floor_raiser_regression" in stats:
        fr = stats["floor_raiser_regression"]
        print(f"Floor-Raiser: slope={fr['slope']:.3f}, R²={fr['r2']:.3f}, p={fr['p_value']:.5g}")
    if "r1_out_mass_regression" in stats:
        r1 = stats["r1_out_mass_regression"]
        print(f"R1 OUT mass -> ΔAUC: slope={r1['slope']:.3f}, R²={r1['r2']:.3f}, p={r1['p_value']:.5g}")
    print("", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Post-Thesis Upgrade #2: Unified Zoo-24 Core Suite Runner (Guide-compliant).")
    ap.add_argument("--dataset", choices=("cub", "imagenet"), required=True)
    ap.add_argument("--cub_dir", default=None)
    ap.add_argument("--images_dir", default=None)
    ap.add_argument("--imagenet_xml_dir", default=None)
    ap.add_argument("--split_file", default=str(REPO_ROOT / "configs" / "splits" / "cub_pilot_500_seed0.txt"))
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--models", default="augreg_vits16_in21k", help="'expansion12', 'zoo24', 'zoo12', or comma list")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--layer_chunk", type=int, default=4, help="Max layers buffered per pass (keeps ViT-L RAM < 3GB)")
    ap.add_argument("--n_seeds", type=int, default=5, help="Number of QII surrogate seeds (Guide §2.2 default = 5: seeds 0..4)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weights_cache_dir", default=str(Path.home() / ".cache/queryblind_weights"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke_random", action="store_true")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = tuple(range(int(args.n_seeds)))

    items = load_dataset_samples(args)
    model_ids = resolve_model_ids(args.models)
    reg_meta = _load_registry_meta()
    print(f"Zoo-24 Core Suite ({args.dataset}): {len(items)} images, {len(model_ids)} models, {len(seeds)} QII seeds on {device}", flush=True)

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
            seeds=seeds, seed=args.seed, smoke_random=args.smoke_random,
        )
        _atomic_write_json(done_path, res)
        results[mid] = res

    stats = _compute_cross_model_stats(results)
    payload = {
        "git_sha": _git_sha(),
        "dataset": args.dataset,
        "n_images": len(items),
        "n_surrogate_seeds": len(seeds),
        "models": results,
        "cross_model_stats": stats,
    }
    _atomic_write_json(out_dir / "zoo24_core_report.json", payload)
    _write_layer_csv(out_dir / "summary_by_model_layer.csv", results)
    _print_table(results, stats)
    return payload


if __name__ == "__main__":
    main()
