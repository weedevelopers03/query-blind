"""Intervention I3 — Test-Time Registers & M4 Condition C2 (Methodology Guide §5.3 & §6, Jiang et al. NeurIPS 2025).

Exact Guide §6 procedure:
  1. On a held-out calibration split (e.g., 500 unlabelled images; NEVER the test set),
     identify sparse MLP neurons whose post-activation firing correlates positively with
     a patch token's L2 norm exceeding the MAD outlier threshold (median + 5 * MAD).
  2. Sweep n in {1, 2, 4, 8, 16, 32} on the held-out calibration split, redirecting the
     top-n outlier-inducing neurons from patch tokens into appended untrained register
     token(s), and select n* by "fraction of outlier tokens removed" (never on test).
  3. Mandatory verification gate BEFORE interpreting any downstream read-out:
       - OUT token count in the last third falls by >= 50% (out_reduction_frac >= 0.50)
       - Global-task performance (k-NN@20 or Top-1) does NOT drop by > 1.0 pt (<= 0.01)
     If either check fails, mark i3_verified=False, record in the exclusion table, and
     fall back to C1 (high-norm masking) for H3 per Guide §6.

Zero-edit invariant:
  With selected_neurons=[] and n_registers=0, forward_with_test_time_registers reproduces
  native forward_features / encode_image to <1e-5 for both timm_vit and open_clip_vit.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from adapters.base import attn_probs
from interventions.forward_ops import read_global_embedding_and_logits, read_patch_mean_embedding
from measures._common import compute_head_weights, get_output_proj_and_layerscale
from measures.routing import detect_outlier_tokens

DEFAULT_I3_N_SWEEP: tuple[int, ...] = (1, 2, 4, 8, 16, 32)


# --------------------------------------------------------------------------- Streaming fp64 Pearson correlation
class OutlierNeuronTracker:
    """Memory-safe fp64 streaming Pearson correlation between MLP hidden neurons and binary OUT indicator."""

    def __init__(self, layers: Sequence[int], mlp_dims: Mapping[int, int]):
        self.layers = [int(l) for l in layers]
        self.count: dict[int, int] = {l: 0 for l in self.layers}
        self.sum_y: dict[int, float] = {l: 0.0 for l in self.layers}
        self.sum_x: dict[int, np.ndarray] = {l: np.zeros(int(mlp_dims[l]), dtype=np.float64) for l in self.layers}
        self.sum_x2: dict[int, np.ndarray] = {l: np.zeros(int(mlp_dims[l]), dtype=np.float64) for l in self.layers}
        self.sum_xy: dict[int, np.ndarray] = {l: np.zeros(int(mlp_dims[l]), dtype=np.float64) for l in self.layers}

    def update(self, layer: int, h_patch: torch.Tensor, is_out_patch: np.ndarray) -> None:
        """Update running sums for one batch.

        Args:
            layer:        block index
            h_patch:      (B, N, D_mlp) MLP hidden activations on patch tokens
            is_out_patch: (B, N) bool array marking outlier patch tokens
        """
        l = int(layer)
        x = h_patch.detach().to(torch.float64).cpu().reshape(-1, h_patch.shape[-1]).numpy()  # (M, D_mlp)
        y = np.asarray(is_out_patch, dtype=np.float64).reshape(-1)  # (M,)
        if x.shape[0] != y.shape[0]:
            raise ValueError(f"Mismatched patch count: h={x.shape[0]} vs out={y.shape[0]}")
        self.count[l] += int(y.shape[0])
        self.sum_y[l] += float(y.sum())
        self.sum_x[l] += x.sum(axis=0)
        self.sum_x2[l] += np.einsum("ij,ij->j", x, x)
        self.sum_xy[l] += y @ x

    def rank_neurons(self, top_k: int = 64) -> list[dict[str, Any]]:
        """Return top-k (layer, neuron_idx, pearson_r) sorted descending by positive correlation."""
        ranked: list[tuple[float, int, int]] = []
        for l in self.layers:
            n = float(self.count[l])
            if n <= 1.0:
                continue
            sy = self.sum_y[l]
            var_y = sy - (sy * sy) / n  # y in {0, 1} => sum(y^2) == sum(y)
            if var_y <= 1e-12:
                continue
            sx = self.sum_x[l]
            var_x = self.sum_x2[l] - (sx * sx) / n
            cov_xy = self.sum_xy[l] - (sx * sy) / n
            denom = np.sqrt(np.maximum(var_x, 0.0) * var_y)
            r = np.where(denom > 1e-12, cov_xy / np.where(denom > 1e-12, denom, 1.0), 0.0)
            # Keep top candidates per layer to avoid sorting millions of zeros
            k_layer = min(int(top_k), r.size)
            top_idx = np.argpartition(-r, k_layer - 1)[:k_layer]
            for j in top_idx:
                val = float(r[j])
                if np.isfinite(val) and val > 0.0:
                    ranked.append((val, l, int(j)))
        ranked.sort(key=lambda t: (-t[0], t[1], t[2]))
        return [
            {"layer": l, "neuron": j, "corr": float(val)}
            for (val, l, j) in ranked[: int(top_k)]
        ]


# --------------------------------------------------------------------------- Stem & MLP helpers
def _run_stem(adapter, model, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Run patch embedding + positional embedding + pre-norm (returns z0, layout)."""
    if adapter.family == "timm_vit":
        layout = adapter.token_layout(model, x)
        z = model.patch_embed(x)
        z = model._pos_embed(z)
        z = model.patch_drop(z)
        z = model.norm_pre(z)
        return z, layout
    if adapter.family == "open_clip_vit":
        vt = adapter._visual(model)
        layout = adapter.token_layout(model)
        z = vt.conv1(x).reshape(x.shape[0], vt.conv1.out_channels, -1).permute(0, 2, 1)
        cls = vt.class_embedding.to(z.dtype).expand(z.shape[0], 1, -1)
        z = torch.cat([cls, z], dim=1) + vt.positional_embedding.to(z.dtype)
        z = vt.patch_dropout(z)
        z = vt.ln_pre(z)
        return z, layout
    raise NotImplementedError(f"I3 stem not implemented for family={adapter.family!r}")


def _mlp_hidden_and_out(
    adapter,
    blk,
    z_norm2: torch.Tensor,
    *,
    patch_idx: list[int],
    new_reg_idx: list[int],
    neurons_to_redirect: Sequence[int] = (),
    redirect_mode: str = "zero",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run MLP with optional I3 neuron redirection; returns (mlp_out, h_hidden_pre_edit)."""
    if adapter.family == "timm_vit":
        mlp = blk.mlp
        h = mlp.act(mlp.fc1(z_norm2))
        h_raw = h
        if neurons_to_redirect:
            h = _redirect_neurons(h, patch_idx, new_reg_idx, neurons_to_redirect, redirect_mode)
        h = mlp.drop1(h)
        norm = getattr(mlp, "norm", None)
        if norm is not None:
            h = norm(h)
        out = mlp.drop2(mlp.fc2(h))
        return out, h_raw

    if adapter.family == "open_clip_vit":
        mlp = blk.mlp
        h = mlp.gelu(mlp.c_fc(z_norm2))
        h_raw = h
        if neurons_to_redirect:
            h = _redirect_neurons(h, patch_idx, new_reg_idx, neurons_to_redirect, redirect_mode)
        out = mlp.c_proj(h)
        return out, h_raw

    raise NotImplementedError(f"I3 MLP not implemented for family={adapter.family!r}")


def _redirect_neurons(
    h: torch.Tensor,
    patch_idx: list[int],
    new_reg_idx: list[int],
    neurons: Sequence[int],
    redirect_mode: str = "zero",
) -> torch.Tensor:
    """Redirect selected outlier-inducing MLP neurons from patch tokens into appended register token(s)."""
    h_mod = h.clone()
    idx_n = torch.tensor(list(neurons), dtype=torch.long, device=h.device)
    p_idx = torch.tensor(patch_idx, dtype=torch.long, device=h.device)

    # Extract max patch activation per image for each selected neuron and deposit onto appended register(s)
    h_patch_sel = h_mod.index_select(1, p_idx).index_select(2, idx_n)  # (B, N, K)
    if new_reg_idx:
        peak_act = h_patch_sel.max(dim=1).values  # (B, K)
        for r_i in new_reg_idx:
            h_mod[:, r_i, idx_n] = peak_act

    # Suppress selected neurons on patch tokens
    if redirect_mode == "zero":
        replacement = torch.zeros_like(h_patch_sel)
    elif redirect_mode == "median":
        med = h_patch_sel.median(dim=1, keepdim=True).values
        replacement = med.expand_as(h_patch_sel)
    else:
        raise ValueError(f"Unknown redirect_mode={redirect_mode!r}; expected 'zero' or 'median'")

    # Scatter suppression back into patch positions
    # h_mod[:, p_idx, :][:, :, idx_n] does not write in-place, so index with 2D mesh
    h_mod[:, p_idx[:, None], idx_n[None, :]] = replacement
    return h_mod


def _mlp_hidden_dim(adapter, model, layer: int) -> int:
    if adapter.family == "timm_vit":
        return int(model.blocks[layer].mlp.fc1.out_features)
    if adapter.family == "open_clip_vit":
        vt = adapter._visual(model)
        return int(vt.transformer.resblocks[layer].mlp.c_fc.out_features)
    raise NotImplementedError(f"Unknown adapter family {adapter.family!r}")


# --------------------------------------------------------------------------- Step 1: Identify outlier neurons
@torch.no_grad()
def identify_outlier_neurons(
    adapter,
    model,
    images_iter,
    *,
    device: torch.device | str = "cpu",
    candidate_layers: Sequence[int] | None = None,
    reference_layer: int | None = None,
    k_mad: float = 5.0,
    top_k: int = 64,
) -> dict[str, Any]:
    """Identify MLP neurons most correlated with high-norm OUT patch tokens on a held-out calibration split.

    Args:
        adapter, model:   frozen ViT adapter & model
        images_iter:      iterable yielding image tensors (B, 3, H, W) on CPU/GPU (or (x, ...) tuples)
        candidate_layers: layers whose MLP neurons are scored (default: all blocks 0..L-1)
        reference_layer:  if set, correlate every candidate layer's neurons against OUT tokens at
                          `reference_layer` (captures early outlier-trigger neurons, Jiang et al. 2025);
                          if None, correlate each block l's neurons against block l's own OUT tokens
                          AND final-block OUT tokens (default: last-block reference = L - 1).
        k_mad:            MAD multiplier for Guide §4.2 outlier definition (default 5.0).
        top_k:            number of top neurons to return.
    """
    n_blocks = adapter.n_blocks(model)
    cand = list(range(n_blocks)) if candidate_layers is None else [int(l) for l in candidate_layers]
    ref_l = (n_blocks - 1) if reference_layer is None else int(reference_layer)
    mlp_dims = {l: _mlp_hidden_dim(adapter, model, l) for l in cand}
    tracker = OutlierNeuronTracker(cand, mlp_dims)

    n_images = 0
    total_out_ref = 0

    for item in images_iter:
        x = item[0] if isinstance(item, (tuple, list)) else item
        x = x.to(device)
        z, layout = _run_stem(adapter, model, x)
        patch_idx = layout["patch_idx"]
        n_images += int(x.shape[0])

        h_cache: dict[int, torch.Tensor] = {}
        ref_out_mask: np.ndarray | None = None

        if adapter.family == "timm_vit":
            for l, blk in enumerate(model.blocks):
                z = z + blk.drop_path1(blk.ls1(blk.attn(blk.norm1(z))))
                zn2 = blk.norm2(z)
                mlp_out, h_raw = _mlp_hidden_and_out(adapter, blk, zn2, patch_idx=patch_idx, new_reg_idx=[])
                z = z + blk.drop_path2(blk.ls2(mlp_out))
                if l in mlp_dims:
                    h_cache[l] = h_raw[:, patch_idx, :].detach().cpu()
                if l == ref_l:
                    norms = z.float().norm(dim=-1)
                    ref_out_mask, n_out = detect_outlier_tokens(norms, patch_idx, k_mad=k_mad)
                    total_out_ref += int(n_out.sum())
        elif adapter.family == "open_clip_vit":
            vt = adapter._visual(model)
            B_cur, T_cur, _ = z.shape
            for l, blk in enumerate(vt.transformer.resblocks):
                a = blk.attn
                H, d = a.num_heads, a.head_dim
                zn = blk.ln_1(z)
                Wq, Wk, Wv = a.in_proj_weight.chunk(3, dim=0)
                bq, bk, bv = a.in_proj_bias.chunk(3, dim=0)
                q = (zn @ Wq.T + bq).reshape(B_cur, T_cur, H, d).transpose(1, 2)
                k = (zn @ Wk.T + bk).reshape(B_cur, T_cur, H, d).transpose(1, 2)
                v = (zn @ Wv.T + bv).reshape(B_cur, T_cur, H, d).transpose(1, 2)
                attn = attn_probs(q, k, float(d ** -0.5))
                out_all = torch.matmul(attn, v.float()).to(v.dtype)
                attn_out = a.out_proj(out_all.transpose(1, 2).reshape(B_cur, T_cur, H * d))
                ls_1 = getattr(blk, "ls_1", None)
                if ls_1 is not None:
                    attn_out = ls_1(attn_out)
                z = z + attn_out
                zn2 = blk.ln_2(z)
                mlp_out, h_raw = _mlp_hidden_and_out(adapter, blk, zn2, patch_idx=patch_idx, new_reg_idx=[])
                ls_2 = getattr(blk, "ls_2", None)
                if ls_2 is not None:
                    mlp_out = ls_2(mlp_out)
                z = z + mlp_out
                if l in mlp_dims:
                    h_cache[l] = h_raw[:, patch_idx, :].detach().cpu()
                if l == ref_l:
                    norms = z.float().norm(dim=-1)
                    ref_out_mask, n_out = detect_outlier_tokens(norms, patch_idx, k_mad=k_mad)
                    total_out_ref += int(n_out.sum())
        else:
            raise NotImplementedError(f"Unsupported family={adapter.family!r}")

        assert ref_out_mask is not None
        for l, h_p in h_cache.items():
            tracker.update(l, h_p, ref_out_mask)

    ranked = tracker.rank_neurons(top_k=top_k)
    return {
        "n_calibration_images": int(n_images),
        "reference_layer": int(ref_l),
        "mean_ref_out_per_image": float(total_out_ref / max(n_images, 1)),
        "ranked_neurons": ranked,
    }


# --------------------------------------------------------------------------- Step 2: Intervened forward pass (I3)
@torch.no_grad()
def forward_with_test_time_registers(
    adapter,
    model,
    x: torch.Tensor,
    selected_neurons: Sequence[Mapping[str, Any] | tuple[int, int]] = (),
    *,
    n_registers: int = 1,
    redirect_mode: str = "zero",
    capture_layers: Sequence[int] | None = None,
    k_mad: float = 5.0,
) -> dict[str, Any]:
    """Run frozen ViT forward pass with appended test-time register token(s) & neuron redirection.

    Appending new register tokens at the END of the sequence preserves cls_idx and patch_idx
    exactly across all blocks. With selected_neurons=() and n_registers=0, matches native
    forward pass to <1e-5.
    """
    z, layout = _run_stem(adapter, model, x)
    B, T_orig, D = z.shape
    cls_idx = layout["cls_idx"]
    patch_idx = layout["patch_idx"]
    n_blocks = adapter.n_blocks(model)

    new_reg_idx: list[int] = []
    if n_registers > 0:
        reg_tokens = torch.zeros((B, int(n_registers), D), device=z.device, dtype=z.dtype)
        z = torch.cat([z, reg_tokens], dim=1)
        new_reg_idx = list(range(T_orig, T_orig + int(n_registers)))

    # Group selected neurons by layer
    neurons_by_layer: dict[int, list[int]] = defaultdict(list)
    for item in selected_neurons:
        if isinstance(item, Mapping):
            neurons_by_layer[int(item["layer"])].append(int(item["neuron"]))
        else:
            l_i, j_i = item
            neurons_by_layer[int(l_i)].append(int(j_i))

    last_third = list(range(n_blocks - max(1, n_blocks // 3), n_blocks))
    cap_set = set(last_third if capture_layers is None else [int(l) for l in capture_layers])

    z_by_layer: dict[int, torch.Tensor] = {}
    patch_norms_by_l: dict[int, torch.Tensor] = {}
    out_counts_by_l: dict[int, np.ndarray] = {}
    q_cls_by_l: dict[int, torch.Tensor] = {}
    k_patch_by_l: dict[int, torch.Tensor] = {}
    last_attn_patch = None
    last_head_weights = None
    last_weighted_map = None

    if adapter.family == "timm_vit":
        for l, blk in enumerate(model.blocks):
            a = blk.attn
            T_cur = z.shape[1]
            zn = blk.norm1(z)
            qkv = a.qkv(zn).reshape(B, T_cur, 3, a.num_heads, a.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            q, k = a.q_norm(q), a.k_norm(k)
            scale = float(a.scale)

            attn = attn_probs(q, k, scale)  # (B, H, T_cur, T_cur) fp32
            out_all = torch.matmul(attn, v.float()).to(v.dtype)
            attn_cat = out_all.transpose(1, 2).reshape(B, T_cur, a.num_heads * a.head_dim)
            attn_out = blk.drop_path1(blk.ls1(a.proj_drop(a.proj(attn_cat))))
            z = z + attn_out

            zn2 = blk.norm2(z)
            mlp_out, _ = _mlp_hidden_and_out(
                adapter,
                blk,
                zn2,
                patch_idx=patch_idx,
                new_reg_idx=new_reg_idx,
                neurons_to_redirect=neurons_by_layer.get(l, ()),
                redirect_mode=redirect_mode,
            )
            z = z + blk.drop_path2(blk.ls2(mlp_out))

            if l in cap_set:
                z_by_layer[l] = z[:, :T_orig, :].float().cpu()
                norms = z[:, :T_orig, :].float().norm(dim=-1)
                patch_norms_by_l[l] = norms[:, patch_idx].cpu()
                _, n_out = detect_outlier_tokens(norms, patch_idx, k_mad=k_mad)
                out_counts_by_l[l] = n_out
                q_cls_by_l[l] = q[:, :, cls_idx, :].float().cpu()
                k_patch_by_l[l] = k[:, :, patch_idx, :].float().cpu()

            if l == n_blocks - 1:
                cls_attn_row = attn[:, :, cls_idx, :]  # (B, H, T_cur)
                W_O, _, gamma = get_output_proj_and_layerscale(adapter, model, l)
                w_h = compute_head_weights(cls_attn_row, v, W_O, gamma=gamma)
                w_norm = w_h / w_h.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                ap = cls_attn_row[:, :, patch_idx]
                ap = ap / ap.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                last_attn_patch = ap.float()
                last_head_weights = w_norm.float()
                last_weighted_map = (ap * w_norm.unsqueeze(-1)).sum(dim=1).float()

    elif adapter.family == "open_clip_vit":
        vt = adapter._visual(model)
        for l, blk in enumerate(vt.transformer.resblocks):
            a = blk.attn
            T_cur = z.shape[1]
            H, d = a.num_heads, a.head_dim
            zn = blk.ln_1(z)
            Wq, Wk, Wv = a.in_proj_weight.chunk(3, dim=0)
            bq, bk, bv = a.in_proj_bias.chunk(3, dim=0)
            q = (zn @ Wq.T + bq).reshape(B, T_cur, H, d).transpose(1, 2)
            k = (zn @ Wk.T + bk).reshape(B, T_cur, H, d).transpose(1, 2)
            v = (zn @ Wv.T + bv).reshape(B, T_cur, H, d).transpose(1, 2)
            scale = float(d ** -0.5)

            attn = attn_probs(q, k, scale)
            out_all = torch.matmul(attn, v.float()).to(v.dtype)
            attn_cat = out_all.transpose(1, 2).reshape(B, T_cur, H * d)
            attn_out = a.out_proj(attn_cat)
            ls_1 = getattr(blk, "ls_1", None)
            if ls_1 is not None:
                attn_out = ls_1(attn_out)
            z = z + attn_out

            zn2 = blk.ln_2(z)
            mlp_out, _ = _mlp_hidden_and_out(
                adapter,
                blk,
                zn2,
                patch_idx=patch_idx,
                new_reg_idx=new_reg_idx,
                neurons_to_redirect=neurons_by_layer.get(l, ()),
                redirect_mode=redirect_mode,
            )
            ls_2 = getattr(blk, "ls_2", None)
            if ls_2 is not None:
                mlp_out = ls_2(mlp_out)
            z = z + mlp_out

            if l in cap_set:
                z_by_layer[l] = z[:, :T_orig, :].float().cpu()
                norms = z[:, :T_orig, :].float().norm(dim=-1)
                patch_norms_by_l[l] = norms[:, patch_idx].cpu()
                _, n_out = detect_outlier_tokens(norms, patch_idx, k_mad=k_mad)
                out_counts_by_l[l] = n_out
                q_cls_by_l[l] = q[:, :, cls_idx, :].float().cpu()
                k_patch_by_l[l] = k[:, :, patch_idx, :].float().cpu()

            if l == n_blocks - 1:
                cls_attn_row = attn[:, :, cls_idx, :]
                W_O, _, gamma = get_output_proj_and_layerscale(adapter, model, l)
                w_h = compute_head_weights(cls_attn_row, v, W_O, gamma=gamma)
                w_norm = w_h / w_h.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                ap = cls_attn_row[:, :, patch_idx]
                ap = ap / ap.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                last_attn_patch = ap.float()
                last_head_weights = w_norm.float()
                last_weighted_map = (ap * w_norm.unsqueeze(-1)).sum(dim=1).float()
    else:
        raise NotImplementedError(f"Unsupported family={adapter.family!r}")

    # Slice off appended test-time registers before passing to final norm / head
    z_orig = z[:, :T_orig, :]
    emb, logits = read_global_embedding_and_logits(adapter, model, z_orig, layout)
    emb_patch_mean = read_patch_mean_embedding(adapter, model, z_orig, layout)

    return {
        "z_final": z_orig,
        "emb": emb,
        "emb_patch_mean": emb_patch_mean,
        "logits": logits,
        "last_attn_patch": last_attn_patch,
        "last_head_weights": last_head_weights,
        "last_weighted_map": last_weighted_map,
        "z_by_layer": z_by_layer,
        "patch_norms_by_l": patch_norms_by_l,
        "out_counts_by_l": out_counts_by_l,
        "q_cls_by_l": q_cls_by_l,
        "k_patch_by_l": k_patch_by_l,
        "layout": layout,
        "n_registers_injected": int(n_registers),
        "n_neurons_redirected": len(selected_neurons),
    }


# --------------------------------------------------------------------------- Step 3: Mandatory Guide §6 Gate
def verify_i3_gate(
    baseline_out_count: float,
    i3_out_count: float,
    baseline_task_acc: float,
    i3_task_acc: float,
    *,
    min_out_reduction: float = 0.50,
    max_task_drop: float = 0.01,
) -> dict[str, Any]:
    """Mandatory Guide §6 I3 verification gate before interpreting downstream results.

    Requires:
      1. OUT token count falls by >= 50% (out_reduction_frac >= 0.50), AND
      2. Global task accuracy (k-NN@20 or Top-1) drops by <= 1.0 pt (<= 0.01).
    If either fails, returns i3_verified=False and h3_fallback='C1'.
    """
    if baseline_out_count <= 1e-12:
        out_red = 0.0
        out_ok = False
        reason_out = "baseline_has_zero_outliers"
    else:
        out_red = float((baseline_out_count - i3_out_count) / baseline_out_count)
        out_ok = out_red >= float(min_out_reduction)
        reason_out = None if out_ok else f"out_reduction={out_red:.3f}<{min_out_reduction:.2f}"

    task_drop = float(baseline_task_acc - i3_task_acc)
    task_ok = task_drop <= float(max_task_drop)
    reason_task = None if task_ok else f"task_drop={task_drop:.4f}>{max_task_drop:.4f}"

    reasons = [r for r in (reason_out, reason_task) if r is not None]
    passed = bool(out_ok and task_ok)
    return {
        "i3_verified": passed,
        "out_reduction_frac": out_red,
        "out_gate_pass": bool(out_ok),
        "task_drop": task_drop,
        "task_gate_pass": bool(task_ok),
        "exclusion_reason": "; ".join(reasons) if reasons else None,
        "h3_condition_used": "C2" if passed else "C1",
    }


def select_best_n_on_calibration(
    sweep_results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Select n* in {1, 2, 4, 8, 16, 32} on held-out calibration split by Guide §6 rule.

    Maximizes `out_reduction_frac` (tie-breaking toward smaller n; prefers candidates
    whose calibration task drop is <= 1 pt if task accuracy is logged).
    """
    if not sweep_results:
        raise ValueError("sweep_results must be non-empty")

    def _key(rec: Mapping[str, Any]) -> tuple[int, float, int]:
        # Prefer verified/safe task drop if provided, then highest out_reduction_frac, then smallest n
        task_ok = 1 if float(rec.get("task_drop", 0.0)) <= 0.01 else 0
        red = float(rec.get("out_reduction_frac", -1.0))
        n = int(rec["n"])
        return (task_ok, round(red, 6), -n)

    best = max(sweep_results, key=_key)
    return dict(best)
