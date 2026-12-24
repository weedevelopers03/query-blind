#!/usr/bin/env python3
"""Colab Run B: Norm-Controlled CKA Baselines on ImageNet-1K (12-Model Zoo).

Tests whether the patch-level (R3) CKA ranking reorder under outlier masking goes beyond
raw token norm by comparing five conditions on the exact same R3 patch tokens:
  1. C0               : Raw centered patch tokens
  2. C1_out           : Masking OUT tokens (> median + 5*MAD)
  3. C1_l2norm        : L2-normalizing every token to unit norm (removes all norm differences)
  4. C1_l2norm_no_out : L2-normalizing AND masking OUT tokens (tests direction-only outlier effect)
  5. C1_clip          : Clipping token norms at per-image median + 5*MAD (preserves direction, caps norm)
  6. C1_clip_no_out   : Clipping norms AND masking OUT tokens
  7. C1_norm_matched  : Masking top-norm NON-OUT tokens matched in count per image to OUT tokens
  8. C1_rand          : 5-seed matched random masking (baseline control)

Reports Kendall's tau vs C0 and vs C1_out, plus exact Mantel 12-model permutation p-values.
Reuses cached feature_cache/<model>_l<layer>.npz if present.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats as sp_stats

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.preprocess import load_imagenet_val_pilot_split
from measures import similarity as sim_mod
from scripts.run_pilot_m1_m2 import _git_sha, resolve_model_ids
from scripts.run_pilot_similarity_m4 import extract_model_m4_features


def _upper_tri(m: np.ndarray) -> np.ndarray:
    return m[np.triu_indices(m.shape[0], k=1)]


def _mantel_kendall(mat_a: np.ndarray, mat_b: np.ndarray, n_perm: int = 2000, seed: int = 42) -> dict:
    a, b = np.asarray(mat_a, dtype=np.float64), np.asarray(mat_b, dtype=np.float64)
    n = a.shape[0]
    iu, ju = np.triu_indices(n, k=1)
    va, vb = a[iu, ju], b[iu, ju]
    obs = float(sp_stats.kendalltau(va, vb).statistic)
    rng = np.random.default_rng(seed)
    nulls = np.empty(n_perm, dtype=np.float64)
    for k in range(n_perm):
        p = rng.permutation(n)
        nulls[k] = float(sp_stats.kendalltau(va, b[p[iu], p[ju]]).statistic)
    p_two = float((np.sum(np.abs(nulls) >= abs(obs)) + 1) / (n_perm + 1))
    return {"tau": round(obs, 4), "p_mantel": round(p_two, 5)}


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(norms, 1e-8)).astype(np.float32)


def _clip_norms(x: np.ndarray, k_mad: float = 5.0) -> np.ndarray:
    """Clip per-token L2 norm at each image's median + k_mad * MAD cap."""
    norms = np.linalg.norm(x.astype(np.float64), axis=-1)  # (I, P)
    med = np.median(norms, axis=1, keepdims=True)
    mad = np.median(np.abs(norms - med), axis=1, keepdims=True)
    cap = med + k_mad * np.maximum(mad, 1e-8)
    scale = np.minimum(1.0, cap / np.maximum(norms, 1e-8))
    return (x * scale[..., None]).astype(np.float32)


def _top_non_out_norm_mask(x: np.ndarray, out_mask: np.ndarray) -> np.ndarray:
    """Mask the highest-norm NON-OUT tokens per image matched in count to out_mask."""
    I, P, _ = x.shape
    norms = np.linalg.norm(x.astype(np.float64), axis=-1)
    matched = np.zeros_like(out_mask, dtype=bool)
    for i in range(I):
        k = int(out_mask[i].sum())
        if k <= 0:
            continue
        cand = np.where(~out_mask[i])[0]
        if cand.size == 0:
            continue
        k_take = min(k, cand.size)
        order = cand[np.argsort(-norms[i, cand])[:k_take]]
        matched[i, order] = True
    return matched


def _compute_cka_matrix(tok_dict: dict[str, np.ndarray], mask_dict: dict[str, np.ndarray] | None, model_ids: list[str], device: torch.device, seed: int = 0) -> np.ndarray:
    M = len(model_ids)
    # Flatten (I, P, D) -> (I*P, D)
    flat_tok = {m: tok_dict[m].reshape(-1, tok_dict[m].shape[-1]) for m in model_ids}
    if mask_dict is None:
        flat_mask = {m: np.zeros(flat_tok[m].shape[0], dtype=bool) for m in model_ids}
    else:
        flat_mask = {m: mask_dict[m].reshape(-1).astype(bool) for m in model_ids}

    mat = np.eye(M, dtype=np.float64)
    for i in range(M):
        for j in range(i + 1, M):
            valid = (~flat_mask[model_ids[i]]) & (~flat_mask[model_ids[j]])
            X = flat_tok[model_ids[i]][valid]
            Y = flat_tok[model_ids[j]][valid]
            val = sim_mod.debiased_linear_cka(X, Y, batch_size=512, min_batches=20, seed=seed, device=device)
            mat[i, j] = mat[j, i] = float(val)
    return mat


def main(argv=None):
    ap = argparse.ArgumentParser(description="Norm-controlled CKA baselines on 12-model R3 patch tokens.")
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--imagenet_xml_dir", required=True)
    ap.add_argument("--split_file", default=str(REPO_ROOT / "configs" / "splits" / "imagenet_val_pilot_1000_seed0.txt"))
    ap.add_argument("--n_images", type=int, default=1000)
    ap.add_argument("--m4_dir", default="/content/m4_norm_controls_cache")
    ap.add_argument("--out_json", default="/content/m4_norm_controls/m4_norm_controls_report.json")
    ap.add_argument("--models", default="zoo12")
    ap.add_argument("--layers", default="8,9,10,11")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--weights_cache_dir", default=str(Path.home() / ".cache" / "queryblind_weights"))
    ap.add_argument("--smoke_random", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_ids = resolve_model_ids(args.models)
    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]

    samples = load_imagenet_val_pilot_split(
        args.images_dir, args.imagenet_xml_dir, n_images=args.n_images, seed=0, split_file=Path(args.split_file),
    )
    image_items = [(s.image_id, s.image_path) for s in samples]
    n_img = len(image_items)

    cache_dir = Path(args.m4_dir) / "feature_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    idx_file = Path(args.m4_dir) / "r3_patch_indices.npy"
    if idx_file.exists():
        r3_patch_idx = np.load(idx_file)
    else:
        r3_patch_idx = sim_mod.sample_r3_patch_indices(n_img, n_patches=196, patches_per_image=8, seed=0)
        np.save(idx_file, r3_patch_idx)

    for mid in model_ids:
        if all((cache_dir / f"{mid}_l{l}.npz").exists() for l in layers):
            print(f"[{mid}] reusing cached R3 features", flush=True)
            continue
        extract_model_m4_features(
            mid, image_items, r3_patch_idx, layers, device, cache_dir, Path(args.weights_cache_dir),
            batch_size=args.batch_size, smoke_random=args.smoke_random,
        )

    per_layer = {}
    print(f"\n=== Norm-Controlled CKA Audit (N={n_img}, 12 models, R3 patches) ===", flush=True)
    for l in layers:
        r3_raw, r3_out, r3_l2, r3_clip, r3_top_non_out = {}, {}, {}, {}, {}
        for mid in model_ids:
            z = np.load(cache_dir / f"{mid}_l{l}.npz")
            raw = z["r3"]          # (I, 8, D)
            out = z["r3_out"]      # (I, 8) bool
            r3_raw[mid] = raw
            r3_out[mid] = out
            r3_l2[mid] = _l2_normalize(raw)
            r3_clip[mid] = _clip_norms(raw, k_mad=5.0)
            r3_top_non_out[mid] = _top_non_out_norm_mask(raw, out)

        m_c0 = _compute_cka_matrix(r3_raw, None, model_ids, device, seed=0)
        m_c1 = _compute_cka_matrix(r3_raw, r3_out, model_ids, device, seed=0)
        m_l2 = _compute_cka_matrix(r3_l2, None, model_ids, device, seed=0)
        m_l2_no = _compute_cka_matrix(r3_l2, r3_out, model_ids, device, seed=0)
        m_cl = _compute_cka_matrix(r3_clip, None, model_ids, device, seed=0)
        m_cl_no = _compute_cka_matrix(r3_clip, r3_out, model_ids, device, seed=0)
        m_top_non = _compute_cka_matrix(r3_raw, r3_top_non_out, model_ids, device, seed=0)

        res_l = {
            "tau_c0_vs_c1_out": _mantel_kendall(m_c0, m_c1),
            "tau_c0_vs_l2norm": _mantel_kendall(m_c0, m_l2),
            "tau_l2norm_vs_l2norm_no_out": _mantel_kendall(m_l2, m_l2_no),
            "tau_c1_out_vs_l2norm": _mantel_kendall(m_c1, m_l2),
            "tau_c0_vs_clip": _mantel_kendall(m_c0, m_cl),
            "tau_clip_vs_clip_no_out": _mantel_kendall(m_cl, m_cl_no),
            "tau_c0_vs_top_non_out_norm_matched": _mantel_kendall(m_c0, m_top_non),
            "matrices": {
                "c0": np.round(m_c0, 5).tolist(),
                "c1_out": np.round(m_c1, 5).tolist(),
                "l2norm": np.round(m_l2, 5).tolist(),
                "l2norm_no_out": np.round(m_l2_no, 5).tolist(),
                "clip": np.round(m_cl, 5).tolist(),
                "clip_no_out": np.round(m_cl_no, 5).tolist(),
                "top_non_out_matched": np.round(m_top_non, 5).tolist(),
            },
        }
        per_layer[f"l{l}"] = res_l
        print(
            f"  l={l:2d} | C0 vs C1_out={res_l['tau_c0_vs_c1_out']['tau']:.3f} | "
            f"C0 vs L2={res_l['tau_c0_vs_l2norm']['tau']:.3f} | "
            f"L2 vs L2_noOut={res_l['tau_l2norm_vs_l2norm_no_out']['tau']:.3f} | "
            f"C0 vs Clip={res_l['tau_c0_vs_clip']['tau']:.3f} | "
            f"Clip vs Clip_noOut={res_l['tau_clip_vs_clip_no_out']['tau']:.3f} | "
            f"C0 vs TopNonOut={res_l['tau_c0_vs_top_non_out_norm_matched']['tau']:.3f}",
            flush=True,
        )

    payload = {
        "git_sha": _git_sha(),
        "dataset": "imagenet_1k",
        "n_images": n_img,
        "models": model_ids,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "layers": per_layer,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(f"\nSaved -> {out_p} ({payload['elapsed_sec']}s)")
    # Print compact summary without huge matrices for easy copy-back
    compact = {k: v for k, v in payload.items() if k != "layers"}
    compact["layers"] = {lk: {mk: mv for mk, mv in lv.items() if mk != "matrices"} for lk, lv in per_layer.items()}
    print("=== COPY THIS JSON BACK ===")
    print(json.dumps(compact, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
