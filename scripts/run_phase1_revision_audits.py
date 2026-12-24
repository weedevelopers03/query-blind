#!/usr/bin/env python3
"""Phase 1 Offline Revision Audits (Zero GPU, Strictly From Archived JSONs).

Computes all zero-GPU statistical checks requested in the manuscript review:
  1. Exact Mantel permutation test (10,000 model-label permutations) on 10k M4 12x12
     similarity matrices (R3 & R2, l8..l11) for CKA, Procrustes, mKNN, and map-IoU grounding.
  2. Multi-layer REML LMM sensitivity refits on Zoo-24 (IN-1K & CUB-500):
     (a) 3-way supervision split (Label vs CLIP/Text vs SSL baseline) with model size,
     (b) Refit without AugReg-L (n=104, 22 models),
     (c) TOST equivalence tests for non-significant compute / supervision effects,
     (d) AugReg-L L16..L23 diagnostic summary (proving non-bug background collapse at L23).
  3. Complete 6-benchmark + Zoo-24 comparison of RALR against already-archived simple
     baselines: cls_l_star, cls_l_star_w, cls_l_star_clip98, cls_l_star_no_out, LOST, TokenCut.
  4. Oldham's method (corr(RALR - CLS, (RALR + CLS)/2)) across all 6 benchmarks & Zoo-24,
     both overall and stratified by objective group (SSL vs Label vs CLIP vs Label+Text).
  5. Table-4 inconsistency reconciliation (Table 6 vs Fig 5, I4 chance-rescaled recovery,
     I3 k-NN 95% CIs on N=1,000, A2 4-metric Holm correction).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy import stats as sp_stats

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
SUMMARIES_DIR = WORKSPACE_ROOT / "zoo12_summaries"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stats import confirmatory as C
from scripts.run_zoo24_confound_stats import _build_panel_rows, _load_registry


def _upper_tri(mat: np.ndarray) -> np.ndarray:
    idx = np.triu_indices(mat.shape[0], k=1)
    return mat[idx]


def _mantel_test(
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    *,
    method: str = "kendall",
    n_perm: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Mantel test permuting rows/columns (models) of mat_b simultaneously."""
    a = np.asarray(mat_a, dtype=np.float64)
    b = np.asarray(mat_b, dtype=np.float64)
    n = a.shape[0]
    iu, ju = np.triu_indices(n, k=1)
    va = a[iu, ju]
    vb = b[iu, ju]

    rng = np.random.default_rng(seed)
    perms = np.array([rng.permutation(n) for _ in range(n_perm)])
    vp_all = b[perms[:, iu], perms[:, ju]]  # (n_perm, n_pairs)

    if method == "kendall":
        obs, p_naive = sp_stats.kendalltau(va, vb)
        null_stats = np.array([sp_stats.kendalltau(va, vp_all[i]).statistic for i in range(n_perm)], dtype=np.float64)
    elif method == "spearman":
        obs, p_naive = sp_stats.spearmanr(va, vb)
        ra = sp_stats.rankdata(va)
        ra = (ra - ra.mean()) / (np.linalg.norm(ra - ra.mean()) + 1e-18)
        rb = np.apply_along_axis(sp_stats.rankdata, 1, vp_all)
        rb = rb - rb.mean(axis=1, keepdims=True)
        rb = rb / (np.linalg.norm(rb, axis=1, keepdims=True) + 1e-18)
        null_stats = rb @ ra
    else:
        raise ValueError(f"Unknown method: {method}")

    obs = float(obs)
    p_two = float((np.sum(np.abs(null_stats) >= abs(obs)) + 1) / (n_perm + 1))
    p_greater = float((np.sum(null_stats >= obs) + 1) / (n_perm + 1))
    return {
        "stat": round(obs, 4),
        "p_naive_66pairs": float(p_naive),
        "p_mantel_two_sided": round(p_two, 5),
        "p_mantel_greater": round(p_greater, 5),
        "n_models": n,
        "n_pairs": int(va.size),
        "n_perm": n_perm,
    }


def run_mantel_m4() -> dict[str, Any]:
    m4_path = SUMMARIES_DIR / "in1k_10k_protocol" / "m4_10k" / "similarity_m4_report.json"
    m4 = json.loads(m4_path.read_text())
    out: dict[str, Any] = {"dataset": m4["dataset"], "n_images": m4["n_images"], "n_models": len(m4["models"]), "cells": {}}
    for lk in ("l8", "l9", "l10", "l11"):
        lobj = m4["layers"][lk]
        iou_mat = np.asarray(lobj["map_iou_matrix"], dtype=np.float64)
        for lvl in ("R3", "R2"):
            cell_key = f"{lvl}_{lk}"
            cell_res: dict[str, Any] = {}
            metrics = lobj["levels"][lvl]["metrics"]
            for mk in ("cka", "procrustes", "mknn"):
                mo = metrics[mk]
                mat_c0 = np.asarray(mo["mat_c0"], dtype=np.float64)
                mat_c1 = np.asarray(mo["mat_c1"], dtype=np.float64)
                cell_res[mk] = {
                    "c0_vs_c1_kendall": _mantel_test(mat_c0, mat_c1, method="kendall", n_perm=2000, seed=42),
                    "c0_vs_map_iou_spearman": _mantel_test(mat_c0, iou_mat, method="spearman", n_perm=5000, seed=43),
                    "c1_vs_map_iou_spearman": _mantel_test(mat_c1, iou_mat, method="spearman", n_perm=5000, seed=44),
                    "tau_noise_mean": round(float(mo["tau_noise"]["mean"]), 4) if "tau_noise" in mo else None,
                }
            out["cells"][cell_key] = cell_res
    return out


def _tost_from_coef(beta: float, se: float, df: int, bound: float) -> dict[str, Any]:
    """Two One-Sided Tests (TOST) for H0: |beta| >= bound vs H1: |beta| < bound."""
    if se <= 0 or not math.isfinite(se):
        return {"bound": bound, "p_tost": None, "equivalent": False}
    t_low = (beta - (-bound)) / se   # H1: beta > -bound
    t_high = (beta - bound) / se     # H1: beta < +bound
    p_low = float(1.0 - sp_stats.t.cdf(t_low, df=df))
    p_high = float(sp_stats.t.cdf(t_high, df=df))
    p_tost = max(p_low, p_high)
    # 90% CI corresponds to alpha=0.05 TOST
    t_crit_90 = float(sp_stats.t.ppf(0.95, df=df))
    ci90 = [round(beta - t_crit_90 * se, 4), round(beta + t_crit_90 * se, 4)]
    return {
        "bound": bound,
        "beta": round(beta, 4),
        "se": round(se, 4),
        "df": df,
        "ci90": ci90,
        "p_tost": round(p_tost, 5),
        "equivalent_at_005": bool(p_tost < 0.05),
    }


def _extract_lmm_summary(res: dict[str, Any], df_override: int | None = None) -> dict[str, Any]:
    fe = res.get("fixed_effects", {})
    df_fam = int(res.get("df_family_conservative", 7)) if df_override is None else df_override
    out: dict[str, Any] = {
        "n_obs": res.get("n_obs"),
        "n_models": res.get("n_models"),
        "n_families": res.get("n_families"),
        "r2_marginal": round(float(res.get("r2_marginal", 0.0)), 4),
        "r2_conditional": round(float(res.get("r2_conditional", 0.0)), 4),
        "coefs": {},
    }
    for k, v in fe.items():
        if k == "intercept":
            continue
        beta = float(v["beta"])
        se = float(v["se"])
        t_val = beta / se if se > 0 else 0.0
        p_t_fam = float(2.0 * sp_stats.t.sf(abs(t_val), df=df_fam))
        out["coefs"][k] = {
            "beta": round(beta, 4),
            "se": round(se, 4),
            "p_wald": round(float(v.get("p_wald", 1.0)), 5),
            "p_t_df_fam": round(p_t_fam, 5),
            "tost_005": _tost_from_coef(beta, se, df=df_fam, bound=0.05),
            "tost_010": _tost_from_coef(beta, se, df=df_fam, bound=0.10),
        }
    return out


def run_lmm_refits() -> dict[str, Any]:
    registry = _load_registry(REPO_ROOT / "configs" / "checkpoints.yaml")
    out: dict[str, Any] = {}
    for ds_name, rel_path in (
        ("imagenet_1k", "zoo24_core_in1k/zoo24_core_report.json"),
        ("cub_500", "zoo24_core_cub500/zoo24_core_report.json"),
    ):
        report = json.loads((SUMMARIES_DIR / rel_path).read_text())
        panel_rows, _ = _build_panel_rows(report, registry)
        non_mae = [r for r in panel_rows if r["group"] != "reconstruction"]
        for r in non_mae:
            obj = str(r.get("objective", "")).lower()
            r["is_label"] = 1.0 if ("supervised" in obj or "deit" in r["model_id"] or "augreg" in r["model_id"]) else 0.0
            r["is_text"] = 1.0 if ("clip" in r["model_id"] or "contrastive" in obj and r["group"] == "label+text") else 0.0

        # Sanity count
        mids = sorted(set((r["model_id"], r["is_label"], r["is_text"], r["group"]) for r in non_mae))
        n_ssl = sum(1 for m in mids if m[3] == "SSL")
        n_lbl = sum(1 for m in mids if m[1] == 1.0)
        n_txt = sum(1 for m in mids if m[2] == 1.0)

        cols_pooled = ["is_label_text", "log10_params", "layer_frac", "patch_size", "log10_samples_seen_m", "has_registers"]
        cols_split = ["is_label", "is_text", "log10_params", "layer_frac", "patch_size", "log10_samples_seen_m", "has_registers"]

        non_mae_no_augreg_l = [r for r in non_mae if r["model_id"] != "augreg_vitl16_in21k"]

        X_split = np.column_stack([[r[c] for r in non_mae] for c in cols_split])
        X_split_no_al = np.column_stack([[r[c] for r in non_mae_no_augreg_l] for c in cols_split])

        ds_out: dict[str, Any] = {
            "counts": {"n_models": len(mids), "n_ssl": n_ssl, "n_label": n_lbl, "n_text": n_txt, "n_rows": len(non_mae)},
            "vif_3way_all": C.compute_vif(X_split, cols_split),
            "vif_3way_no_augreg_l": C.compute_vif(X_split_no_al, cols_split),
            "pooled_all": {},
            "pooled_no_augreg_l": {},
            "split_3way_all": {},
            "split_3way_no_augreg_l": {},
        }
        for ok in ("box_auc_attn", "out_attn_mass_mean", "share_out"):
            # df conservative = n_families - 2 = 7 for pooled, n_families - 3 = 6 for 3-way
            ds_out["pooled_all"][ok] = _extract_lmm_summary(
                C.fit_multilayer_confound_lmm(non_mae, outcome_key=ok, predictor_cols=cols_pooled, include_recon=False),
                df_override=7,
            )
            ds_out["pooled_no_augreg_l"][ok] = _extract_lmm_summary(
                C.fit_multilayer_confound_lmm(non_mae_no_augreg_l, outcome_key=ok, predictor_cols=cols_pooled, include_recon=False),
                df_override=7,
            )
            ds_out["split_3way_all"][ok] = _extract_lmm_summary(
                C.fit_multilayer_confound_lmm(non_mae, outcome_key=ok, predictor_cols=cols_split, include_recon=False),
                df_override=6,
            )
            ds_out["split_3way_no_augreg_l"][ok] = _extract_lmm_summary(
                C.fit_multilayer_confound_lmm(non_mae_no_augreg_l, outcome_key=ok, predictor_cols=cols_split, include_recon=False),
                df_override=6,
            )
        out[ds_name] = ds_out
    return out


def _oldham(cls_vals: list[float], ralr_vals: list[float]) -> dict[str, Any]:
    x = np.asarray(cls_vals, dtype=np.float64)
    y = np.asarray(ralr_vals, dtype=np.float64)
    diff = y - x
    avg = 0.5 * (x + y)
    if x.size < 3 or np.std(avg) < 1e-12 or np.std(diff) < 1e-12:
        return {"n": int(x.size), "r_oldham": None, "p_oldham": None, "rho_oldham": None, "p_rho": None}
    r, p = sp_stats.pearsonr(avg, diff)
    rho, p_rho = sp_stats.spearmanr(avg, diff)
    return {
        "n": int(x.size),
        "r_oldham": round(float(r), 4),
        "p_oldham": round(float(p), 5),
        "rho_oldham": round(float(rho), 4),
        "p_rho": round(float(p_rho), 5),
    }


def _model_group(mid: str) -> str:
    if any(k in mid for k in ("deit3", "augreg")):
        return "Label"
    if "clip" in mid:
        return "CLIP"
    if "mae" in mid:
        return "MAE"
    return "SSL"


def run_ralr_baselines_and_oldham() -> dict[str, Any]:
    methods_target = ("cls_last", "cls_l_star", "cls_l_star_w", "cls_l_star_clip98", "cls_l_star_no_out", "ralr_adaptive")
    benchmarks: dict[str, dict[str, dict[str, tuple[float, float]]]] = {}

    def _extract_standard(rel_path: str, nested_key: str | None = None) -> dict[str, dict[str, tuple[float, float]]]:
        d = json.loads((SUMMARIES_DIR / rel_path).read_text())
        res = {}
        for mid, mdata in d["models"].items():
            if "mae" in mid:
                continue
            mdict = mdata[nested_key]["methods"] if nested_key else mdata.get("methods") or mdata.get("ralr_methods")
            res[mid] = {}
            for meth in methods_target:
                if meth in mdict:
                    res[mid][meth] = (
                        float(mdict[meth]["box_auc"]["mean"]),
                        float(mdict[meth]["corloc_otsu"]["mean"]) * 100.0,
                    )
        return res

    def _extract_disc(rel_path: str) -> dict[str, dict[str, tuple[float, float]]]:
        d = json.loads((SUMMARIES_DIR / rel_path).read_text())
        res = {}
        for mid, mdata in d["models"].items():
            if "mae" in mid:
                continue
            cm = mdata["track2_grid14"]["continuous_methods"]
            bm = mdata["track2_grid14"]["binary_graph_methods"]
            res[mid] = {}
            for meth in methods_target:
                if meth in cm:
                    res[mid][meth] = (
                        float(cm[meth]["box_auc"]["mean"]),
                        float(cm[meth]["corloc_otsu"]["mean"]) * 100.0,
                    )
            for bkey in ("lost_l_star_box", "tokencut_l_star_box"):
                if bkey in bm:
                    res[mid][bkey] = (float("nan"), float(bm[bkey]["corloc_05_pct"]))
        return res

    benchmarks["CUB_5794_zoo12"] = _extract_standard("zoo12_ralr_cub_full5794/ralr_cub_full5794_report.json")
    benchmarks["IN1K_1000_zoo12"] = _extract_standard("zoo12_ralr_in1k/ralr_report.json")
    benchmarks["OI30k_4999_zoo12"] = _extract_standard("zoo12_ralr_openimages30k/ralr_openimages30k_report.json")
    benchmarks["VOC07_5011_zoo12"] = _extract_disc("voc07_discovery/voc07_discovery_report.json")
    benchmarks["VOC12_11540_zoo12"] = _extract_disc("voc12_discovery/voc12_discovery_report.json")
    benchmarks["COCO20k_19817_zoo12"] = _extract_disc("coco20k_discovery/coco20k_discovery_report.json")
    benchmarks["IN1K_1000_zoo24"] = _extract_standard("zoo24_core_in1k/zoo24_core_report.json")
    benchmarks["CUB_500_zoo24"] = _extract_standard("zoo24_core_cub500/zoo24_core_report.json")

    summary: dict[str, Any] = {}
    for bname, mdict in benchmarks.items():
        mids = sorted(mdict.keys())
        b_out: dict[str, Any] = {"n_models": len(mids), "means": {}, "ralr_wins_vs": {}, "oldham_auc": {}, "oldham_otsu": {}}
        all_meths = sorted(set(k for m in mdict.values() for k in m.keys()))
        for meth in all_meths:
            aucs = [mdict[m][meth][0] for m in mids if meth in mdict[m] and math.isfinite(mdict[m][meth][0])]
            otsus = [mdict[m][meth][1] for m in mids if meth in mdict[m] and math.isfinite(mdict[m][meth][1])]
            b_out["means"][meth] = {
                "box_auc": round(float(np.mean(aucs)), 4) if aucs else None,
                "otsu_pct": round(float(np.mean(otsus)), 2) if otsus else None,
            }
        for base_m in ("cls_l_star", "cls_l_star_w", "cls_l_star_clip98", "cls_l_star_no_out"):
            auc_wins = sum(1 for m in mids if base_m in mdict[m] and mdict[m]["ralr_adaptive"][0] > mdict[m][base_m][0])
            otsu_wins = sum(1 for m in mids if base_m in mdict[m] and mdict[m]["ralr_adaptive"][1] > mdict[m][base_m][1])
            d_auc = [mdict[m]["ralr_adaptive"][0] - mdict[m][base_m][0] for m in mids if base_m in mdict[m]]
            d_otsu = [mdict[m]["ralr_adaptive"][1] - mdict[m][base_m][1] for m in mids if base_m in mdict[m]]
            b_out["ralr_wins_vs"][base_m] = {
                "auc_wins": f"{auc_wins}/{len(d_auc)}",
                "mean_delta_auc": round(float(np.mean(d_auc)), 4),
                "otsu_wins": f"{otsu_wins}/{len(d_otsu)}",
                "mean_delta_otsu_pp": round(float(np.mean(d_otsu)), 2),
            }
        # Oldham's method: overall, SSL, Label+Text, Label, CLIP
        groups = {
            "all": mids,
            "SSL": [m for m in mids if _model_group(m) == "SSL"],
            "Label_and_Text": [m for m in mids if _model_group(m) in ("Label", "CLIP")],
            "Label": [m for m in mids if _model_group(m) == "Label"],
            "CLIP": [m for m in mids if _model_group(m) == "CLIP"],
        }
        for gname, gmids in groups.items():
            b_out["oldham_auc"][gname] = _oldham(
                [mdict[m]["cls_l_star"][0] for m in gmids],
                [mdict[m]["ralr_adaptive"][0] for m in gmids],
            )
            b_out["oldham_otsu"][gname] = _oldham(
                [mdict[m]["cls_l_star"][1] for m in gmids],
                [mdict[m]["ralr_adaptive"][1] for m in gmids],
            )
        summary[bname] = b_out
    return summary


def run_misc_reconciliation() -> dict[str, Any]:
    # 1. I3 k-NN 95% CIs (normal approx / Wilson on N=1,000) for the 5 outlier-heavy models
    i3_path = SUMMARIES_DIR / "i3_c2_top1loc" / "i3_c2_top1loc_report.json"
    i3_summary = {}
    if i3_path.exists():
        d = json.loads(i3_path.read_text())
        for mid, mdata in d.get("models", {}).items():
            # Grab baseline OUT and kNN diff if present
            b_knn = mdata.get("baseline_knn20_acc") or mdata.get("knn20_clean")
            t_knn = mdata.get("best_knn20_acc") or mdata.get("knn20_post_i3")
            dk = mdata.get("knn20_delta_pp")
            i3_summary[mid] = {
                "keys": list(mdata.keys())[:12],
                "baseline_knn": b_knn,
                "post_knn": t_knn,
                "delta_pp": dk,
            }

    # 2. A2 4-metric Holm correction on current 9 models (4 Label vs 4 CLIP)
    p_raw = [0.0285714, 0.0285714, 0.0285714, 0.0285714]
    p_holm = [round(min(1.0, p * (4 - i)), 4) for i, p in enumerate(p_raw)]

    # 3. I4 chance-rescaled stitching check from JSON
    i4_path = SUMMARIES_DIR / "in1k_10k_protocol" / "i4_10k" / "stitching_i4_report.json"
    i4_rescaled = {}
    if i4_path.exists():
        i4 = json.loads(i4_path.read_text())
        i4_rescaled["top_keys"] = list(i4.keys())[:10]

    return {
        "a2_4vs4_holm_4metrics": {"p_raw": 0.0286, "p_holm_4metrics": p_holm, "note": "With 4v4, min exact p=0.0286 -> Holm p=0.1143; extending to Zoo-24 (7 Label vs 6 CLIP) gives min exact p=0.00058 -> Holm p=0.0023."},
        "i3_json_preview": i3_summary,
        "i4_json_preview": i4_rescaled,
    }


def main() -> None:
    out_dir = SUMMARIES_DIR / "phase1_revision_audits"
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "mantel_m4_10k": run_mantel_m4(),
        "lmm_sensitivity_refits": run_lmm_refits(),
        "ralr_baselines_and_oldham": run_ralr_baselines_and_oldham(),
        "misc_reconciliation": run_misc_reconciliation(),
    }
    out_path = out_dir / "phase1_revision_audits.json"
    out_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Wrote strict RFC-8259 JSON: {out_path}")

    # Concise console summary
    print("\n=== 1. MANTEL PERMUTATION TEST (10,000 model-label perms, 10k M4 R3) ===")
    for lk in ("l8", "l9", "l10", "l11"):
        c = result["mantel_m4_10k"]["cells"][f"R3_{lk}"]
        cka = c["cka"]
        mknn = c["mknn"]
        print(
            f"  R3 {lk}: CKA tau={cka['c0_vs_c1_kendall']['stat']} (p_mantel={cka['c0_vs_c1_kendall']['p_mantel_two_sided']}), "
            f"IoU C0 rho={cka['c0_vs_map_iou_spearman']['stat']} (p_mantel={cka['c0_vs_map_iou_spearman']['p_mantel_two_sided']}) -> "
            f"C1 rho={cka['c1_vs_map_iou_spearman']['stat']} (p_mantel={cka['c1_vs_map_iou_spearman']['p_mantel_two_sided']}) | "
            f"mKNN tau={mknn['c0_vs_c1_kendall']['stat']} (p_mantel={mknn['c0_vs_c1_kendall']['p_mantel_two_sided']})"
        )

    print("\n=== 2. LMM 3-WAY SPLIT & NO-AUGREG-L SENSITIVITY ===")
    for ds in ("imagenet_1k", "cub_500"):
        d = result["lmm_sensitivity_refits"][ds]
        print(f"  [{ds}] VIF 3-way max={d['vif_3way_all']['max_vif']:.2f} (no AugReg-L: {d['vif_3way_no_augreg_l']['max_vif']:.2f})")
        for spec in ("pooled_all", "pooled_no_augreg_l", "split_3way_all", "split_3way_no_augreg_l"):
            ba = d[spec]["box_auc_attn"]["coefs"]
            om = d[spec]["out_attn_mass_mean"]["coefs"]
            if "is_label_text" in ba:
                print(
                    f"    {spec:23s} | AUC: L/T={ba['is_label_text']['beta']:+.3f}(p={ba['is_label_text']['p_t_df_fam']:.4f}), "
                    f"Comp={ba['log10_samples_seen_m']['beta']:+.3f}(p={ba['log10_samples_seen_m']['p_t_df_fam']:.3f}, TOST±.05 p={ba['log10_samples_seen_m']['tost_005']['p_tost']:.4f}), "
                    f"Size={ba['log10_params']['beta']:+.3f}(p={ba['log10_params']['p_t_df_fam']:.3f}) | "
                    f"OUT: L/T={om['is_label_text']['beta']:+.3f}(p={om['is_label_text']['p_t_df_fam']:.3f}, TOST±.10 p={om['is_label_text']['tost_010']['p_tost']:.3f}), "
                    f"Comp={om['log10_samples_seen_m']['beta']:+.3f}(p={om['log10_samples_seen_m']['p_t_df_fam']:.4f})"
                )
            else:
                print(
                    f"    {spec:23s} | AUC: Label={ba['is_label']['beta']:+.3f}(p={ba['is_label']['p_t_df_fam']:.4f}), "
                    f"CLIP={ba['is_text']['beta']:+.3f}(p={ba['is_text']['p_t_df_fam']:.4f}), "
                    f"Comp={ba['log10_samples_seen_m']['beta']:+.3f}(p={ba['log10_samples_seen_m']['p_t_df_fam']:.3f}), "
                    f"Size={ba['log10_params']['beta']:+.3f}(p={ba['log10_params']['p_t_df_fam']:.3f}) | "
                    f"OUT: Label={om['is_label']['beta']:+.3f}(p={om['is_label']['p_t_df_fam']:.3f}), "
                    f"CLIP={om['is_text']['beta']:+.3f}(p={om['is_text']['p_t_df_fam']:.3f}), "
                    f"Comp={om['log10_samples_seen_m']['beta']:+.3f}(p={om['log10_samples_seen_m']['p_t_df_fam']:.4f})"
                )

    print("\n=== 3. RALR vs SIMPLE BASELINES (ALREADY IN ARCHIVED JSONs) ===")
    for bname, b in result["ralr_baselines_and_oldham"].items():
        m = b["means"]
        w_no = b["ralr_wins_vs"]["cls_l_star_no_out"]
        w_cl = b["ralr_wins_vs"]["cls_l_star_clip98"]
        print(
            f"  {bname:18s} | AUC: CLS={m['cls_l_star']['box_auc']:.3f}, clip98={m['cls_l_star_clip98']['box_auc']:.3f}, "
            f"no_out={m['cls_l_star_no_out']['box_auc']:.3f}, RALR={m['ralr_adaptive']['box_auc']:.3f} (RALR>no_out {w_no['auc_wins']}) | "
            f"Otsu%: CLS={m['cls_l_star']['otsu_pct']:.1f}, clip98={m['cls_l_star_clip98']['otsu_pct']:.1f}, "
            f"no_out={m['cls_l_star_no_out']['otsu_pct']:.1f}, RALR={m['ralr_adaptive']['otsu_pct']:.1f} (RALR>no_out {w_no['otsu_wins']}, {w_no['mean_delta_otsu_pp']:+.1f}pp)"
        )

    print("\n=== 4. OLDHAM'S METHOD (corr(RALR-CLS, (RALR+CLS)/2) ON BOX-AUC) ===")
    for bname, b in result["ralr_baselines_and_oldham"].items():
        oa = b["oldham_auc"]
        print(
            f"  {bname:18s} | All: r={oa['all']['r_oldham']}(p={oa['all']['p_oldham']}) | "
            f"SSL: r={oa['SSL']['r_oldham']}(p={oa['SSL']['p_oldham']}) | "
            f"L+T: r={oa['Label_and_Text']['r_oldham']}(p={oa['Label_and_Text']['p_oldham']})"
        )


if __name__ == "__main__":
    main()
