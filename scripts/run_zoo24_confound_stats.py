#!/usr/bin/env python3
"""Zero-GPU Guide §10.2–§10.3 Statistical Upgrade on Archived Zoo-24 Results.

Computes from already-archived Zoo-24 JSONs (no GPU, zero data recomputation):
  1. Exact Variance Inflation Factor (VIF) audit on Guide §10.3 covariates (verifying
     14x14 protocol collinearity eval_resolution = 14 * patch_size vs identifiable pruned set).
  2. Exact REML multi-layer Linear Mixed Model with (1 | model_family) + (1 | model_id)
     across all 23 non-MAE Zoo-24 checkpoints (112 model-layer rows, 9 families):
       Y_{m,l} ~ I(label+text) + log10(params) + layer_frac + patch_size
                 + log10(pretrain_images_m) + log10(epochs) + has_registers
                 + (1 | model_family) + (1 | model_id)
  3. Efron (1987) BCa 95% bootstrap CIs (B=5,000) for Zoo-24 SSL vs Label/Text contrasts
     and for the RALR floor-raiser regression slope.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy import stats as sp_stats

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stats import confirmatory as C

OUTCOMES_MULTILAYER = (
    "box_auc_attn",
    "out_attn_mass_mean",
    "share_out",
    "bss_norm",
    "qii_s4",
    "omega2_key",
)

OUTCOMES_LSTAR = (
    ("clean_box_auc_at_l_star", "Clean [CLS]@l* box-AUC"),
    ("out_attn_mass_at_l_star", "OUT attn mass at l*"),
    ("out_attn_mass_max_last_third", "Max last-third OUT attn mass"),
    ("share_out_max_last_third", "Max last-third OUT share"),
    ("bss_norm_at_l_star", "BSS_norm at l*"),
    ("qii_s4_at_l_star", "QII_S4 at l*"),
    ("omega2_key_at_l_star", "omega2_key at l*"),
    ("delta_box_auc_ralr", "RALR Delta box-AUC vs [CLS]@l*"),
)


def _load_registry(path: Path) -> dict[str, dict[str, Any]]:
    rows = yaml.safe_load(path.read_text())
    return {r["id"]: r for r in rows}


def _build_panel_rows(zoo_report: dict[str, Any], registry: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    panel_rows: list[dict[str, Any]] = []
    model_rows: list[dict[str, Any]] = []

    for mid, mdata in zoo_report["models"].items():
        reg = registry[mid]
        grp = C.classify_supervision_group(mid, reg.get("objective"))
        patch_sz = C._parse_patch_size(reg.get("arch", ""))
        base = {
            "model_id": mid,
            "model_family": C.infer_model_family(mid),
            "set": reg.get("set"),
            "objective": reg.get("objective"),
            "group": grp,
            "is_label_text": 1.0 if grp == "label+text" else 0.0,
            "is_recon": 1.0 if grp == "reconstruction" else 0.0,
            "log10_params": math.log10(float(reg["params_m"])),
            "patch_size": float(patch_sz),
            "log10_pretrain_images_m": math.log10(float(reg["pretrain_images_m"])),
            "log10_epochs": math.log10(float(reg["epochs"])),
            "log10_samples_seen_m": math.log10(float(reg["pretrain_images_m"]) * float(reg["epochs"])),
            "has_registers": 1.0 if int(reg["registers"]) > 0 else 0.0,
            "eval_resolution": float(mdata.get("resolution", reg["native_res"])),
            "native_res": float(reg["native_res"]),
        }

        ms = mdata["model_summary"]
        l_star = int(ms["l_star"])
        depth = int(mdata.get("depth", reg.get("depth", 12)))
        m_row = {**base, "layer_frac": float((l_star + 1) / depth)}
        for k, _ in OUTCOMES_LSTAR:
            if k in ms and ms[k] is not None:
                m_row[k] = float(ms[k])
        model_rows.append(m_row)

        for _lk, lrec in sorted(mdata["layers"].items(), key=lambda kv: int(kv[0])):
            row = {**base, "layer": int(lrec["layer"]), "layer_frac": float(lrec["layer_frac"])}
            for ok in OUTCOMES_MULTILAYER:
                if ok in lrec and lrec[ok] is not None:
                    row[ok] = float(lrec[ok])
            panel_rows.append(row)

    return panel_rows, model_rows


def _bca_group_diff(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    *,
    n_boot: int = 5000,
    seed: int = 0,
) -> dict[str, Any]:
    """Two-sample difference mean(a) - mean(b) with Efron BCa CI (stratified bootstrap + exact two-sample jackknife)."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    na, nb = int(a.size), int(b.size)
    theta_hat = float(a.mean() - b.mean())

    rng = np.random.default_rng(int(seed))
    ia = rng.integers(0, na, size=(int(n_boot), na))
    ib = rng.integers(0, nb, size=(int(n_boot), nb))
    boot_diffs = a[ia].mean(axis=1) - b[ib].mean(axis=1)

    p_lo, p_hi = C.bootstrap_ci_at_alpha(boot_diffs, 0.05)
    prop_less = float(np.mean(boot_diffs < theta_hat))
    prop_less = min(max(prop_less, 1.0 / (2.0 * len(boot_diffs))), 1.0 - 1.0 / (2.0 * len(boot_diffs)))
    z0 = float(sp_stats.norm.ppf(prop_less))

    # Empirical influence values for two-sample difference of means
    infl_a = (a - a.mean()) / float(na)
    infl_b = -(b - b.mean()) / float(nb)
    u = np.concatenate([infl_a, infl_b])
    denom_sq = float(np.sum(u ** 2))
    accel = float(np.sum(u ** 3) / (6.0 * (denom_sq ** 1.5))) if denom_sq > 1e-24 else 0.0

    z_lo = float(sp_stats.norm.ppf(0.025))
    z_hi = float(sp_stats.norm.ppf(0.975))

    def _q(za: float) -> float:
        d = 1.0 - accel * (z0 + za)
        if abs(d) < 1e-12:
            return 0.025 if za < 0 else 0.975
        return min(max(float(sp_stats.norm.cdf(z0 + (z0 + za) / d)), 0.0), 1.0)

    q1, q2 = _q(z_lo), _q(z_hi)
    if q1 > q2:
        q1, q2 = q2, q1
    bca_lo, bca_hi = float(np.quantile(boot_diffs, q1)), float(np.quantile(boot_diffs, q2))
    mwu = sp_stats.mannwhitneyu(a, b, alternative="two-sided")

    return {
        "n_a": na,
        "n_b": nb,
        "mean_a": round(float(a.mean()), 4),
        "mean_b": round(float(b.mean()), 4),
        "diff_a_minus_b": round(theta_hat, 4),
        "ci95_bca": [round(bca_lo, 4), round(bca_hi, 4)],
        "ci95_percentile": [round(p_lo, 4), round(p_hi, 4)],
        "z0": round(z0, 4),
        "accel": round(accel, 4),
        "mann_whitney_u": float(mwu.statistic),
        "mann_whitney_p": float(mwu.pvalue),
    }


def _bca_slope(x: np.ndarray, y: np.ndarray, *, n_boot: int = 5000, seed: int = 0) -> dict[str, Any]:
    """Paired (x, y) OLS slope with Efron BCa 95% CI."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = int(x.size)

    def _slope(xv: np.ndarray, yv: np.ndarray) -> float:
        xc = xv - xv.mean()
        denom = float(np.sum(xc ** 2))
        return float(np.sum(xc * (yv - yv.mean())) / denom) if denom > 1e-18 else float("nan")

    reg = sp_stats.linregress(x, y)
    theta_hat = float(reg.slope)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_vals = np.array([_slope(x[row], y[row]) for row in idx], dtype=np.float64)
    boot_vals = boot_vals[np.isfinite(boot_vals)]
    jack = np.array([_slope(np.delete(x, i), np.delete(y, i)) for i in range(n)], dtype=np.float64)

    p_lo, p_hi = C.bootstrap_ci_at_alpha(boot_vals, 0.05)
    prop_less = min(max(float(np.mean(boot_vals < theta_hat)), 1.0 / (2.0 * len(boot_vals))), 1.0 - 1.0 / (2.0 * len(boot_vals)))
    z0 = float(sp_stats.norm.ppf(prop_less))
    diff_j = jack.mean() - jack
    denom_sq = float(np.sum(diff_j ** 2))
    accel = float(np.sum(diff_j ** 3) / (6.0 * (denom_sq ** 1.5))) if denom_sq > 1e-24 else 0.0

    def _q(za: float) -> float:
        d = 1.0 - accel * (z0 + za)
        if abs(d) < 1e-12:
            return 0.025 if za < 0 else 0.975
        return min(max(float(sp_stats.norm.cdf(z0 + (z0 + za) / d)), 0.0), 1.0)

    q1, q2 = _q(float(sp_stats.norm.ppf(0.025))), _q(float(sp_stats.norm.ppf(0.975)))
    if q1 > q2:
        q1, q2 = q2, q1
    return {
        "n": n,
        "slope": round(theta_hat, 4),
        "intercept": round(float(reg.intercept), 4),
        "r_squared": round(float(reg.rvalue ** 2), 4),
        "p_value": float(reg.pvalue),
        "ci95_bca": [round(float(np.quantile(boot_vals, q1)), 4), round(float(np.quantile(boot_vals, q2)), 4)],
        "ci95_percentile": [round(p_lo, 4), round(p_hi, 4)],
    }


def analyze_dataset(name: str, report_path: Path, registry: dict[str, dict[str, Any]], *, n_boot: int = 5000) -> dict[str, Any]:
    zoo_report = json.loads(report_path.read_text())
    panel_rows, model_rows = _build_panel_rows(zoo_report, registry)
    non_mae_panel = [r for r in panel_rows if r["group"] != "reconstruction"]
    non_mae_models = [r for r in model_rows if r["group"] != "reconstruction"]

    # 1. VIF audit comparing literal Guide §10.3 predictors (with eval_resolution) vs pruned identifiable set
    full_cols_with_eval_res = [
        "is_label_text", "log10_params", "layer_frac", "patch_size",
        "log10_pretrain_images_m", "log10_epochs", "has_registers", "eval_resolution",
    ]
    pruned_cols = [
        "is_label_text", "log10_params", "layer_frac", "patch_size",
        "log10_pretrain_images_m", "log10_epochs", "has_registers",
    ]
    vif_clean_cols = [
        "is_label_text", "log10_params", "layer_frac", "patch_size",
        "log10_samples_seen_m", "has_registers",
    ]
    pruned_plus_native = pruned_cols + ["native_res"]

    X_with_eval = np.column_stack([[r[c] for r in non_mae_panel] for c in full_cols_with_eval_res])
    X_pruned = np.column_stack([[r[c] for r in non_mae_panel] for c in pruned_cols])
    X_vif_clean = np.column_stack([[r[c] for r in non_mae_panel] for c in vif_clean_cols])
    X_native = np.column_stack([[r[c] for r in non_mae_panel] for c in pruned_plus_native])

    vif_audit = {
        "with_eval_resolution_14x14": C.compute_vif(X_with_eval, full_cols_with_eval_res),
        "pruned_identifiable": C.compute_vif(X_pruned, pruned_cols),
        "vif_lt10_reduced": C.compute_vif(X_vif_clean, vif_clean_cols),
        "with_native_res_sensitivity": C.compute_vif(X_native, pruned_plus_native),
        "collinearity_note": (
            "Under Guide §1.5 matched 14x14 protocol, eval_resolution = 14 * patch_size exactly "
            "(VIF = inf). In the remaining 7-predictor set, log10(pretrain_images_m) (VIF=24.86) and "
            "log10(epochs) (VIF=27.70) are strongly inversely collinear (web-scale pools train for fewer "
            "effective epochs). Replacing that pair with total compute budget log10(samples_seen_m) = "
            "log10(pretrain_images_m * epochs) brings every predictor strictly below VIF = 10."
        ),
    }

    # 2. Multi-layer REML LMM (1 | model_family) + (1 | model_id): full 7-cov + VIF<10 reduced 6-cov
    lmm_results = {}
    lmm_vif_clean = {}
    for ok in OUTCOMES_MULTILAYER:
        lmm_results[ok] = C.fit_multilayer_confound_lmm(
            panel_rows, outcome_key=ok, predictor_cols=pruned_cols, include_recon=False,
        )
        lmm_vif_clean[ok] = C.fit_multilayer_confound_lmm(
            panel_rows, outcome_key=ok, predictor_cols=vif_clean_cols, include_recon=False,
        )

    # 3. Model-level (l*) BCa CIs for SSL vs Label/Text contrasts
    ssl_rows = [r for r in non_mae_models if r["group"] == "SSL"]
    lt_rows = [r for r in non_mae_models if r["group"] == "label+text"]
    bca_contrasts = {}
    for key, label in OUTCOMES_LSTAR:
        a = np.array([r[key] for r in ssl_rows if key in r], dtype=np.float64)
        b = np.array([r[key] for r in lt_rows if key in r], dtype=np.float64)
        bca_contrasts[key] = {
            "label": label,
            "ssl_bca": C.bootstrap_bca_ci(a, n_boot=n_boot, seed=0),
            "label_text_bca": C.bootstrap_bca_ci(b, n_boot=n_boot, seed=1),
            "ssl_minus_label_text": _bca_group_diff(a, b, n_boot=n_boot, seed=2),
        }

    # 4. RALR floor-raiser slope with BCa CI (Delta box-AUC vs clean [CLS]@l* box-AUC, excl. MAE)
    clean_x = np.array([r["clean_box_auc_at_l_star"] for r in non_mae_models], dtype=np.float64)
    delta_y = np.array([r["delta_box_auc_ralr"] for r in non_mae_models], dtype=np.float64)
    floor_raiser = _bca_slope(clean_x, delta_y, n_boot=n_boot, seed=3)

    # 5. Within-scale ImageNet-1K-only sensitivity check (Set A, non-MAE: fixed pretrain_data=IN1k, patch=16, reg=0)
    in1k_panel = [r for r in non_mae_panel if r["set"] == "A"]
    in1k_models = [r for r in non_mae_models if r["set"] == "A"]
    within_in1k: dict[str, Any] = {
        "n_models": len(in1k_models),
        "n_panel_obs": len(in1k_panel),
        "models": [r["model_id"] for r in in1k_models],
    }
    if len(in1k_models) >= 4:
        in1k_cols = ["is_label_text", "log10_params", "layer_frac", "log10_samples_seen_m"]
        in1k_nocomp_cols = ["is_label_text", "log10_params", "layer_frac"]
        X_in1k = np.column_stack([[r[c] for r in in1k_panel] for c in in1k_cols])
        within_in1k["vif_with_compute"] = C.compute_vif(X_in1k, in1k_cols)
        within_in1k["lmm_with_compute"] = {
            ok: C.fit_multilayer_confound_lmm(in1k_panel, outcome_key=ok, predictor_cols=in1k_cols, include_recon=False)
            for ok in ("box_auc_attn", "out_attn_mass_mean", "share_out", "bss_norm")
        }
        within_in1k["lmm_no_compute"] = {
            ok: C.fit_multilayer_confound_lmm(in1k_panel, outcome_key=ok, predictor_cols=in1k_nocomp_cols, include_recon=False)
            for ok in ("box_auc_attn", "out_attn_mass_mean", "share_out", "bss_norm")
        }
        # Exact 800-epoch matched-compute contrast (1.024B samples seen)
        ep800 = [r for r in in1k_panel if abs((10.0 ** r["log10_epochs"]) - 800.0) < 1.0]
        ep800_summary = {"n_rows": len(ep800), "models": sorted(set(r["model_id"] for r in ep800))}
        for ok in ("box_auc_attn", "out_attn_mass_mean", "share_out"):
            ssl_v = np.array([r[ok] for r in ep800 if r["group"] == "SSL"], dtype=np.float64)
            sup_v = np.array([r[ok] for r in ep800 if r["group"] == "label+text"], dtype=np.float64)
            if ssl_v.size and sup_v.size:
                mwu = sp_stats.mannwhitneyu(ssl_v, sup_v, alternative="two-sided")
                ep800_summary[ok] = {
                    "ssl_mean": round(float(ssl_v.mean()), 4),
                    "label_mean": round(float(sup_v.mean()), 4),
                    "diff_label_minus_ssl": round(float(sup_v.mean() - ssl_v.mean()), 4),
                    "mann_whitney_u": float(mwu.statistic),
                    "mann_whitney_p": float(mwu.pvalue),
                }
        within_in1k["exact_800ep_matched_compute"] = ep800_summary

    return {
        "dataset": name,
        "source_json": str(report_path),
        "n_models_total": len(model_rows),
        "n_models_non_mae": len(non_mae_models),
        "n_ssl": len(ssl_rows),
        "n_label_text": len(lt_rows),
        "n_panel_obs_non_mae": len(non_mae_panel),
        "vif_audit": vif_audit,
        "multilayer_lmm": lmm_results,
        "multilayer_lmm_vif_lt10": lmm_vif_clean,
        "within_scale_in1k": within_in1k,
        "lstar_bca_contrasts": bca_contrasts,
        "ralr_floor_raiser_bca": floor_raiser,
    }


def render_markdown(results: dict[str, Any]) -> str:
    lines = ["# Zoo-24 Guide §10.2–§10.3 Statistical Upgrade (VIF, BCa CIs, Multi-Layer REML LMM)\n"]
    for ds_name, ds in results["datasets"].items():
        lines.append(f"## Dataset: `{ds_name}` (`n_models = {ds['n_models_non_mae']}` non-MAE: {ds['n_ssl']} SSL vs {ds['n_label_text']} Label/Text; `{ds['n_panel_obs_non_mae']}` model-layer rows)\n")
        vif_p = ds["vif_audit"]["pruned_identifiable"]
        vif_c = ds["vif_audit"]["vif_lt10_reduced"]
        lines.append(f"**VIF Audit (7-cov Guide set, rank={vif_p['design_rank']}/{vif_p['n_predictors']}, max VIF={vif_p['max_vif']}):**")
        lines.append(", ".join(f"`{k}`={v}" for k, v in vif_p["vif"].items()) + "\n")
        lines.append(f"**VIF-Clean Reduced Set (6-cov with `log10_samples_seen_m`, rank={vif_c['design_rank']}/{vif_c['n_predictors']}, max VIF={vif_c['max_vif']}):**")
        lines.append(", ".join(f"`{k}`={v}" for k, v in vif_c["vif"].items()) + "\n")

        lines.append("### Multi-Layer REML LMM (VIF<10 Reduced Set: `log10_samples_seen_m` + `(1|model_family) + (1|model_id)`)\n")
        lines.append("| Outcome | β(Label/Text vs SSL) | SE | t (df=7) | p_t (family-df) | p_Wald | 95% CI | R²_marg | R²_cond |")
        lines.append("|---|---:|---:|---:|---:|---:|---|---:|---:|")
        for ok, lmm in ds["multilayer_lmm_vif_lt10"].items():
            fe = lmm["fixed_effects"]["is_label_text"]
            vc = lmm["variance_components"]
            lines.append(
                f"| `{ok}` | {fe['beta']:+.4f} | {fe['se']:.4f} | {fe['t_stat']:+.2f} | {fe['p_t_conservative']:.4g} | {fe['p_wald_z']:.4g} | "
                f"[{fe['ci95_t'][0]:+.4f}, {fe['ci95_t'][1]:+.4f}] | {vc['r2_marginal']:.3f} | {vc['r2_conditional']:.3f} |"
            )

        lines.append("\n### Multi-Layer REML LMM (Full 7-Covariate Guide §10.3 Set)\n")
        lines.append("| Outcome | β(Label/Text vs SSL) | SE | t (df=7) | p_t (family-df) | p_Wald | 95% CI | R²_marg | R²_cond |")
        lines.append("|---|---:|---:|---:|---:|---:|---|---:|---:|")
        for ok, lmm in ds["multilayer_lmm"].items():
            fe = lmm["fixed_effects"]["is_label_text"]
            vc = lmm["variance_components"]
            lines.append(
                f"| `{ok}` | {fe['beta']:+.4f} | {fe['se']:.4f} | {fe['t_stat']:+.2f} | {fe['p_t_conservative']:.4g} | {fe['p_wald_z']:.4g} | "
                f"[{fe['ci95_t'][0]:+.4f}, {fe['ci95_t'][1]:+.4f}] | {vc['r2_marginal']:.3f} | {vc['r2_conditional']:.3f} |"
            )

        lines.append("\n### Model-Level (`l*`) BCa 95% CIs (SSL vs Label/Text, B=5,000)\n")
        lines.append("| Metric | SSL Mean [BCa 95% CI] | Label/Text Mean [BCa 95% CI] | Diff (SSL − L/T) [BCa 95% CI] | MWU p |")
        lines.append("|---|---|---|---|---:|")
        for _k, rec in ds["lstar_bca_contrasts"].items():
            sa = rec["ssl_bca"]
            sb = rec["label_text_bca"]
            df = rec["ssl_minus_label_text"]
            lines.append(
                f"| {rec['label']} | {sa['estimate']:.4f} [{sa['ci_bca'][0]:.4f}, {sa['ci_bca'][1]:.4f}] | "
                f"{sb['estimate']:.4f} [{sb['ci_bca'][0]:.4f}, {sb['ci_bca'][1]:.4f}] | "
                f"{df['diff_a_minus_b']:+.4f} [{df['ci95_bca'][0]:+.4f}, {df['ci95_bca'][1]:+.4f}] | {df['mann_whitney_p']:.4g} |"
            )

        fr = ds["ralr_floor_raiser_bca"]
        lines.append(
            f"\n**RALR Floor-Raiser Slope (n={fr['n']} non-MAE):** slope = `{fr['slope']:+.4f}` "
            f"(BCa 95% CI `[{fr['ci95_bca'][0]:+.4f}, {fr['ci95_bca'][1]:+.4f}]`, R² = `{fr['r_squared']:.4f}`, p = `{fr['p_value']:.4g}`)\n"
        )

        ws = ds.get("within_scale_in1k", {})
        if "lmm_with_compute" in ws:
            lines.append(f"\n### Within-Scale ImageNet-1K-Only Check (Set A, non-MAE: n={ws['n_models']} models, {ws['n_panel_obs']} rows, max VIF={ws['vif_with_compute']['max_vif']})\n")
            lines.append("| Outcome | β(Label vs SSL) | SE | t (df=2) | p_t | p_Wald | 95% CI | 800-ep Exact Match (SSL vs Label, MWU p) |")
            lines.append("|---|---:|---:|---:|---:|---:|---|---|")
            ep800 = ws.get("exact_800ep_matched_compute", {})
            for ok, lmm in ws["lmm_with_compute"].items():
                fe = lmm["fixed_effects"]["is_label_text"]
                e = ep800.get(ok)
                ep_str = f"{e['ssl_mean']:.4f} vs {e['label_mean']:.4f} (p={e['mann_whitney_p']:.4g})" if e else "—"
                lines.append(
                    f"| `{ok}` | {fe['beta']:+.4f} | {fe['se']:.4f} | {fe['t_stat']:+.2f} | {fe['p_t_conservative']:.4g} | {fe['p_wald_z']:.4g} | "
                    f"[{fe['ci95_t'][0]:+.4f}, {fe['ci95_t'][1]:+.4f}] | {ep_str} |"
                )
            lines.append("")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run zero-GPU Guide §10.2-10.3 VIF/BCa/LMM stats on Zoo-24 JSONs.")
    ap.add_argument("--in1k_json", default=str(REPO_ROOT.parent / "zoo12_summaries" / "zoo24_core_in1k" / "zoo24_core_report.json"))
    ap.add_argument("--cub_json", default=str(REPO_ROOT.parent / "zoo12_summaries" / "zoo24_core_cub500" / "zoo24_core_report.json"))
    ap.add_argument("--registry", default=str(REPO_ROOT / "configs" / "checkpoints.yaml"))
    ap.add_argument("--out_dir", default=str(REPO_ROOT.parent / "zoo12_summaries" / "zoo24_confound_stats"))
    ap.add_argument("--n_boot", type=int, default=5000)
    args = ap.parse_args(argv)

    registry = _load_registry(Path(args.registry))
    datasets = {}
    for name, p_str in (("imagenet_1k", args.in1k_json), ("cub_500", args.cub_json)):
        p = Path(p_str)
        if p.exists():
            datasets[name] = analyze_dataset(name, p, registry, n_boot=args.n_boot)

    def _sanitize_json(obj):
        if isinstance(obj, float):
            if math.isnan(obj):
                return None
            if math.isinf(obj):
                return "inf" if obj > 0 else "-inf"
            return obj
        if isinstance(obj, dict):
            return {k: _sanitize_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize_json(v) for v in obj]
        return obj

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = _sanitize_json({"n_boot": int(args.n_boot), "datasets": datasets})
    json_path = out_dir / "zoo24_confound_stats.json"
    md_path = out_dir / "zoo24_confound_stats.md"
    json_path.write_text(json.dumps(payload, indent=2, allow_nan=False))
    md_text = render_markdown(payload)
    md_path.write_text(md_text)
    print(md_text)
    print(f"\nSaved -> {json_path}")


if __name__ == "__main__":
    main()
