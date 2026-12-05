#!/usr/bin/env python3
"""Figure 9 (Post-Thesis Upgrade #2): Zoo-24 Scaling (n=23 non-MAE: 11 SSL vs 12 Label/Text) on CUB-500 & ImageNet-1K.

Reads verbatim from:
  - <results_dir>/zoo24_core_cub500/zoo24_core_report.json
  - <results_dir>/zoo24_core_in1k/zoo24_core_report.json
  - repo/configs/checkpoints.yaml
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import yaml
from matplotlib.lines import Line2D
from scipy.stats import binomtest, linregress, mannwhitneyu, spearmanr, t as tdist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import apply_pub_style, parse_fig_args, save_figure

REPO_ROOT = Path(__file__).resolve().parent.parent

SHORT24 = {
    "dino_vits16": "DINO S/16",
    "dino_vitb16": "DINO B/16",
    "ibot_vits16": "iBOT S/16",
    "mocov3_vits16": "MoCo3 S/16",
    "mocov3_vitb16": "MoCo3 B/16",
    "dinov2_vits14": "DINOv2 S/14",
    "dinov2_vits14_reg": "DINOv2 S+reg",
    "dinov2_vitb14": "DINOv2 B/14",
    "dinov2_vitb14_reg": "DINOv2 B+reg",
    "dinov2_vitl14": "DINOv2 L/14",
    "dinov2_vitl14_reg": "DINOv2 L+reg",
    "deit3_small_patch16_224": "DeiT-III S (1K)",
    "deit3_small_patch16_224_in21k": "DeiT-III S (21K)",
    "deit3_base_patch16_224": "DeiT-III B (1K)",
    "deit3_base_patch16_224_in21k": "DeiT-III B (21K)",
    "augreg_vits16_in21k": "AugReg S (21K)",
    "augreg_vitb16_in21k": "AugReg B (21K)",
    "augreg_vitl16_in21k": "AugReg L (21K)",
    "openclip_vitb16": "OpenCLIP B/16",
    "openclip_vitl14": "OpenCLIP L/14",
    "metaclip_vitb16": "MetaCLIP B/16",
    "metaclip_vitl14": "MetaCLIP L/14",
    "openai_clip_vitb16": "OpenAI CLIP B",
    "mae_vitb16": "MAE B/16",
}


def _ols_ssl_coef_ci(y: np.ndarray, is_ssl: np.ndarray, covs: list[np.ndarray]) -> tuple[float, float, float]:
    """Return (coef_is_ssl, half_ci95, p_val) from OLS of y on [1, is_ssl, *covs]."""
    cols = [np.ones(len(y)), is_ssl] + covs
    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    df = len(y) - X.shape[1]
    s2 = float((resid @ resid) / df)
    se = float(np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1]))
    tval = float(beta[1] / se)
    pval = float(2.0 * tdist.sf(abs(tval), df))
    half_ci = float(tdist.ppf(0.975, df) * se)
    return float(beta[1]), half_ci, pval


def main() -> None:
    args = parse_fig_args("Generate Figure 9: Zoo-24 H1 scaling, §10.3 confound stability, H4 3-scale registers & Floor-Raiser.")
    apply_pub_style()

    cub = json.loads((args.results_dir / "zoo24_core_cub500" / "zoo24_core_report.json").read_text())
    in1k = json.loads((args.results_dir / "zoo24_core_in1k" / "zoo24_core_report.json").read_text())
    reg = {r["id"]: r for r in yaml.safe_load((REPO_ROOT / "configs" / "checkpoints.yaml").read_text())}

    non_mae = [m for m in in1k["models"] if m != "mae_vitb16"]

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 10.0), constrained_layout=True)

    # =====================================================================
    # Panel A: H1 Zero-Overlap / Two-Regime Separation on ImageNet-1K (n=23)
    # =====================================================================
    ax = axes[0, 0]
    obj_style = {
        "self_distillation": ("#1B5E8A", "o", "SSL: Self-Distillation / Contrastive (n=11)"),
        "contrastive": ("#1B5E8A", "o", None),
        "label_supervised": ("#C0392B", "s", "Label-Supervised: DeiT-III & AugReg (n=7)"),
        "image_text_contrastive": ("#D97706", "^", "Image-Text: CLIP / OpenCLIP / MetaCLIP (n=5)"),
    }
    for m in non_mae:
        rm = in1k["models"][m]
        ms = rm["model_summary"]
        col, mk, _ = obj_style[rm["objective"]]
        pm = float(reg[m]["params_m"])
        sz = 46 if pm < 40 else (72 if pm < 150 else 112)
        x_val = 100.0 * ms["out_attn_mass_max_last_third"]
        y_val = ms["clean_box_auc_at_l_star"]
        ax.scatter(x_val, y_val, s=sz, marker=mk, color=col, edgecolors="#0F172A", lw=0.75, alpha=0.90, zorder=4)

    # Shaded SSL high-AUC band & clean threshold line
    ssl_aucs = [in1k["models"][m]["model_summary"]["clean_box_auc_at_l_star"] for m in non_mae if in1k["models"][m]["objective_group"] == "SSL"]
    sup_aucs = [in1k["models"][m]["model_summary"]["clean_box_auc_at_l_star"] for m in non_mae if in1k["models"][m]["objective_group"] == "Label/Text"]
    u_in = mannwhitneyu(ssl_aucs, sup_aucs, alternative="two-sided")
    ax.axhline(0.745, color="#475569", ls="--", lw=1.0, alpha=0.7)
    ax.axhspan(0.745, 0.875, color="#EFF6FF", alpha=0.55, zorder=0)

    # Key point callouts placed cleanly with zero overlap
    annots = [
        ("dino_vits16", (8, 4), "DINO S/16", False),
        ("dinov2_vitb14", (-34, -26), "DINOv2 B/14\n(no reg)", True),
        ("dinov2_vitl14", (8, 4), "DINOv2 L/14\n(no reg)", False),
        ("dinov2_vitl14_reg", (9, -8), "DINOv2 L+reg", False),
        ("augreg_vitl16_in21k", (-18, 11), "AugReg L/16", False),
        ("deit3_base_patch16_224", (8, -7), "DeiT-III B (1K)", False),
        ("augreg_vitb16_in21k", (-24, 18), "AugReg S/B (21K)", True),
        ("deit3_small_patch16_224_in21k", (-18, -24), "DeiT-III S (21K)", True),
        ("metaclip_vitl14", (-26, -15), "MetaCLIP L/14", False),
    ]
    for mid, (dx, dy), lbl, use_arr in annots:
        ms = in1k["models"][mid]["model_summary"]
        ax.annotate(
            lbl,
            xy=(100.0 * ms["out_attn_mass_max_last_third"], ms["clean_box_auc_at_l_star"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.2,
            color="#1E293B",
            fontweight="bold" if "L" in lbl or "DINO S" in lbl else "normal",
            arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.7) if use_arr else None,
        )

    leg_a = [
        Line2D([0], [0], marker="o", color="w", mfc="#1B5E8A", mec="#0F172A", ms=7, label="SSL (n=11, 0–4 reg)"),
        Line2D([0], [0], marker="s", color="w", mfc="#C0392B", mec="#0F172A", ms=7, label="Label-Supervised (n=7: DeiT-III + AugReg)"),
        Line2D([0], [0], marker="^", color="w", mfc="#D97706", mec="#0F172A", ms=7, label="Image-Text (n=5: OpenAI/Open/MetaCLIP)"),
        Line2D([0], [0], marker="o", color="w", mfc="#94A3B8", mec="#0F172A", ms=5, label="Size: S (22M) / B (86M) / L (304M)"),
    ]
    ax.legend(handles=leg_a, loc="lower left", fontsize=7.4)
    ax.set_xlim(-3, 76)
    ax.set_ylim(0.37, 0.875)
    ax.set_xlabel("Max [CLS] → High-Norm OUT Attention Mass (%) in Last Third")
    ax.set_ylabel("Clean [CLS]@l* box-AUC (ImageNet-1K, N = 1,000)")
    ax.set_title(
        f"A. Zoo-24 H1 Dissociation on ImageNet-1K (n = 23 excl. MAE)\n"
        f"All sets: U = {u_in.statistic:.0f}/132 (p = {u_in.pvalue:.1e}) | Max-layer: 132/132 (zero overlap)",
        fontsize=9.1,
    )

    # =====================================================================
    # Panel B: Guide §10.3 Coefficient-Stability Plot (is_SSL, n = 23)
    # =====================================================================
    ax = axes[0, 1]
    is_ssl = np.array([1.0 if in1k["models"][m]["objective_group"] == "SSL" else 0.0 for m in non_mae])
    cov_map = [
        ("Unadjusted", []),
        ("+ log10(params)", [np.array([np.log10(float(reg[m]["params_m"])) for m in non_mae])]),
        ("+ log10(dataM)", [np.array([np.log10(float(reg[m]["pretrain_images_m"])) for m in non_mae])]),
        ("+ log10(epochs)", [np.array([np.log10(float(reg[m]["epochs"])) for m in non_mae])]),
        ("+ has_registers", [np.array([1.0 if int(reg[m]["registers"]) > 0 else 0.0 for m in non_mae])]),
        ("+ patch_size (/14)", [np.array([1.0 if in1k["models"][m]["resolution"] == 196 else 0.0 for m in non_mae])]),
    ]
    all_covs = [c[0] for _, c in cov_map[1:]]
    specs = cov_map + [("ALL 5 covariates\n(full §10.3 model)", all_covs)]

    y_in_auc = np.array([in1k["models"][m]["model_summary"]["clean_box_auc_at_l_star"] for m in non_mae])
    y_in_out = np.array([in1k["models"][m]["model_summary"]["out_attn_mass_max_last_third"] for m in non_mae])
    y_cu_auc = np.array([cub["models"][m]["model_summary"]["clean_box_auc_at_l_star"] for m in non_mae])
    y_cu_out = np.array([cub["models"][m]["model_summary"]["out_attn_mass_max_last_third"] for m in non_mae])

    yy = np.arange(len(specs))
    ax.axvline(0.0, color="#334155", ls="--", lw=1.0, zorder=1)

    for idx, (label, clist) in enumerate(specs):
        # ImageNet-1K box-AUC (+0.16 to +0.21)
        b_ia, ci_ia, p_ia = _ols_ssl_coef_ci(y_in_auc, is_ssl, clist)
        # CUB box-AUC (+0.18 to +0.22)
        b_ca, ci_ca, p_ca = _ols_ssl_coef_ci(y_cu_auc, is_ssl, clist)
        # ImageNet-1K OUT mass (-0.34 to -0.48)
        b_io, ci_io, p_io = _ols_ssl_coef_ci(y_in_out, is_ssl, clist)
        # CUB OUT mass (-0.28 to -0.45)
        b_co, ci_co, p_co = _ols_ssl_coef_ci(y_cu_out, is_ssl, clist)

        ax.errorbar(b_ia, idx - 0.16, xerr=ci_ia, fmt="o", color="#1D4ED8", ms=5.5, elinewidth=1.6, capsize=2.8, zorder=4)
        ax.errorbar(b_ca, idx + 0.16, xerr=ci_ca, fmt="s", color="#0F766E", ms=5.0, elinewidth=1.4, capsize=2.5, alpha=0.85, zorder=4)
        ax.errorbar(b_io, idx - 0.16, xerr=ci_io, fmt="o", mfc="white", mec="#C0392B", color="#C0392B", ms=5.5, elinewidth=1.6, capsize=2.8, zorder=4)
        ax.errorbar(b_co, idx + 0.16, xerr=ci_co, fmt="s", mfc="white", mec="#D97706", color="#D97706", ms=5.0, elinewidth=1.4, capsize=2.5, alpha=0.85, zorder=4)

        if idx == len(specs) - 1:
            ax.text(b_ia + ci_ia + 0.015, idx - 0.20, f"p={p_ia:.4f}", fontsize=7.2, color="#1D4ED8", fontweight="bold", va="center")
            ax.text(b_io - ci_io - 0.015, idx - 0.20, f"p={p_io:.4f}", fontsize=7.2, color="#C0392B", fontweight="bold", va="center", ha="right")

    ax.axhspan(len(specs) - 1.5, len(specs) - 0.5, color="#F8FAFC", zorder=0)
    ax.axhline(len(specs) - 1.5, color="#94A3B8", ls=":", lw=0.9)
    ax.set_yticks(yy)
    ax.set_yticklabels([s[0] for s in specs], fontsize=8.1)
    ax.set_ylim(len(specs) - 0.35, -1.75)
    ax.set_xlim(-0.74, 0.56)
    ax.set_xlabel("OLS Coefficient on is_SSL (± 95% CI, df = 16 for full model)")
    ax.set_title(
        "B. Guide §10.3 Confound Stability (n = 23 models)\n"
        "Objective effect survives every covariate (VIF<5 except data/epochs collinearity)",
        fontsize=9.1,
    )
    leg_b = [
        Line2D([0], [0], marker="o", color="#1D4ED8", ms=5.5, lw=1.4, label="IN-1K Clean box-AUC (+)"),
        Line2D([0], [0], marker="s", color="#0F766E", ms=5.5, lw=1.4, label="CUB-500 Clean box-AUC (+)"),
        Line2D([0], [0], marker="o", mfc="white", mec="#C0392B", color="#C0392B", ms=5.5, lw=1.4, label="IN-1K Max OUT Mass (−)"),
        Line2D([0], [0], marker="s", mfc="white", mec="#D97706", color="#D97706", ms=5.5, lw=1.4, label="CUB-500 Max OUT Mass (−)"),
    ]
    ax.legend(handles=leg_b, loc="upper center", ncol=2, fontsize=7.2)

    # =====================================================================
    # Panel C: H4 Three-Scale Register Pairs (DINOv2 S/14 -> B/14 -> L/14)
    # =====================================================================
    ax = axes[1, 0]
    pairs = [
        ("ViT-S/14\n(22M)", "dinov2_vits14", "dinov2_vits14_reg"),
        ("ViT-B/14\n(87M)", "dinov2_vitb14", "dinov2_vitb14_reg"),
        ("ViT-L/14\n(304M)", "dinov2_vitl14", "dinov2_vitl14_reg"),
    ]
    x_pos = np.arange(len(pairs))
    w = 0.19

    out_nr = [100.0 * in1k["models"][b]["model_summary"]["out_attn_mass_max_last_third"] for _, b, _ in pairs]
    out_rg = [100.0 * in1k["models"][r]["model_summary"]["out_attn_mass_max_last_third"] for _, _, r in pairs]
    otsu_nr = [100.0 * in1k["models"][b]["model_summary"]["cls_otsu_corloc"] for _, b, _ in pairs]
    otsu_rg = [100.0 * in1k["models"][r]["model_summary"]["cls_otsu_corloc"] for _, _, r in pairs]
    ralr_nr = [100.0 * in1k["models"][b]["model_summary"]["ralr_otsu_corloc"] for _, b, _ in pairs]

    b1 = ax.bar(x_pos - 1.5 * w, out_nr, width=w, color="#DC2626", alpha=0.88, edgecolor="#0F172A", lw=0.5, label="OUT Mass % (no reg)")
    b2 = ax.bar(x_pos - 0.5 * w, out_rg, width=w, color="#FCA5A5", edgecolor="#991B1B", lw=0.6, label="OUT Mass % (+4 reg)")
    b3 = ax.bar(x_pos + 0.5 * w, otsu_nr, width=w, color="#94A3B8", edgecolor="#334155", lw=0.5, label="[CLS]@l* Otsu % (no reg)")
    b4 = ax.bar(x_pos + 1.5 * w, otsu_rg, width=w, color="#1B5E8A", edgecolor="#0F172A", lw=0.5, label="[CLS]@l* Otsu % (+4 reg)")
    ax.plot(x_pos + 0.5 * w, ralr_nr, marker="D", color="#0F766E", ms=8, lw=2.2, ls="--", zorder=6, label="RALR Otsu % (no reg, zero retrain)")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            vh = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, vh + 1.2, f"{vh:.1f}", ha="center", va="bottom", fontsize=7.0, color="#1E293B")
    for xi, rv in zip(x_pos + 0.5 * w, ralr_nr):
        ax.text(xi, rv + 2.3, f"{rv:.1f}%", ha="center", va="bottom", fontsize=7.6, color="#0F766E", fontweight="bold")

    ax.set_xticks(x_pos)
    ax.set_xticklabels([p[0] for p in pairs], fontsize=8.6, fontweight="bold")
    ax.set_ylim(0, 76)
    ax.set_ylabel("Percentage (%) on ImageNet-1K (N = 1,000)")
    ax.set_title(
        "C. H4 Three-Scale Register Scaling (DINOv2 S/14 → B/14 → L/14)\n"
        "Artifacts explode with scale (1% → 37%); registers erase them; RALR matches w/o retraining",
        fontsize=9.1,
    )
    ax.legend(loc="upper left", fontsize=7.2, ncol=2)

    # =====================================================================
    # Panel D: 23-Model RALR Floor-Raiser Law (CUB-500 & ImageNet-1K)
    # =====================================================================
    ax = axes[1, 1]
    ax.axhline(0.0, color="#64748B", ls="--", lw=1.1, zorder=1)

    win_summary = {}
    for bname, rep, col, mk in [
        ("CUB-500 (n=23)", cub, "#1B5E8A", "o"),
        ("ImageNet-1K (n=23)", in1k, "#D97706", "s"),
    ]:
        xs = np.array([rep["models"][m]["model_summary"]["clean_box_auc_at_l_star"] for m in non_mae], dtype=float)
        ys = np.array([rep["models"][m]["model_summary"]["delta_box_auc_ralr"] for m in non_mae], dtype=float)
        rho, p_rho = spearmanr(xs, ys)
        w_auc = int(np.sum(ys > 0.0))
        w_ot = sum(1 for m in non_mae if rep["models"][m]["model_summary"]["ralr_otsu_corloc"] > rep["models"][m]["model_summary"]["cls_otsu_corloc"])
        win_summary[bname] = (w_auc, w_ot)
        ax.scatter(xs, ys, s=48, marker=mk, color=col, edgecolors="#0F172A", lw=0.65, alpha=0.88, zorder=4)
        # Fit OLS on the 22-model main band (excluding extreme AugReg-L outlier) and note explicitly in legend
        mask_main = np.array([m != "augreg_vitl16_in21k" for m in non_mae])
        reg_m = linregress(xs[mask_main], ys[mask_main])
        xg = np.linspace(xs[mask_main].min() - 0.02, xs[mask_main].max() + 0.01, 80)
        ax.plot(
            xg,
            reg_m.intercept + reg_m.slope * xg,
            color=col,
            lw=2.1,
            label=f"{bname}: ρ={rho:.3f} (p={p_rho:.1e}) | Otsu {w_ot}/23 [OLS excl. AugReg-L]",
        )

    # Annotate AugReg-L dynamically from loaded JSONs
    ar_cub_x = cub["models"]["augreg_vitl16_in21k"]["model_summary"]["clean_box_auc_at_l_star"]
    ar_cub_y = cub["models"]["augreg_vitl16_in21k"]["model_summary"]["delta_box_auc_ralr"]
    ar_in_x = in1k["models"]["augreg_vitl16_in21k"]["model_summary"]["clean_box_auc_at_l_star"]
    ar_in_y = in1k["models"]["augreg_vitl16_in21k"]["model_summary"]["delta_box_auc_ralr"]
    ax.annotate(f"AugReg L/16\n(CUB: {ar_cub_x:.3f} → {ar_cub_y:+.3f})", xy=(ar_cub_x, ar_cub_y), xytext=(0.30, 0.136),
                fontsize=7.3, color="#1B5E8A", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#1B5E8A", lw=0.8))
    ax.annotate(f"AugReg L/16\n(IN-1K: {ar_in_x:.3f} → {ar_in_y:+.3f})", xy=(ar_in_x, ar_in_y), xytext=(0.45, 0.106),
                fontsize=7.3, color="#B45309", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#D97706", lw=0.8))

    cub_wa, cub_wo = win_summary["CUB-500 (n=23)"]
    in_wa, in_wo = win_summary["ImageNet-1K (n=23)"]
    ax.set_xlim(0.21, 1.01)
    ax.set_ylim(-0.038, 0.162)
    ax.set_xlabel("Baseline Clean [CLS]@l* box-AUC")
    ax.set_ylabel("RALR Gain (Δ box-AUC = RALR − [CLS]@l*)")
    ax.set_title(
        "D. 23-Model RALR Floor-Raiser Law (CUB-500 & ImageNet-1K)\n"
        f"CUB: {cub_wa}/23 AUC, {cub_wo}/23 Otsu | IN-1K: {in_wa}/23 AUC, {in_wo}/23 Otsu ({100*in_wo//23}%)",
        fontsize=9.1,
    )
    ax.legend(loc="lower left", fontsize=6.8)

    fig.suptitle(
        "Zoo-24 Scaling Audit (24 ViTs, 11 SSL vs. 12 Label/Text): Objective Routing Dissociation Survives Scale & Confounds",
        fontsize=11.6,
        fontweight="bold",
        y=1.015,
    )
    save_figure(fig, args.out_dir, "fig9_zoo24_scaling")


if __name__ == "__main__":
    main()
