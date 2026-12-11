#!/usr/bin/env python3
"""Figure 7 (Extended Action A2, §6.2): 8-Model Three-Way Causal Taxonomy of Query-Swap Attention Redistribution.

Reads verbatim from:
  - <results_dir>/extended_a2_mass_shift/extended_a2_mass_shift.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import apply_pub_style, parse_fig_args, save_figure


def main() -> None:
    args = parse_fig_args("Generate Figure 7: Extended A2 8-Model 3-Way Causal Taxonomy.")
    apply_pub_style()

    p = args.results_dir / "extended_a2_mass_shift" / "extended_a2_mass_shift.json"
    data = json.loads(p.read_text())["models"]

    order = [
        ("deit3_small_patch16_224", "DeiT-III S (1K)", "label"),
        ("deit3_small_patch16_224_in21k", "DeiT-III S (21K)", "label"),
        ("augreg_vits16_in21k", "AugReg S (21K)", "label"),
        ("augreg_vitb16_in21k", "AugReg B (21K)", "label"),
        ("openai_clip_vitb16", "OpenAI CLIP B", "clip"),
        ("openclip_vitb16", "OpenCLIP B", "clip"),
        ("metaclip_vitb16", "MetaCLIP B", "clip"),
        ("dino_vits16", "DINO S/16 (SSL)", "ssl"),
    ]
    grp_col = {"label": "#C0392B", "clip": "#D97706", "ssl": "#1B5E8A"}
    grp_mk = {"label": "s", "clip": "^", "ssl": "o"}

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.0), constrained_layout=True)

    # --- Panel A: Net Attention Mass Shift (Delta FG vs Delta OUT, 95% CI) across all 8 models ---
    ax = axes[0]
    y = np.arange(len(order))
    h = 0.34
    dfg = np.array([data[m]["groups"]["FG"]["delta_mass_mean"] * 100 for m, _, _ in order])
    dfg_lo = np.array([(data[m]["groups"]["FG"]["delta_mass_mean"] - data[m]["groups"]["FG"]["delta_mass_ci95"][0]) * 100 for m, _, _ in order])
    dfg_hi = np.array([(data[m]["groups"]["FG"]["delta_mass_ci95"][1] - data[m]["groups"]["FG"]["delta_mass_mean"]) * 100 for m, _, _ in order])

    dout = np.array([data[m]["groups"]["OUT"]["delta_mass_mean"] * 100 for m, _, _ in order])
    dout_lo = np.array([(data[m]["groups"]["OUT"]["delta_mass_mean"] - data[m]["groups"]["OUT"]["delta_mass_ci95"][0]) * 100 for m, _, _ in order])
    dout_hi = np.array([(data[m]["groups"]["OUT"]["delta_mass_ci95"][1] - data[m]["groups"]["OUT"]["delta_mass_mean"]) * 100 for m, _, _ in order])

    ax.axvline(0.0, color="#0F172A", lw=0.9)
    ax.axhspan(-0.5, 3.5, color="#FEF2F2", alpha=0.55, zorder=0)
    ax.axhspan(3.5, 6.5, color="#FFFBEB", alpha=0.65, zorder=0)
    ax.axhspan(6.5, 7.5, color="#EFF6FF", alpha=0.65, zorder=0)
    ax.axhline(3.5, color="#94A3B8", ls=":", lw=0.9)
    ax.axhline(6.5, color="#94A3B8", ls=":", lw=0.9)

    ax.barh(y - h / 2, dfg, height=h, color="#0F766E", edgecolor="#0F172A", lw=0.55, label="$\\Delta$FG mass (%)")
    ax.errorbar(dfg, y - h / 2, xerr=[dfg_lo, dfg_hi], fmt="none", ecolor="#0F172A", lw=0.9, capsize=2)
    ax.barh(y + h / 2, dout, height=h, color="#DC2626", edgecolor="#0F172A", lw=0.55, label="$\\Delta$OUT mass (%)")
    ax.errorbar(dout, y + h / 2, xerr=[dout_lo, dout_hi], fmt="none", ecolor="#0F172A", lw=0.9, capsize=2)

    for i in range(len(order)):
        if abs(dfg[i]) >= 1.5:
            ax.text(dfg[i] + (0.6 if dfg[i] >= 0 else -0.6), i - h / 2, f"{dfg[i]:+.1f}%",
                    ha="left" if dfg[i] >= 0 else "right", va="center", fontsize=6.9, fontweight="bold", color="#0F766E")
        if abs(dout[i]) >= 1.5:
            ax.text(dout[i] - 0.6, i + h / 2, f"{dout[i]:+.1f}%",
                    ha="right", va="center", fontsize=6.9, fontweight="bold", color="#991B1B")

    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl, _ in order], fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(-21.5, 22.0)
    ax.set_xlabel("Net [CLS] Attention Mass Shift (S4 − True, %)")
    ax.set_title("A. Exact Mass Shift ($\\Delta$FG + $\\Delta$BG + $\\Delta$OUT = 0)")
    ax.legend(loc="lower right", fontsize=7.3)

    # --- Panel B: 3-Way Causal Taxonomy Scatter (Baseline OUT% vs I1-S4 Delta box-AUC) ---
    ax = axes[1]
    ax.axhline(0.0, color="#64748B", ls="--", lw=1.0, zorder=1)
    offsets = {
        "deit3_small_patch16_224": (6, 4),
        "deit3_small_patch16_224_in21k": (-12, -14),
        "augreg_vits16_in21k": (6, -5),
        "augreg_vitb16_in21k": (-48, 8),
        "openai_clip_vitb16": (-52, 8),
        "openclip_vitb16": (-12, 9),
        "metaclip_vitb16": (-46, -14),
        "dino_vits16": (7, -6),
    }
    for m, lbl, grp in order:
        out_base = data[m]["groups"]["OUT"]["true_mass_mean"] * 100.0
        d_auc = data[m]["box_auc_check"]["delta_box_auc"] * 100.0
        ci_lo = (data[m]["box_auc_check"]["delta_box_auc"] - data[m]["box_auc_check"]["delta_box_auc_ci95"][0]) * 100.0
        ci_hi = (data[m]["box_auc_check"]["delta_box_auc_ci95"][1] - data[m]["box_auc_check"]["delta_box_auc"]) * 100.0
        ax.errorbar(out_base, d_auc, yerr=[[ci_lo], [ci_hi]], fmt=grp_mk[grp], color=grp_col[grp],
                    ms=7.5, mec="#0F172A", mew=0.7, elinewidth=1.1, capsize=2.5, zorder=5)
        dx, dy = offsets[m]
        ax.annotate(lbl.replace(" (SSL)", ""), (out_base, d_auc), textcoords="offset points",
                    xytext=(dx, dy), fontsize=7.2, color="#1E293B",
                    fontweight="bold" if grp == "label" else "normal")

    ax.text(1.0, 5.85, "1. Query-Locked OUT\n(4/4 Label-Supervised:\n+2.6 to +5.4 pt)", fontsize=7.2, color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.28", fc="#FEF2F2", ec="#FCA5A5", lw=0.8), va="top")
    ax.text(30, -1.05, "2. Key-Locked OUT\n(3/3 CLIP: 29–52% OUT,\nbut flat $\\Delta$AUC $\\approx 0$)", fontsize=7.2, color="#92400E",
            bbox=dict(boxstyle="round,pad=0.28", fc="#FFFBEB", ec="#FCD34D", lw=0.8), va="top")
    ax.text(1.5, 1.55, "3. Clean Keys\n(DINO SSL)", fontsize=7.2, color="#1E3A8A",
            bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec="#93C5FD", lw=0.8), va="top")

    ax.set_xlim(-2, 60)
    ax.set_ylim(-2.4, 6.2)
    ax.set_xlabel("Baseline [CLS] → OUT Attention Mass at l = 11 (%)")
    ax.set_ylabel("I1-S4 Localization Shift ($\\Delta$box-AUC, pt)")
    ax.set_title("B. Three-Way Causal Taxonomy of Shortcut Locks")
    leg_b = [
        Line2D([0], [0], marker="s", color="w", mfc="#C0392B", mec="#0F172A", ms=6.5, label="Label-Supervised (4/4)"),
        Line2D([0], [0], marker="^", color="w", mfc="#D97706", mec="#0F172A", ms=6.5, label="Image-Text CLIP (3/3)"),
        Line2D([0], [0], marker="o", color="w", mfc="#1B5E8A", mec="#0F172A", ms=6.5, label="SSL Control (DINO)"),
    ]
    ax.legend(handles=leg_b, loc="lower left", fontsize=7.0)

    # --- Panel C: Source of Lost Mass (OUT + BG_high_c vs FG) ---
    ax = axes[2]
    lost_bho = np.array([data[m]["shortcut_loss_test"]["frac_of_lost_mass_on_BG_high_c_or_OUT"]["mean"] * 100 for m, _, _ in order])
    lost_fg = np.array([data[m]["shortcut_loss_test"]["frac_of_lost_mass_on_FG"]["mean"] * 100 for m, _, _ in order])

    ax.barh(y - h / 2, lost_bho, height=h, color="#DC2626", edgecolor="#0F172A", lw=0.55, label="Lost from OUT + BG$_{\\mathrm{high\\_c}}$")
    ax.barh(y + h / 2, lost_fg, height=h, color="#1B5E8A", edgecolor="#0F172A", lw=0.55, label="Lost from FG (Object)")
    ax.axhline(3.5, color="#94A3B8", ls=":", lw=0.9)
    ax.axhline(6.5, color="#94A3B8", ls=":", lw=0.9)

    for i in range(len(order)):
        ax.text(lost_bho[i] + 1.0, i - h / 2, f"{lost_bho[i]:.1f}%", va="center", fontsize=6.9, fontweight="bold", color="#991B1B")
        ax.text(lost_fg[i] + 1.0, i + h / 2, f"{lost_fg[i]:.1f}%", va="center", fontsize=6.9, color="#1B5E8A")

    ax.set_yticks(y)
    ax.set_yticklabels(["" for _ in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 104)
    ax.set_xlabel("Share of Negative Shift max($-\\Delta a$, 0) (%)")
    ax.set_title("C. Source of Lost Attention Mass")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.36), fontsize=7.0)

    fig.suptitle(
        "Extended Causal Mechanism A2 Across 8 ViTs (ImageNet-1K, N = 1,000, 5 Seeds, l = 11, Mass Conservation Err < 9e-8)",
        fontsize=10.8, fontweight="bold", y=1.03,
    )
    save_figure(fig, args.out_dir, "fig7_deit3_i1_s4_mechanism")


if __name__ == "__main__":
    main()
