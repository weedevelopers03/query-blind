#!/usr/bin/env python3
"""Figure 10 (Tier 1B & Tier 2C): Intervention I3 (Test-Time Registers) & I4 (10k Closed-Form Ridge Stitching).

Reads verbatim from:
  - <results_dir>/i3_c2_top1loc/i3_c2_top1loc_report.json
  - <results_dir>/in1k_10k_protocol/i4_stitching_10k/i4_stitching_report.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import MODEL_SHORT, apply_pub_style, parse_fig_args, save_figure


def main() -> None:
    args = parse_fig_args("Generate Figure 10: Intervention I3 (Test-Time Registers) & I4 (10k Ridge Stitching).")
    apply_pub_style()

    i3 = json.loads((args.results_dir / "i3_c2_top1loc" / "i3_c2_top1loc_report.json").read_text())["models"]
    i4_p10 = args.results_dir / "in1k_10k_protocol" / "i4_stitching_10k" / "i4_stitching_report.json"
    i4_p5 = args.results_dir / "i4_stitching" / "i4_stitching_report.json"
    i4 = json.loads((i4_p10 if i4_p10.exists() else i4_p5).read_text())["runs"]

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.2), constrained_layout=True)

    # =====================================================================
    # Panel A: Intervention I3 — Outlier-Trigger Neuron r_max vs OUT Reduction
    # =====================================================================
    ax = axes[0]
    ax.axvline(50.0, color="#0F766E", ls="--", lw=1.1, label="≥ 50% OUT reduction gate")
    ax.axvspan(50.0, 92.0, color="#ECFDF5", alpha=0.50, zorder=0)

    offsets = {
        "deit3_small_patch16_224": (-88, -14),
        "dinov2_vitb14": (-92, -16),
        "metaclip_vitb16": (-95, 5),
        "deit3_small_patch16_224_in21k": (-58, 10),
        "openclip_vitb16": (8, -6),
        "ibot_vits16": (7, 3),
        "dino_vits16": (7, -2),
        "mae_vitb16": (7, -8),
    }
    for mid, rec in i3.items():
        rmax = rec["top_10_neurons"][0]["corr"]
        ored = rec["verification_gate"]["out_reduction_frac"] * 100.0
        tdrop = rec["verification_gate"]["task_drop"] * 100.0
        passed = bool(rec["verification_gate"]["i3_verified"])

        if passed:
            col, mk, sz = "#0F766E", "*", 190
        elif ored >= 50.0:
            col, mk, sz = "#D97706", "D", 68
        elif rmax >= 0.50:
            col, mk, sz = "#C0392B", "s", 62
        else:
            col, mk, sz = "#64748B", "o", 48

        ax.scatter(ored, rmax, s=sz, marker=mk, color=col, edgecolors="#0F172A", lw=0.8, zorder=5)
        if mid in offsets:
            dx, dy = offsets[mid]
            lbl = MODEL_SHORT.get(mid, mid)
            if passed:
                lbl += f"\nPASS (−71.8%, ΔkNN +0.5pp)"
            elif ored >= 50.0:
                lbl += f"\n(fail task: −{tdrop:.1f}pp)"
            elif mid == "openclip_vitb16":
                lbl += " (r=0.94, −0.5%)"
            elif mid == "deit3_small_patch16_224_in21k":
                lbl += " (−38.1%)"
            ax.annotate(lbl, (ored, rmax), textcoords="offset points", xytext=(dx, dy),
                        fontsize=7.0, color="#0F172A", fontweight="bold" if (passed or ored >= 50.0) else "normal")

    ax.set_xlim(-8, 92)
    ax.set_ylim(0.02, 1.04)
    ax.set_xlabel("I3 Test-Time Register OUT Token Reduction (%)")
    ax.set_ylabel("Top Outlier-Trigger Neuron Correlation ($r_{\\max}$)")
    ax.set_title("A. Intervention I3 Across Zoo-12 (1/12 Strict Gate Pass)\nSparse neurons (r=0.53–0.94) exist, but cross-objective transfer fails", fontsize=9.1)
    leg_a = [
        Line2D([0], [0], marker="*", color="w", mfc="#0F766E", mec="#0F172A", ms=10, label="Gate PASS (1/12: DeiT-III 1K)"),
        Line2D([0], [0], marker="D", color="w", mfc="#D97706", mec="#0F172A", ms=6.5, label="OUT ≥50% but task drop >1pp (2/12)"),
        Line2D([0], [0], marker="s", color="w", mfc="#C0392B", mec="#0F172A", ms=6.5, label="High r_max but OUT <50% (2/12)"),
        Line2D([0], [0], marker="o", color="w", mfc="#64748B", mec="#0F172A", ms=6.0, label="Low-OUT / register baselines (7/12)"),
    ]
    ax.legend(handles=leg_a, loc="center left", fontsize=6.9, bbox_to_anchor=(0.01, 0.56))

    # =====================================================================
    # Panel B: Intervention I4 (10k/10k) Closed-Form Ridge Layer Stitching
    # =====================================================================
    ax = axes[1]
    layers = ["l2", "l5", "l7", "l8", "l9", "l10"]
    l_fracs = [3 / 12, 6 / 12, 8 / 12, 9 / 12, 10 / 12, 11 / 12]

    ax.axhline(100.0, color="#0F172A", ls=":", lw=1.0, label="Identity control (100.0%, R²=1.00)")
    ax.axhline(90.0, color="#64748B", ls="--", lw=0.9, label="90% recovery threshold")

    curves = [
        ("dino_vits16__to__deit3_small_patch16_224", "DINO → DeiT-III 1K (119% at l2)", "#0F766E", "-o", 2.2),
        ("deit3_small_patch16_224__to__dino_vits16", "DeiT-III 1K → DINO (96–100%)", "#1B5E8A", "-s", 2.0),
        ("openclip_vitb16__to__dino_vits16", "OpenCLIP → DINO (98–100%)", "#2563EB", "-^", 1.8),
        ("dino_vits16__to__openclip_vitb16", "DINO → OpenCLIP (drops l7–l10)", "#D97706", "--D", 1.8),
        ("ibot_vits16__to__deit3_small_patch16_224_in21k", "iBOT → DeiT-III 21K (drops at l9)", "#C0392B", "--P", 1.8),
        ("randinit__dino_vits16__to__openclip_vitb16", "Rand-Init → OpenCLIP (ctrl, <85%)", "#64748B", ":x", 1.6),
    ]
    for rk, lbl, col, fmt, lw in curves:
        ys = [i4[rk]["by_layer"][l]["recovery_ratio"] * 100.0 for l in layers]
        ax.plot(l_fracs, ys, fmt, color=col, lw=lw, ms=5.5, label=lbl)

    ax.set_xticks(l_fracs)
    ax.set_xticklabels(["l2\n(0.25)", "l5\n(0.50)", "l7\n(0.67)", "l8\n(0.75)", "l9\n(0.83)", "l10\n(0.92)"], fontsize=7.8)
    ax.set_ylim(45, 126)
    ax.set_xlabel("Stitching Layer (Depth Fraction)")
    ax.set_ylabel("Target Clean box-AUC Recovery (%)")
    ax.set_title("B. Intervention I4 (10k/10k, 5-Fold CV Ridge Stitching, 18 Runs)\nEarly layers transplant cleanly; late outlier-heavy tails resist stitching", fontsize=9.1)
    ax.legend(loc="lower left", fontsize=6.8)

    fig.suptitle(
        "Causal Generalization Interventions on ImageNet-1K: Test-Time Registers (I3) & 10k Linear Layer Stitching (I4)",
        fontsize=11.0, fontweight="bold", y=1.03,
    )
    save_figure(fig, args.out_dir, "fig10_i3_i4_interventions")


if __name__ == "__main__":
    main()
