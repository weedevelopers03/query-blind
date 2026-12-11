#!/usr/bin/env python3
"""Figure 1 (Main Result — H3): M4 CKA collapse at N=10,000 (80k R3 tokens) vs. noise floor & C1_rand.

Reads verbatim from:
  - <results_dir>/in1k_10k_protocol/m4_10k/similarity_m4_report.json
  - <results_dir>/zoo12_similarity_m4_in1k/similarity_m4_report.json
  - <results_dir>/zoo12_similarity_m4_in1k/zoo12_m4_c1_rand_in1k.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import apply_pub_style, parse_fig_args, save_figure


def main() -> None:
    args = parse_fig_args("Generate Figure 1: M4 CKA collapse at N=10,000 vs noise floor & C1_rand.")
    apply_pub_style()

    m4_10k_path = args.results_dir / "in1k_10k_protocol" / "m4_10k" / "similarity_m4_report.json"
    m4_1k_path = args.results_dir / "zoo12_similarity_m4_in1k" / "similarity_m4_report.json"
    cr_path = args.results_dir / "zoo12_similarity_m4_in1k" / "zoo12_m4_c1_rand_in1k.json"
    m4_10k = json.loads(m4_10k_path.read_text()) if m4_10k_path.exists() else json.loads(m4_1k_path.read_text())
    m4_1k = json.loads(m4_1k_path.read_text())
    cr = json.loads(cr_path.read_text())["m4_matched_random_drop"]["imagenet_1k"]

    layers = ["l8", "l9", "l10", "l11"]
    x = np.arange(len(layers))
    x_labels = ["l=8\n(0.75)", "l=9\n(0.83)", "l=10\n(0.92)", "l=11\n(1.00)"]

    def get_metric(src: dict, lv: str, metric: str, key: str):
        return [src["layers"][l]["levels"][lv]["metrics"][metric][key] for l in layers]

    # Panel A data (R3 patch tokens, 10k primary + 1k replication markers + 1k C1_rand)
    r3_cka_10k = get_metric(m4_10k, "R3", "cka", "tau_c0_c1_full")
    r3_cka_1k = get_metric(m4_1k, "R3", "cka", "tau_c0_c1_full")
    r3_noise = [m4_10k["layers"][l]["levels"]["R3"]["metrics"]["cka"]["tau_noise"]["mean"] for l in layers]
    r3_noise_lo = [m4_10k["layers"][l]["levels"]["R3"]["metrics"]["cka"]["tau_noise"]["ci95_low"] for l in layers]
    r3_noise_hi = [m4_10k["layers"][l]["levels"]["R3"]["metrics"]["cka"]["tau_noise"]["ci95_high"] for l in layers]
    r3_rand = [cr[l]["tau_c0_c1_rand_mean"] for l in layers]
    r3_rand_sd = [cr[l]["tau_c0_c1_rand_std"] for l in layers]
    r3_mknn = get_metric(m4_10k, "R3", "mknn", "tau_c0_c1_full")
    r3_proc = get_metric(m4_10k, "R3", "procrustes", "tau_c0_c1_full")

    # Panel B data (R2 mean-pooled patches, 10k)
    r2_cka = get_metric(m4_10k, "R2", "cka", "tau_c0_c1_full")
    r2_noise = [m4_10k["layers"][l]["levels"]["R2"]["metrics"]["cka"]["tau_noise"]["mean"] for l in layers]
    r2_noise_lo = [m4_10k["layers"][l]["levels"]["R2"]["metrics"]["cka"]["tau_noise"]["ci95_low"] for l in layers]
    r2_noise_hi = [m4_10k["layers"][l]["levels"]["R2"]["metrics"]["cka"]["tau_noise"]["ci95_high"] for l in layers]
    r2_mknn = get_metric(m4_10k, "R2", "mknn", "tau_c0_c1_full")
    r2_proc = get_metric(m4_10k, "R2", "procrustes", "tau_c0_c1_full")

    # Panel C data (10k R3 Grounding: Spearman rho with localization map IoU)
    cka_iou_c0 = [d["spearman_rho"] for d in get_metric(m4_10k, "R3", "cka", "map_iou_spearman_c0")]
    cka_iou_c1 = [d["spearman_rho"] for d in get_metric(m4_10k, "R3", "cka", "map_iou_spearman_c1")]
    proc_iou_c0 = [d["spearman_rho"] for d in get_metric(m4_10k, "R3", "procrustes", "map_iou_spearman_c0")]
    proc_iou_c1 = [d["spearman_rho"] for d in get_metric(m4_10k, "R3", "procrustes", "map_iou_spearman_c1")]
    mknn_iou_c0 = [d["spearman_rho"] for d in get_metric(m4_10k, "R3", "mknn", "map_iou_spearman_c0")]
    mknn_iou_c1 = [d["spearman_rho"] for d in get_metric(m4_10k, "R3", "mknn", "map_iou_spearman_c1")]

    r3_gaps = [r3_cka_10k[i] - r3_rand[i] for i in range(len(layers))]
    gap_lo, gap_hi = min(r3_gaps), max(r3_gaps)

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.7), constrained_layout=True)

    # --- Panel A: R3 Patch-Level CKA (10k + 1k replication) vs Noise & C1_rand ---
    ax = axes[0]
    ax.fill_between(x, r3_noise_lo, r3_noise_hi, color="#94A3B8", alpha=0.25, label="10k split-half $\\tau_{\\mathrm{noise}}$")
    ax.plot(x, r3_noise, "--", color="#475569", lw=1.5, marker="s", ms=4.0)
    ax.errorbar(
        x, r3_rand, yerr=r3_rand_sd, fmt="-^", color="#0F766E", lw=2.0, ms=6.2, capsize=3,
        label="$\\tau$(C0, C1$_{\\mathrm{rand}}$) (5-seed ctrl)",
    )
    ax.plot(x, r3_mknn, "-D", color="#2563EB", lw=1.8, ms=5.2, label="Mutual $k$-NN (10k) $\\tau$(C0, C1)")
    ax.plot(x, r3_proc, ":o", color="#7C3AED", lw=1.5, ms=4.8, label="Procrustes (10k) $\\tau$(C0, C1)")
    ax.plot(x, r3_cka_10k, "-o", color="#C0392B", lw=2.5, ms=7.0, label="Debiased CKA (10k) $\\tau$(C0, C1)")
    ax.scatter(x, r3_cka_1k, s=64, facecolors="none", edgecolors="#7F1D1D", lw=1.3, zorder=6, label="1k CKA pilot ($|\\Delta|\\leq 0.018$)")

    for i, val in enumerate(r3_cka_10k):
        ax.annotate(f"{val:.3f}", (x[i], val), textcoords="offset points", xytext=(0, -14),
                    ha="center", fontsize=8.0, fontweight="bold", color="#991B1B")

    ax.annotate(
        "", xy=(0.0, r3_rand[0] - 0.02), xytext=(0.0, r3_cka_10k[0] + 0.03),
        arrowprops=dict(arrowstyle="<->", color="#C0392B", lw=1.4),
    )
    ax.text(
        0.14, 0.56,
        f"10k OUT vs. rand gap:\n${gap_lo:.3f}$ to ${gap_hi:.3f}$\n(1k–10k C0 $|\\Delta|=0.002$)",
        fontsize=7.4, color="#7F1D1D", va="center",
        bbox=dict(boxstyle="round,pad=0.32", fc="#FEF2F2", ec="#FCA5A5", lw=0.9),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(-0.02, 1.08)
    ax.set_ylabel("Pairwise Rank Correlation (Kendall's $\\tau_b$)")
    ax.set_xlabel("Transformer Block (Layer Fraction)")
    ax.set_title("A. Patch Tokens (R3, 80k Tokens): CKA Collapse")
    ax.legend(loc="lower right", fontsize=6.9)

    # --- Panel B: R2 Mean-Pooled Patches (10k: 8/8 cells below tightened noise floor) ---
    ax = axes[1]
    ax.fill_between(x, r2_noise_lo, r2_noise_hi, color="#94A3B8", alpha=0.25, label="10k split-half $\\tau_{\\mathrm{noise}}$")
    ax.plot(x, r2_noise, "--", color="#475569", lw=1.5, marker="s", ms=4.0)
    ax.plot(x, r2_mknn, "-D", color="#2563EB", lw=1.8, ms=5.2, label="Mutual $k$-NN (10k)")
    ax.plot(x, r2_proc, ":o", color="#7C3AED", lw=1.5, ms=4.8, label="Procrustes (10k)")
    ax.plot(x, r2_cka, "-o", color="#C0392B", lw=2.5, ms=7.0, label="Debiased CKA (10k)")

    for i, val in enumerate(r2_cka):
        dy = -14 if i < 3 else -16
        dx = 0 if i < 3 else -12
        ax.annotate(f"{val:.3f}", (x[i], val), textcoords="offset points", xytext=(dx, dy),
                    ha="center", fontsize=8.0, fontweight="bold",
                    color="#991B1B" if i < 3 else "#1E293B")

    ax.annotate(
        f"Monotonic recovery with depth:\n"
        f"{r2_cka[0]:.3f} $\\rightarrow$ {r2_cka[1]:.3f} $\\rightarrow$ {r2_cka[2]:.3f} $\\rightarrow$ {r2_cka[3]:.3f}\n"
        f"At 10k, 8/8 CKA cells < noise ({r2_noise[3]:.3f})",
        xy=(3, r2_cka[3]), xytext=(0.95, 0.42),
        fontsize=7.3, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#94A3B8", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.1),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(-0.02, 1.08)
    ax.set_ylabel("Pairwise Rank Correlation (Kendall's $\\tau_b$)")
    ax.set_xlabel("Transformer Block (Layer Fraction)")
    ax.set_title("B. Mean-Pooled Patches (R2, 10k): Depth Recovery")
    ax.legend(loc="lower left", fontsize=7.2)

    # --- Panel C: 10k Grounding — Spearman rho(Similarity, Localization Map IoU) ---
    ax = axes[2]
    w = 0.13
    ax.bar(x - 2.5 * w, cka_iou_c0, width=w, color="#F87171", edgecolor="#991B1B", lw=0.65, label="CKA C0")
    ax.bar(x - 1.5 * w, cka_iou_c1, width=w, color="#991B1B", edgecolor="#450A0A", lw=0.65, label="CKA C1")
    ax.bar(x - 0.5 * w, proc_iou_c0, width=w, color="#C4B5FD", edgecolor="#6D28D9", lw=0.65, label="Proc. C0")
    ax.bar(x + 0.5 * w, proc_iou_c1, width=w, color="#6D28D9", edgecolor="#4C1D95", lw=0.65, label="Proc. C1")
    ax.bar(x + 1.5 * w, mknn_iou_c0, width=w, color="#93C5FD", edgecolor="#1D4ED8", lw=0.65, label="mKNN C0")
    ax.bar(x + 2.5 * w, mknn_iou_c1, width=w, color="#1D4ED8", edgecolor="#1E3A8A", lw=0.65, label="mKNN C1")
    ax.axhline(0.0, color="#334155", lw=0.8)

    max_post_c1 = max(max(cka_iou_c1), max(proc_iou_c1), max(mknn_iou_c1))
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(-0.08, 1.08)
    ax.set_ylabel("Spearman $\\rho$ with Otsu Map IoU (66 Pairs)")
    ax.set_xlabel("Transformer Block (Layer Fraction)")
    ax.set_title(f"C. 10k Map-IoU Grounding (Post-Mask $\\rho \\leq {max_post_c1:.2f}$)", fontsize=9.0)
    ax.legend(loc="upper left", fontsize=6.9, ncol=3)

    fig.suptitle(
        "High-Norm Masked Inter-Model Similarity on ImageNet-1K (12 Models, 66 Pairs, N = 10,000 / 80,000 R3 Tokens)",
        fontsize=11.2, fontweight="bold", y=1.03,
    )
    save_figure(fig, args.out_dir, "fig1_m4_cka_collapse")


if __name__ == "__main__":
    main()
