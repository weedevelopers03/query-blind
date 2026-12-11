#!/usr/bin/env python3
"""Figure 8: Three-Benchmark Discovery Audit (VOC07 5,011 + VOC12 11,540 + COCO20k 19,817) & 6-Benchmark Floor-Raiser.

Reads verbatim from:
  - <results_dir>/voc07_discovery/voc07_discovery_report.json
  - <results_dir>/voc12_discovery/voc12_discovery_report.json
  - <results_dir>/coco20k_discovery/coco20k_discovery_report.json
  - <results_dir>/zoo12_ralr_cub_full5794/ralr_cub_full5794_report.json
  - <results_dir>/zoo12_ralr_in1k/ralr_report.json
  - <results_dir>/zoo12_ralr_openimages30k/ralr_openimages30k_report.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import MODEL_SHORT, ZOO12_ORDER, apply_pub_style, parse_fig_args, save_figure


def main() -> None:
    args = parse_fig_args("Generate Figure 8: VOC07/VOC12/COCO20k Discovery Audit & 6-Benchmark Floor-Raiser.")
    apply_pub_style()

    voc07 = json.loads((args.results_dir / "voc07_discovery" / "voc07_discovery_report.json").read_text())
    voc12 = json.loads((args.results_dir / "voc12_discovery" / "voc12_discovery_report.json").read_text())
    coco = json.loads((args.results_dir / "coco20k_discovery" / "coco20k_discovery_report.json").read_text())
    cub = json.loads((args.results_dir / "zoo12_ralr_cub_full5794" / "ralr_cub_full5794_report.json").read_text())
    in1k = json.loads((args.results_dir / "zoo12_ralr_in1k" / "ralr_report.json").read_text())
    oi = json.loads((args.results_dir / "zoo12_ralr_openimages30k" / "ralr_openimages30k_report.json").read_text())

    non_mae = [m for m in ZOO12_ORDER if m != "mae_vitb16"]
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.8), constrained_layout=True)

    # =====================================================================
    # Panel A: 6/6 Official DINO S/16 Literature Anchor Replication
    # =====================================================================
    ax = axes[0, 0]
    anchors = [
        ("VOC07\nLOST", voc07["models"]["dino_vits16"]["track1_native_res"]["lost_native"]["corloc_05_pct"], 61.9),
        ("VOC07\nTokenCut", voc07["models"]["dino_vits16"]["track1_native_res"]["tokencut_native"]["corloc_05_pct"], 68.8),
        ("VOC12\nLOST", voc12["models"]["dino_vits16"]["track1_native_res"]["lost_native"]["corloc_05_pct"], 64.0),
        ("VOC12\nTokenCut", voc12["models"]["dino_vits16"]["track1_native_res"]["tokencut_native"]["corloc_05_pct"], 72.1),
        ("COCO20k\nLOST", coco["models"]["dino_vits16"]["track1_native_res"]["lost_native"]["corloc_05_pct"], 50.7),
        ("COCO20k\nTokenCut", coco["models"]["dino_vits16"]["track1_native_res"]["tokencut_native"]["corloc_05_pct"], 58.8),
    ]
    xa = np.arange(len(anchors))
    wa = 0.34
    ours_a = [a[1] for a in anchors]
    pubs_a = [a[2] for a in anchors]
    ax.bar(xa - wa / 2, pubs_a, width=wa, color="#94A3B8", edgecolor="#334155", lw=0.6, label="Published ref (BMVC '21 / CVPR '22)")
    ax.bar(xa + wa / 2, ours_a, width=wa, color="#1B5E8A", edgecolor="#0F172A", lw=0.6, label="Our Track-1 native-res reproduction")
    for i, (lbl, ov, pv) in enumerate(anchors):
        ax.text(i + wa / 2, ov + 1.0, f"{ov:.2f}\n({ov - pv:+.2f})", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F172A")
    ax.set_xticks(xa)
    ax.set_xticklabels([a[0] for a in anchors], fontsize=8.0)
    ax.set_ylim(0, 84)
    ax.set_ylabel("DINO S/16 CorLoc@0.5 (%)")
    ax.set_title("A. 6/6 Official DINO S/16 Anchors Verified Within 0.04–0.35 pp\n(VOC07 5k, VOC12 11.5k, COCO20k 19.8k — zero box tuning)", fontsize=9.0)
    ax.legend(loc="lower right", fontsize=7.5)

    # =====================================================================
    # Panel B: Cross-Benchmark Mean CorLoc (n=11 excl. MAE) across 3 Datasets
    # =====================================================================
    ax = axes[0, 1]
    ds_list = [("VOC07\n(N=5,011)", voc07), ("VOC12\n(N=11,540)", voc12), ("COCO20k\n(N=19,817)", coco)]
    xb = np.arange(len(ds_list))
    wb = 0.19
    m_lost = [np.mean([d["models"][m]["track1_native_res"]["lost_native"]["corloc_05_pct"] for m in non_mae]) for _, d in ds_list]
    m_tcut = [np.mean([d["models"][m]["track1_native_res"]["tokencut_native"]["corloc_05_pct"] for m in non_mae]) for _, d in ds_list]
    m_cls = [np.mean([d["models"][m]["track2_grid14"]["continuous_methods"]["cls_l_star"]["corloc_otsu"]["mean"] * 100 for m in non_mae]) for _, d in ds_list]
    m_ralr = [np.mean([d["models"][m]["track2_grid14"]["continuous_methods"]["ralr_adaptive"]["corloc_otsu"]["mean"] * 100 for m in non_mae]) for _, d in ds_list]

    for off, vals, col, lbl in [
        (-1.5 * wb, m_lost, "#64748B", "Native LOST (official)"),
        (-0.5 * wb, m_tcut, "#D97706", "Native TokenCut (official)"),
        (0.5 * wb, m_cls, "#94A3B8", "[CLS]@l* Otsu (14×14)"),
        (1.5 * wb, m_ralr, "#0F766E", "RALR Otsu (14×14, zero tuning)"),
    ]:
        bars = ax.bar(xb + off, vals, width=wb, color=col, edgecolor="#0F172A", lw=0.55, label=lbl)
        for bar in bars:
            vh = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, vh + 0.9, f"{vh:.1f}", ha="center", va="bottom",
                    fontsize=7.3, fontweight="bold" if col == "#0F766E" else "normal", color="#0F172A")

    ax.set_xticks(xb)
    ax.set_xticklabels([n for n, _ in ds_list], fontsize=8.4, fontweight="bold")
    ax.set_ylim(0, 66)
    ax.set_ylabel("Mean CorLoc@0.5 (%) Across n = 11 Non-MAE ViTs")
    ax.set_title("B. Discovery Means Across 36,368 Images (n = 11 excl. MAE)\nRALR beats LOST & TokenCut on 9/11 models on all 3 benchmarks", fontsize=9.0)
    ax.legend(loc="upper right", fontsize=7.4)

    # =====================================================================
    # Panel C: Honest COCO20k Per-Model Otsu Trade-Off (Sink Rescue vs Clean SSL)
    # =====================================================================
    ax = axes[1, 0]
    y_c = np.arange(len(non_mae))
    coco_cls = np.array([coco["models"][m]["track2_grid14"]["continuous_methods"]["cls_l_star"]["corloc_otsu"]["mean"] * 100 for m in non_mae])
    coco_ralr = np.array([coco["models"][m]["track2_grid14"]["continuous_methods"]["ralr_adaptive"]["corloc_otsu"]["mean"] * 100 for m in non_mae])
    coco_delta = coco_ralr - coco_cls
    colors_c = ["#0F766E" if d > 0 else "#DC2626" for d in coco_delta]

    ax.axvline(0.0, color="#0F172A", lw=0.9)
    ax.barh(y_c, coco_delta, height=0.62, color=colors_c, edgecolor="#0F172A", lw=0.55)
    for i, d in enumerate(coco_delta):
        ax.text(d + (0.8 if d >= 0 else -0.8), i, f"{d:+.1f} pp", ha="left" if d >= 0 else "right",
                va="center", fontsize=7.3, fontweight="bold", color="#0F766E" if d > 0 else "#991B1B")

    ax.set_yticks(y_c)
    ax.set_yticklabels([MODEL_SHORT[m] for m in non_mae], fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(-16.5, 44.5)
    ax.set_xlabel("COCO20k Otsu CorLoc Shift: RALR − [CLS]@l* (pp)")
    ax.set_title("C. Honest Multi-Object Trade-Off on COCO20k (N = 19,817)\n5/5 sink-heavy ViTs +20–35 pp | 6/6 clean SSL −0.3 to −8.9 pp", fontsize=9.0)

    # =====================================================================
    # Panel D: Universal 6-Benchmark RALR Floor-Raiser Law (47,572 evals)
    # =====================================================================
    ax = axes[1, 1]
    ax.axhline(0.0, color="#64748B", ls="--", lw=1.1, zorder=1)
    benches = [
        ("CUB-5,794", cub, "methods", "#1B5E8A", "o"),
        ("ImageNet-1K (1k)", in1k, "methods", "#D97706", "s"),
        ("OpenImages30k (5k)", oi, "methods", "#0F766E", "^"),
        ("VOC07 (5k)", voc07, "track2_grid14", "#B91C1C", "D"),
        ("VOC12 (11.5k)", voc12, "track2_grid14", "#7C3AED", "P"),
        ("COCO20k (19.8k)", coco, "track2_grid14", "#0284C7", "X"),
    ]
    x_grid = np.linspace(0.57, 0.94, 100)
    for bname, rep, key_root, col, mk in benches:
        xs = np.array([
            (rep["models"][m][key_root]["continuous_methods"] if key_root == "track2_grid14" else rep["models"][m][key_root])["cls_l_star"]["box_auc"]["mean"]
            for m in non_mae
        ], dtype=float)
        ys = np.array([
            (rep["models"][m][key_root]["continuous_methods"] if key_root == "track2_grid14" else rep["models"][m][key_root])["ralr_adaptive"]["box_auc"]["mean"]
            - (rep["models"][m][key_root]["continuous_methods"] if key_root == "track2_grid14" else rep["models"][m][key_root])["cls_l_star"]["box_auc"]["mean"]
            for m in non_mae
        ], dtype=float)
        reg = linregress(xs, ys)
        ax.scatter(xs, ys, s=36, marker=mk, color=col, edgecolors="#0F172A", lw=0.5, alpha=0.82, zorder=4)
        ax.plot(x_grid, reg.intercept + reg.slope * x_grid, color=col, lw=1.8, alpha=0.92,
                label=f"{bname}: m={reg.slope:.2f}, R²={reg.rvalue**2:.2f}")

    ax.set_xlim(0.55, 0.96)
    ax.set_ylim(-0.045, 0.175)
    ax.set_xlabel("Baseline [CLS]@l* box-AUC")
    ax.set_ylabel("RALR Gain (Δ box-AUC = RALR − [CLS]@l*)")
    ax.set_title("D. Six-Benchmark RALR Floor-Raiser Law (n = 11, 48,161 imgs)\nConsistent slope (−0.33 to −0.39, R² = 0.69–0.75, all p ≤ 0.0015)", fontsize=9.0)
    ax.legend(loc="upper right", fontsize=7.2)

    fig.suptitle(
        "Multi-Benchmark Discovery Audit (VOC07, VOC12, COCO20k) & Six-Benchmark Floor-Raiser Generalization",
        fontsize=11.4, fontweight="bold", y=1.015,
    )
    save_figure(fig, args.out_dir, "fig8_voc07_discovery")


if __name__ == "__main__":
    main()
