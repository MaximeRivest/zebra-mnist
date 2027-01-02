"""Regenerate all four clean white publication/social plots in assets/:
  1. assets/pareto_frontier.png   — MNIST Accuracy vs. Single-Core CPU Latency
  2. assets/size_vs_accuracy.png  — True Runtime Weight RAM vs. MNIST Accuracy (L1d boundary)
  3. assets/data_efficiency.png   — Zero-Aug Few-Shot & Full-Data Efficiency
  4. assets/ood_robustness.png    — Zero-Shot Out-of-Distribution & 325 Wild Font Robustness
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
ASSETS_DIR = ROOT / "assets"

BG = "#ffffff"
INK = "#0f172a"
MUTED = "#64748b"
GRID = "#e2e8f0"
SPINE = "#cbd5e1"
EMERALD = "#047857"
EMERALD_LT = "#10b981"
TEAL = "#0d9488"
RED_DARK = "#dc2626"
RED_ALT = "#ea580c"
CEIL = "#475569"


def _style_axes(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.set_facecolor(BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)
    ax.spines["left"].set_linewidth(1.2)
    ax.spines["bottom"].set_linewidth(1.2)
    ax.grid(True, which="major", axis=grid_axis, color=GRID, linestyle="-", linewidth=0.85, alpha=0.95)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", colors=MUTED, length=4)


def make_clean_white_pareto(sota_json: Path, v6_json: Path, out_path: Path) -> None:
    sota_audit = json.loads(sota_json.read_text())
    v6_audit = json.loads(v6_json.read_text())
    rows = {r["name"]: r for r in sota_audit["comparison_table"]}

    live = v6_audit["live_x86_64"]["live_10k_1core_b1"]
    v6_us = live["us_per_glyph"]
    v6_acc = live["acc_100pct"]
    v6_t1_us = live["tier1_only_us"]
    v6_t1_acc = live["tier1_only_acc"]
    tot_kb = v6_audit["live_x86_64"]["total_weight_ram_bytes"] / 1024.0
    t1_kb = v6_audit["live_x86_64"]["tier1_weight_ram_bytes"] / 1024.0

    fig, ax = plt.subplots(figsize=(11.4, 6.4), dpi=220)
    fig.patch.set_facecolor(BG)
    _style_axes(ax, grid_axis="both")

    ax.set_xscale("log")
    ax.set_xlim(95.0, 42_000.0)
    ax.set_ylim(99.625, 99.868)

    ax.axhspan(99.85, 99.868, color="#f1f5f9", alpha=0.92, zorder=1)
    ax.axhline(99.85, color=CEIL, linestyle=":", linewidth=1.5, alpha=0.85, zorder=2)
    ax.text(
        104.0, 99.854,
        "MNIST label-noise ceiling (~15 mislabeled test digits)",
        color=CEIL, fontsize=9.5, fontweight="bold", ha="left", va="bottom", zorder=3,
    )

    sota_keys = [
        "Efficient-CapsNet Single (Mazzia '21)",
        "An et al. M5 Single (2020, 5x5 CNN)",
        "Byerly HVC Single (2021, 3-branch)",
        "Efficient-CapsNet ~16x Ens (Mazzia '21)",
    ]
    sf_x = [rows[k]["b1_us"] for k in sota_keys]
    sf_y = [rows[k]["mnist_acc"] for k in sota_keys]
    ax.plot(sf_x, sf_y, "--", color=RED_DARK, linewidth=2.5, alpha=0.92, zorder=4, label="Published MNIST SOTA (PyTorch)")
    ax.scatter(sf_x, sf_y, s=105, marker="s", color=RED_DARK, edgecolors=BG, linewidths=1.8, zorder=6)

    z_v3 = rows["ZebraField-v3 Single (14.5k C99)"]
    z_v5 = rows["ZebraHVC-v5 Cascade (LIVE C99+PT)"]
    ax.plot(
        [z_v3["b1_us"], z_v5["b1_us"]],
        [z_v3["mnist_acc"], z_v5["mnist_acc"]],
        ":", color=TEAL, linewidth=2.5, alpha=0.88, zorder=5, label="Zebra-v3 / v5 (Prior, C99+PyTorch)",
    )
    ax.scatter([z_v3["b1_us"], z_v5["b1_us"]], [z_v3["mnist_acc"], z_v5["mnist_acc"]], s=100, marker="o", color=TEAL, edgecolors=BG, linewidths=1.6, zorder=6)

    ax.plot(
        [v6_t1_us, v6_us],
        [v6_t1_acc, v6_acc],
        "-", color=EMERALD, linewidth=3.8, zorder=7, label="Zebra-v6 (Ours — Pure C99, Zero PyTorch)",
    )
    ax.scatter([v6_t1_us], [v6_t1_acc], s=125, marker="o", color=EMERALD, edgecolors=BG, linewidths=1.8, zorder=8)
    ax.scatter([v6_us], [v6_acc], s=520, marker="o", color=EMERALD, alpha=0.15, linewidths=0, zorder=7)
    ax.scatter([v6_us], [v6_acc], s=290, marker="*", color=EMERALD, edgecolors=BG, linewidths=1.2, zorder=9)

    byerly = rows["Byerly HVC Single (2021, 3-branch)"]
    ec_ens = rows["Efficient-CapsNet ~16x Ens (Mazzia '21)"]
    ec_1 = rows["Efficient-CapsNet Single (Mazzia '21)"]
    an_m5 = rows["An et al. M5 Single (2020, 5x5 CNN)"]

    spd_byerly = byerly["b1_us"] / v6_us
    spd_v5 = z_v5["b1_us"] / v6_us
    ax.annotate(
        "", xy=(v6_us * 1.16, 99.839), xytext=(byerly["b1_us"] * 0.88, 99.839),
        arrowprops=dict(arrowstyle="<->", color=EMERALD, lw=2.0), zorder=8,
    )
    ax.text(
        np.sqrt(v6_us * byerly["b1_us"]), 99.8415,
        f"{spd_byerly:.1f}× faster than Byerly HVC  ({spd_v5:.1f}× faster than Zebra-v5)",
        color=EMERALD, fontsize=10.0, fontweight="bold", ha="center", va="bottom", zorder=9,
    )

    ax.annotate(
        f"Zebra-v6 Cascade\n{v6_acc:.2f}% · {v6_us:.0f} µs\n(Pure C99 · {tot_kb:.0f} KB)",
        (v6_us, v6_acc), xytext=(14, -8), textcoords="offset points",
        ha="left", va="center", color=EMERALD, fontsize=9.8, fontweight="bold", linespacing=1.22,
    )
    ax.annotate(
        f"Zebra-v6 Tier-1\n{v6_t1_acc:.2f}% · {v6_t1_us:.0f} µs ({t1_kb:.1f} KB L1d)",
        (v6_t1_us, v6_t1_acc), xytext=(12, -4), textcoords="offset points",
        ha="left", va="top", color=EMERALD, fontsize=9.0, fontweight="bold", linespacing=1.2,
    )
    ax.annotate(
        f"Zebra-v5\n{z_v5['mnist_acc']:.2f}% · {z_v5['b1_us']:.0f} µs",
        (z_v5["b1_us"], z_v5["mnist_acc"]), xytext=(12, -2), textcoords="offset points",
        ha="left", va="center", color=TEAL, fontsize=9.4, fontweight="bold", linespacing=1.2,
    )
    ax.annotate(
        f"Zebra-v3\n{z_v3['mnist_acc']:.2f}% · {z_v3['b1_us']:.0f} µs",
        (z_v3["b1_us"], z_v3["mnist_acc"]), xytext=(12, -4), textcoords="offset points",
        ha="left", va="top", color=TEAL, fontsize=9.1, fontweight="bold", linespacing=1.2,
    )
    ax.annotate(
        f"Efficient-CapsNet\n{ec_1['mnist_acc']:.2f}% · {ec_1['b1_us']/1000:.1f} ms",
        (ec_1["b1_us"], ec_1["mnist_acc"]), xytext=(12, -6), textcoords="offset points",
        ha="left", va="top", color=RED_DARK, fontsize=9.3, fontweight="bold", linespacing=1.2,
    )
    ax.annotate(
        f"An et al. (M5)\n{an_m5['mnist_acc']:.2f}% · {an_m5['b1_us']/1000:.1f} ms",
        (an_m5["b1_us"], an_m5["mnist_acc"]), xytext=(12, -6), textcoords="offset points",
        ha="left", va="top", color=RED_DARK, fontsize=9.3, fontweight="bold", linespacing=1.2,
    )
    ax.annotate(
        f"Byerly HVC\n{byerly['mnist_acc']:.2f}% · {byerly['b1_us']/1000:.1f} ms",
        (byerly["b1_us"], byerly["mnist_acc"]), xytext=(10, -14), textcoords="offset points",
        ha="left", va="top", color=RED_DARK, fontsize=9.3, fontweight="bold", linespacing=1.2,
    )
    ax.annotate(
        f"Efficient-CapsNet 16×\n{ec_ens['mnist_acc']:.2f}% · {ec_ens['b1_us']/1000:.1f} ms",
        (ec_ens["b1_us"], ec_ens["mnist_acc"]), xytext=(-4, -15), textcoords="offset points",
        ha="center", va="top", color=RED_DARK, fontsize=9.3, fontweight="bold", linespacing=1.2,
    )

    xticks = [100, 200, 300, 600, 1_000, 2_000, 5_000, 10_000, 25_000]
    ax.set_xticks(xticks)
    ax.set_xticklabels(["100 µs", "200 µs", "300 µs", "600 µs", "1 ms", "2 ms", "5 ms", "10 ms", "25 ms"], color=INK, fontsize=9.8, fontweight="bold")
    ax.tick_params(axis="x", which="minor", bottom=False)
    ax.set_xlabel("Single-Core CPU Latency per Glyph (B=1)", color=INK, fontsize=11.4, fontweight="bold", labelpad=10)

    yticks = [99.65, 99.70, 99.75, 99.80, 99.85]
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{y:.2f}%" for y in yticks], color=INK, fontsize=10.0, fontweight="bold")
    ax.set_ylabel("Official 10k MNIST Accuracy (100% Coverage)", color=INK, fontsize=11.4, fontweight="bold", labelpad=10)

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles[::-1], labels[::-1], loc="lower right", bbox_to_anchor=(0.985, 0.045),
        facecolor=BG, edgecolor=SPINE, labelcolor=INK, fontsize=10.0, framealpha=0.97, borderpad=0.72, handlelength=2.4,
    )

    plt.subplots_adjust(left=0.095, right=0.965, top=0.955, bottom=0.135)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_path}")


def make_size_vs_accuracy_plot(v6_json: Path, out_path: Path) -> None:
    audit = json.loads(v6_json.read_text())
    live = audit["live_x86_64"]["live_10k_1core_b1"]
    t1_kb = audit["live_x86_64"]["tier1_weight_ram_bytes"] / 1024.0
    tot_kb = audit["live_x86_64"]["total_weight_ram_bytes"] / 1024.0

    fig, ax = plt.subplots(figsize=(11.4, 6.4), dpi=220)
    fig.patch.set_facecolor(BG)
    _style_axes(ax, grid_axis="both")

    ax.set_xscale("log")
    ax.set_xlim(5.0, 20_000.0)
    ax.set_ylim(99.625, 99.868)

    # 32 KiB L1d cache boundary
    ax.axvspan(5.0, 32.0, color="#ecfdf5", alpha=0.85, zorder=1)
    ax.axvline(32.0, color=EMERALD, linestyle="--", linewidth=1.7, alpha=0.85, zorder=2)
    ax.text(29.0, 99.840, "32 KB L1d Cache\n(True Runtime\nL1d-Resident)", color=EMERALD, fontsize=9.2, fontweight="bold", ha="right", va="top", linespacing=1.2, zorder=3)

    # Label noise ceiling
    ax.axhspan(99.85, 99.868, color="#f1f5f9", alpha=0.92, zorder=1)
    ax.axhline(99.85, color=CEIL, linestyle=":", linewidth=1.5, alpha=0.85, zorder=2)
    ax.text(37.0, 99.854, "MNIST label-noise ceiling (~15 mislabeled test digits)", color=CEIL, fontsize=9.3, fontweight="bold", ha="left", va="bottom", zorder=3)

    # Published SOTA & Prior Zebra (FP32 RAM)
    sota_pts = [
        ("Efficient-CapsNet\n647 KB", 647.3, 99.74, (10, -6), "left", "top"),
        ("An et al. (M5)\n2.1 MB", 2145.0, 99.79, (10, -8), "left", "top"),
        ("Byerly HVC\n6.06 MB", 6064.0, 99.83, (2, -22), "center", "top"),
        ("Eff-CapsNet 16×\n10.4 MB", 10357.0, 99.84, (8, -14), "center", "top"),
    ]
    ax.plot([p[1] for p in sota_pts], [p[2] for p in sota_pts], "--", color=RED_DARK, linewidth=2.4, alpha=0.9, zorder=4, label="Published MNIST SOTA (FP32 RAM)")
    ax.scatter([p[1] for p in sota_pts], [p[2] for p in sota_pts], s=105, marker="s", color=RED_DARK, edgecolors=BG, linewidths=1.7, zorder=6)
    for lbl, kb, acc, off, ha, va in sota_pts:
        ax.annotate(lbl, (kb, acc), xytext=off, textcoords="offset points", ha=ha, va=va, color=RED_DARK, fontsize=9.1, fontweight="bold", linespacing=1.2)

    ax.plot([58.0, 3051.0], [99.69, 99.82], ":", color=TEAL, linewidth=2.5, alpha=0.88, zorder=5, label="Zebra-v3 / v5 (Prior, FP32 RAM)")
    ax.scatter([58.0, 3051.0], [99.69, 99.82], s=100, marker="o", color=TEAL, edgecolors=BG, linewidths=1.6, zorder=6)
    ax.annotate("Zebra-v3\n58 KB", (58.0, 99.69), xytext=(12, -4), textcoords="offset points", ha="left", va="top", color=TEAL, fontsize=9.1, fontweight="bold", linespacing=1.2)
    ax.annotate("Zebra-v5 Cascade\n3.05 MB FP32", (3051.0, 99.82), xytext=(-6, 10), textcoords="offset points", ha="center", va="bottom", color=TEAL, fontsize=9.2, fontweight="bold", linespacing=1.2)

    # Zebra-v6 TRUE on-the-fly quantized runtime RAM (ZERO FP32 unpack!)
    ax.plot([t1_kb, tot_kb], [live["tier1_only_acc"], live["acc_100pct"]], "-", color=EMERALD, linewidth=3.8, zorder=7,
            label="Zebra-v6 (Ours — True Quantized RAM = Disk)")
    ax.scatter([t1_kb], [live["tier1_only_acc"]], s=125, marker="o", color=EMERALD, edgecolors=BG, linewidths=1.8, zorder=8)
    ax.scatter([tot_kb], [live["acc_100pct"]], s=520, marker="o", color=EMERALD, alpha=0.15, linewidths=0, zorder=7)
    ax.scatter([tot_kb], [live["acc_100pct"]], s=290, marker="*", color=EMERALD, edgecolors=BG, linewidths=1.2, zorder=9)

    ax.annotate(
        f"Zebra-v6 Tier-1\n{t1_kb:.1f} KB TRUE RAM\n(25.7% of L1d!)",
        (t1_kb, live["tier1_only_acc"]), xytext=(12, -4), textcoords="offset points",
        ha="left", va="top", color=EMERALD, fontsize=9.2, fontweight="bold", linespacing=1.2,
    )
    ax.annotate(
        f"Zebra-v6 Cascade (ALL 3 Tiers)\n{live['acc_100pct']:.2f}% · {tot_kb:.0f} KB TRUE RAM\n({3051.0/tot_kb:.1f}× smaller than Zebra-v5)",
        (tot_kb, live["acc_100pct"]), xytext=(16, -8), textcoords="offset points",
        ha="left", va="center", color=EMERALD, fontsize=9.8, fontweight="bold", linespacing=1.22,
    )

    xticks = [8, 16, 32, 64, 128, 256, 512, 1024, 3072, 10240]
    ax.set_xticks(xticks)
    ax.set_xticklabels(["8 KB", "16 KB", "32 KB", "64 KB", "128 KB", "256 KB", "512 KB", "1 MB", "3 MB", "10 MB"], color=INK, fontsize=9.6, fontweight="bold")
    ax.tick_params(axis="x", which="minor", bottom=False)
    ax.set_xlabel("True Runtime Weight Memory in RAM (Log Scale, Zero FP32 Unpack)", color=INK, fontsize=11.2, fontweight="bold", labelpad=10)

    yticks = [99.65, 99.70, 99.75, 99.80, 99.85]
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{y:.2f}%" for y in yticks], color=INK, fontsize=10.0, fontweight="bold")
    ax.set_ylabel("Official 10k MNIST Accuracy (100% Coverage)", color=INK, fontsize=11.2, fontweight="bold", labelpad=10)

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles[::-1], labels[::-1], loc="lower right", bbox_to_anchor=(0.985, 0.045),
        facecolor=BG, edgecolor=SPINE, labelcolor=INK, fontsize=9.8, framealpha=0.97, borderpad=0.72, handlelength=2.4,
    )
    plt.subplots_adjust(left=0.095, right=0.965, top=0.955, bottom=0.135)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_path}")


def make_data_efficiency_plot(v6_json: Path, out_path: Path) -> None:
    audit = json.loads(v6_json.read_text())
    fs = audit["fewshot_zero_aug"]
    live = audit["live_x86_64"]["live_10k_1core_b1"]
    t1_kb = audit["live_x86_64"]["tier1_weight_ram_bytes"] / 1024.0

    v6_c2 = [fs["cascade_2view_d85_d00"]["10shot"], fs["cascade_2view_d85_d00"]["50shot"], fs["cascade_2view_d85_d00"]["100shot"], live["acc_100pct"]]
    v6_t1 = [fs["tier1_c99_nf4"]["10shot"], fs["tier1_c99_nf4"]["50shot"], fs["tier1_c99_nf4"]["100shot"], live["acc_100pct"]]
    z_v5 = [90.91, 96.27, 97.54, 99.82]
    byerly = [83.74, 96.69, 97.94, 99.83]
    ecaps = [79.13, 94.70, 96.16, 99.74]

    fig, ax = plt.subplots(figsize=(11.2, 6.3), dpi=220)
    fig.patch.set_facecolor(BG)
    _style_axes(ax, grid_axis="y")

    x = np.array([0.0, 1.0, 2.0, 3.0])
    x_labels = ["10\n(100 imgs)", "50\n(500 imgs)", "100\n(1k imgs)", "6,000\n(Full 60k)"]

    ax.fill_between(x, ecaps, v6_c2, color=EMERALD, alpha=0.06, zorder=1)
    ax.plot(x, v6_c2, "-*", color=EMERALD, linewidth=3.4, markersize=14.0, markeredgecolor=BG, markeredgewidth=1.1, zorder=7, label="Zebra-v6 Cascade (Ours)")
    ax.plot(x, v6_t1, "-o", color=EMERALD_LT, linewidth=2.8, markersize=8.8, markeredgecolor=BG, markeredgewidth=1.5, zorder=6, label=f"Zebra-v6 Tier-1 ({t1_kb:.1f} KB C99 NF4)")
    ax.plot(x, z_v5, ":^", color=TEAL, linewidth=2.3, markersize=8.2, markeredgecolor=BG, markeredgewidth=1.3, zorder=5, label="Zebra-v5 (Prior)")
    ax.plot(x, byerly, "--s", color=RED_DARK, linewidth=2.4, markersize=8.2, markeredgecolor=BG, markeredgewidth=1.5, zorder=4, label="Byerly HVC")
    ax.plot(x, ecaps, ":D", color=RED_ALT, linewidth=2.5, markersize=8.0, markeredgecolor=BG, markeredgewidth=1.5, zorder=4, label="Efficient-CapsNet")

    ax.annotate(f"{v6_c2[0]:.1f}%", (0.0, v6_c2[0]), xytext=(0, 10), textcoords="offset points", ha="center", va="bottom", color=EMERALD, fontsize=10.4, fontweight="bold")
    ax.annotate(f"{v6_t1[0]:.1f}%", (0.0, v6_t1[0]), xytext=(-12, 0), textcoords="offset points", ha="right", va="center", color=EMERALD_LT, fontsize=9.8, fontweight="bold")
    ax.annotate("83.7%", (0.0, 83.74), xytext=(-12, 0), textcoords="offset points", ha="right", va="center", color=RED_DARK, fontsize=9.8, fontweight="bold")
    ax.annotate("79.1%", (0.0, 79.13), xytext=(0, -16), textcoords="offset points", ha="center", va="top", color=RED_ALT, fontsize=10.0, fontweight="bold")

    ax.annotate(f"{v6_c2[1]:.1f}%", (1.0, v6_c2[1]), xytext=(0, 10), textcoords="offset points", ha="center", va="bottom", color=EMERALD, fontsize=9.8, fontweight="bold")
    ax.annotate("94.7%", (1.0, 94.70), xytext=(10, -14), textcoords="offset points", ha="left", va="top", color=RED_ALT, fontsize=9.6, fontweight="bold")
    ax.annotate(f"{v6_c2[2]:.1f}%", (2.0, v6_c2[2]), xytext=(0, 10), textcoords="offset points", ha="center", va="bottom", color=EMERALD, fontsize=9.8, fontweight="bold")
    ax.annotate("96.2%", (2.0, 96.16), xytext=(0, -16), textcoords="offset points", ha="center", va="top", color=RED_ALT, fontsize=9.6, fontweight="bold")
    ax.annotate(f"{live['acc_100pct']:.2f}%", (3.0, live["acc_100pct"]), xytext=(0, 11), textcoords="offset points", ha="center", va="bottom", color=EMERALD, fontsize=10.2, fontweight="bold")

    gain = v6_c2[0] - ecaps[0]
    err_ratio = (100.0 - ecaps[0]) / max(100.0 - v6_c2[0], 0.1)
    ax.annotate("", xy=(0.08, v6_c2[0] - 0.3), xytext=(0.08, 79.40), arrowprops=dict(arrowstyle="<->", color=EMERALD, lw=2.0), zorder=8)
    ax.annotate(
        f"+{gain:.1f} pts\n({err_ratio:.1f}× fewer errors)", xy=(0.10, 85.2), xytext=(0.56, 82.8),
        ha="left", va="center", color=EMERALD, fontsize=10.3, fontweight="bold", linespacing=1.25,
        arrowprops=dict(arrowstyle="-|>", color=EMERALD, lw=1.3, connectionstyle="arc3,rad=-0.12"), zorder=8,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, color=INK, fontsize=10.2, fontweight="bold")
    ax.set_xlim(-0.36, 3.24)
    ax.set_ylim(76.2, 102.4)
    ax.set_yticks([80, 85, 90, 95, 100])
    ax.set_yticklabels([f"{v}%" for v in [80, 85, 90, 95, 100]], color=INK, fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Training Examples per Class (Zero Data Augmentation, seed=42)", color=INK, fontsize=11.3, fontweight="bold", labelpad=10)
    ax.set_ylabel("Official 10k MNIST Test Accuracy (%)", color=INK, fontsize=11.3, fontweight="bold", labelpad=10)
    ax.legend(loc="lower right", bbox_to_anchor=(0.985, 0.045), facecolor=BG, edgecolor=SPINE, labelcolor=INK, fontsize=10.0, framealpha=0.96, borderpad=0.72, handlelength=2.4)

    plt.subplots_adjust(left=0.095, right=0.965, top=0.955, bottom=0.145)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_path}")


def make_ood_robustness_plot(v6_json: Path, out_path: Path) -> None:
    audit = json.loads(v6_json.read_text())
    ood = audit["ood_suite"]
    keys = ["clean", "ood_rotate", "ood_stroke_width", "ood_scale_shift", "ood_usps", "fonts_wild"]
    v6 = [ood[k]["zebra_v6_cascade"] for k in keys]
    z_v5 = [99.82, 99.22, 99.05, 99.65, 97.91, 99.58]
    z_v3 = [99.69, 98.22, 98.38, 99.64, 97.76, 98.97]
    ecaps = [99.69, 98.17, 97.45, 98.10, 92.13, 89.85]
    byerly_x = np.array([0.0, 1.0, 2.0, 3.0, 5.0])
    byerly_y = [99.57, 99.03, 98.37, 96.43, 86.49]

    fig, ax = plt.subplots(figsize=(11.4, 6.4), dpi=220)
    fig.patch.set_facecolor(BG)
    _style_axes(ax, grid_axis="y")

    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    x_labels = ["MNIST\n(Clean)", "Rotate", "Stroke\nWidth", "Scale +\nShift", "Real USPS\nZip Codes", "325 Unseen\nWild Fonts"]

    ax.axvline(0.48, color="#cbd5e1", linestyle=":", linewidth=1.5, zorder=2)
    ax.text(0.42, 85.4, "Clean", color=MUTED, fontsize=9.3, fontweight="bold", ha="right", va="bottom")
    ax.text(0.54, 85.4, "Zero-Shot Out-of-Distribution →", color=MUTED, fontsize=9.3, fontweight="bold", ha="left", va="bottom")

    ax.fill_between(x, ecaps, v6, color=EMERALD, alpha=0.06, zorder=1)
    ax.plot(x, v6, "-*", color=EMERALD, linewidth=3.5, markersize=14.5, markeredgecolor=BG, markeredgewidth=1.1, zorder=7, label="Zebra-v6 (Ours — Pure C99)")
    ax.plot(x, z_v5, "-o", color=TEAL, linewidth=2.3, markersize=8.0, markeredgecolor=BG, markeredgewidth=1.4, zorder=6, label="Zebra-v5 (Prior)")
    ax.plot(x, z_v3, ":^", color=EMERALD_LT, linewidth=2.1, markersize=7.8, markeredgecolor=BG, markeredgewidth=1.3, zorder=5, label="Zebra-v3 (Prior)")
    ax.plot(x, ecaps, "--s", color=RED_ALT, linewidth=2.5, markersize=8.2, markeredgecolor=BG, markeredgewidth=1.5, zorder=4, label="Efficient-CapsNet")
    ax.plot(byerly_x, byerly_y, ":D", color=RED_DARK, linewidth=2.4, markersize=8.0, markeredgecolor=BG, markeredgewidth=1.5, zorder=4, label="Byerly-style HVC (Raw Pixels)")

    for i, val in enumerate(v6):
        ax.annotate(f"{val:.1f}%", (x[i], val), xytext=(0, 10), textcoords="offset points", ha="center", va="bottom", color=EMERALD, fontsize=9.8, fontweight="bold")
    ax.annotate("96.4%", (3.0, 96.43), xytext=(0, -16), textcoords="offset points", ha="center", va="top", color=RED_DARK, fontsize=9.5, fontweight="bold")
    ax.annotate("92.1%", (4.0, 92.13), xytext=(12, 3), textcoords="offset points", ha="left", va="bottom", color=RED_ALT, fontsize=9.6, fontweight="bold")
    ax.annotate("89.9%", (5.0, 89.85), xytext=(-14, -8), textcoords="offset points", ha="right", va="top", color=RED_ALT, fontsize=9.6, fontweight="bold")
    ax.annotate("86.5%", (5.0, 86.49), xytext=(0, -16), textcoords="offset points", ha="center", va="top", color=RED_DARK, fontsize=9.8, fontweight="bold")

    usps_ratio = (100.0 - ecaps[4]) / max(100.0 - v6[4], 0.05)
    ax.annotate("", xy=(4.00, v6[4] - 0.45), xytext=(4.00, 92.55), arrowprops=dict(arrowstyle="<->", color=EMERALD, lw=1.9), zorder=7)
    ax.text(4.10, 95.3, f"{usps_ratio:.1f}× fewer\nerrors", color=EMERALD, fontsize=9.6, fontweight="bold", ha="left", va="center", linespacing=1.2, zorder=8)

    font_ratio = (100.0 - ecaps[-1]) / max(100.0 - v6[-1], 0.05)
    ax.annotate("", xy=(5.10, v6[-1] - 0.15), xytext=(5.10, 90.00), arrowprops=dict(arrowstyle="<->", color=EMERALD, lw=2.0), zorder=7)
    ax.text(5.19, 94.7, f"{font_ratio:.0f}× fewer\nfont errors", color=EMERALD, fontsize=10.2, fontweight="bold", ha="left", va="center", linespacing=1.2, zorder=8)

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, color=INK, fontsize=10.0, fontweight="bold")
    ax.set_xlim(-0.35, 5.95)
    ax.set_ylim(84.4, 101.8)
    ax.set_yticks([85, 90, 95, 100])
    ax.set_yticklabels([f"{v}%" for v in [85, 90, 95, 100]], color=INK, fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Evaluation Shift (Zero-Shot, Trained ONLY on Official MNIST)", color=INK, fontsize=11.3, fontweight="bold", labelpad=10)
    ax.set_ylabel("Test Accuracy (%)", color=INK, fontsize=11.3, fontweight="bold", labelpad=10)
    ax.legend(loc="lower left", bbox_to_anchor=(0.015, 0.11), facecolor=BG, edgecolor=SPINE, labelcolor=INK, fontsize=9.8, framealpha=0.97, borderpad=0.7, handlelength=2.4)

    plt.subplots_adjust(left=0.095, right=0.965, top=0.955, bottom=0.145)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    sota_p = RESULTS_DIR / "sota_verification_audit.json"
    v6_p = RESULTS_DIR / "zebra_v6_audit.json"
    make_clean_white_pareto(sota_p, v6_p, ASSETS_DIR / "pareto_frontier.png")
    make_size_vs_accuracy_plot(v6_p, ASSETS_DIR / "size_vs_accuracy.png")
    make_data_efficiency_plot(v6_p, ASSETS_DIR / "data_efficiency.png")
    make_ood_robustness_plot(v6_p, ASSETS_DIR / "ood_robustness.png")
