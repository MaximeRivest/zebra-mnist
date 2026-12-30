"""Regenerate all three clean white publication/social plots:
  1. assets/pareto_frontier.png  — MNIST Accuracy vs. Single-Core CPU Latency
  2. assets/data_efficiency.png  — Few-Shot & Full-Data Efficiency
  3. assets/ood_robustness.png   — Zero-Shot Out-of-Distribution & 325 Wild Font Robustness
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
GREEN_DARK = "#059669"
GREEN_LITE = "#10b981"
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


def make_clean_white_pareto(audit_json: Path, out_path: Path) -> None:
    with open(audit_json) as f:
        audit = json.load(f)
    rows = {r["name"]: r for r in audit["comparison_table"]}

    fig, ax = plt.subplots(figsize=(11.2, 6.3), dpi=220)
    fig.patch.set_facecolor(BG)
    _style_axes(ax, grid_axis="both")

    ax.set_xscale("log")
    ax.set_xlim(220.0, 42_000.0)
    ax.set_ylim(99.670, 99.866)

    ax.axhspan(99.85, 99.866, color="#f1f5f9", alpha=0.9, zorder=1)
    ax.axhline(99.85, color=CEIL, linestyle=":", linewidth=1.5, alpha=0.85, zorder=2)
    ax.text(
        245.0, 99.854,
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
    ax.plot(sf_x, sf_y, "--", color=RED_DARK, linewidth=2.6, alpha=0.92, zorder=4, label="Published MNIST SOTA")
    ax.scatter(sf_x, sf_y, s=110, marker="s", color=RED_DARK, edgecolors=BG, linewidths=1.8, zorder=6)

    z_v3 = rows["ZebraField-v3 Single (14.5k C99)"]
    z_v5 = rows["ZebraHVC-v5 Cascade (LIVE C99+PT)"]
    ax.plot(
        [z_v3["b1_us"], z_v5["b1_us"]],
        [z_v3["mnist_acc"], z_v5["mnist_acc"]],
        "-", color=GREEN_DARK, linewidth=3.8, zorder=5, label="Ours",
    )
    ax.scatter([z_v3["b1_us"]], [z_v3["mnist_acc"]], s=120, marker="o", color=GREEN_DARK, edgecolors=BG, linewidths=1.8, zorder=7)
    ax.scatter([z_v5["b1_us"]], [z_v5["mnist_acc"]], s=480, marker="o", color=GREEN_DARK, alpha=0.14, linewidths=0, zorder=6)
    ax.scatter([z_v5["b1_us"]], [z_v5["mnist_acc"]], s=260, marker="*", color=GREEN_DARK, edgecolors=BG, linewidths=1.3, zorder=8)

    byerly = rows["Byerly HVC Single (2021, 3-branch)"]
    ec_ens = rows["Efficient-CapsNet ~16x Ens (Mazzia '21)"]
    ec_1 = rows["Efficient-CapsNet Single (Mazzia '21)"]
    an_m5 = rows["An et al. M5 Single (2020, 5x5 CNN)"]

    speedup = byerly["b1_us"] / z_v5["b1_us"]
    ax.annotate(
        "", xy=(z_v5["b1_us"] * 1.14, 99.826), xytext=(byerly["b1_us"] * 0.88, 99.826),
        arrowprops=dict(arrowstyle="<->", color=GREEN_DARK, lw=2.0), zorder=7,
    )
    ax.text(
        np.sqrt(z_v5["b1_us"] * byerly["b1_us"]), 99.8315,
        f"{speedup:.1f}× faster", color=GREEN_DARK, fontsize=11.0, fontweight="bold", ha="center", va="bottom", zorder=8,
    )

    ax.annotate(f"Zebra-v5\n{z_v5['mnist_acc']:.2f}% · {z_v5['b1_us']:.0f} µs", (z_v5["b1_us"], z_v5["mnist_acc"]),
                xytext=(-12, 14), textcoords="offset points", ha="right", va="bottom", color=GREEN_DARK, fontsize=10.5, fontweight="bold", linespacing=1.25)
    ax.annotate(f"Zebra-v3\n{z_v3['mnist_acc']:.2f}% · {z_v3['b1_us']:.0f} µs", (z_v3["b1_us"], z_v3["mnist_acc"]),
                xytext=(12, -2), textcoords="offset points", ha="left", va="center", color=GREEN_DARK, fontsize=9.8, fontweight="bold", linespacing=1.25)
    ax.annotate(f"Efficient-CapsNet\n{ec_1['mnist_acc']:.2f}% · {ec_1['b1_us']/1000:.1f} ms", (ec_1["b1_us"], ec_1["mnist_acc"]),
                xytext=(12, -6), textcoords="offset points", ha="left", va="top", color=RED_DARK, fontsize=9.6, fontweight="bold", linespacing=1.25)
    ax.annotate(f"An et al. (M5)\n{an_m5['mnist_acc']:.2f}% · {an_m5['b1_us']/1000:.1f} ms", (an_m5["b1_us"], an_m5["mnist_acc"]),
                xytext=(12, -6), textcoords="offset points", ha="left", va="top", color=RED_DARK, fontsize=9.6, fontweight="bold", linespacing=1.25)
    ax.annotate(f"Byerly HVC\n{byerly['mnist_acc']:.2f}% · {byerly['b1_us']/1000:.1f} ms", (byerly["b1_us"], byerly["mnist_acc"]),
                xytext=(10, -14), textcoords="offset points", ha="left", va="top", color=RED_DARK, fontsize=9.6, fontweight="bold", linespacing=1.25)
    ax.annotate(f"Efficient-CapsNet Ensemble\n{ec_ens['mnist_acc']:.2f}% · {ec_ens['b1_us']/1000:.1f} ms", (ec_ens["b1_us"], ec_ens["mnist_acc"]),
                xytext=(0, -16), textcoords="offset points", ha="center", va="top", color=RED_DARK, fontsize=9.6, fontweight="bold", linespacing=1.25)

    xticks = [300, 600, 1_000, 2_000, 5_000, 10_000, 25_000]
    ax.set_xticks(xticks)
    ax.set_xticklabels(["300 µs", "600 µs", "1 ms", "2 ms", "5 ms", "10 ms", "25 ms"], color=INK, fontsize=10.2, fontweight="bold")
    ax.tick_params(axis="x", which="minor", bottom=False)
    ax.set_xlabel("Single-Core CPU Latency per Glyph", color=INK, fontsize=11.5, fontweight="bold", labelpad=10)

    yticks = [99.68, 99.70, 99.74, 99.78, 99.82, 99.85]
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{y:.2f}%" for y in yticks], color=INK, fontsize=10.2, fontweight="bold")
    ax.set_ylabel("MNIST Test Accuracy (%)", color=INK, fontsize=11.5, fontweight="bold", labelpad=10)

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles[::-1], labels[::-1], loc="lower right", bbox_to_anchor=(0.985, 0.045),
        facecolor=BG, edgecolor=SPINE, labelcolor=INK, fontsize=10.8, framealpha=0.96, borderpad=0.75, handlelength=2.4,
    )

    plt.subplots_adjust(left=0.105, right=0.965, top=0.955, bottom=0.135)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_path}")


def make_data_efficiency_plot(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.2, 6.3), dpi=220)
    fig.patch.set_facecolor(BG)
    _style_axes(ax, grid_axis="y")

    x = np.array([0.0, 1.0, 2.0, 3.0])
    x_labels = ["10\n(100 imgs)", "50\n(500 imgs)", "100\n(1k imgs)", "6,000\n(Full 60k)"]

    z_v3 = [92.64, 97.26, 98.18, 99.69]
    z_v5 = [90.91, 96.27, 97.54, 99.82]
    byerly = [83.74, 96.69, 97.94, 99.83]
    ecaps = [79.13, 94.70, 96.16, 99.74]

    ax.fill_between(x, ecaps, z_v3, color=GREEN_DARK, alpha=0.06, zorder=1)
    ax.plot(x, z_v3, "-o", color=GREEN_DARK, linewidth=3.4, markersize=9.5, markeredgecolor=BG, markeredgewidth=1.6, zorder=6, label="Zebra-v3 (Ours)")
    ax.plot(x, z_v5, "-*", color=GREEN_LITE, linewidth=2.8, markersize=13.5, markeredgecolor=BG, markeredgewidth=1.1, zorder=5, label="Zebra-v5 (Ours)")
    ax.plot(x, byerly, "--s", color=RED_DARK, linewidth=2.5, markersize=8.5, markeredgecolor=BG, markeredgewidth=1.5, zorder=4, label="Byerly HVC")
    ax.plot(x, ecaps, ":D", color=RED_ALT, linewidth=2.6, markersize=8.2, markeredgecolor=BG, markeredgewidth=1.5, zorder=4, label="Efficient-CapsNet")

    ax.annotate("92.6%", (0.0, 92.64), xytext=(-10, 9), textcoords="offset points", ha="center", va="bottom", color=GREEN_DARK, fontsize=10.5, fontweight="bold")
    ax.annotate("90.9%", (0.0, 90.91), xytext=(-12, -4), textcoords="offset points", ha="right", va="top", color=GREEN_LITE, fontsize=10.0, fontweight="bold")
    ax.annotate("83.7%", (0.0, 83.74), xytext=(-12, 0), textcoords="offset points", ha="right", va="center", color=RED_DARK, fontsize=10.0, fontweight="bold")
    ax.annotate("79.1%", (0.0, 79.13), xytext=(0, -16), textcoords="offset points", ha="center", va="top", color=RED_ALT, fontsize=10.2, fontweight="bold")

    ax.annotate("97.3%", (1.0, 97.26), xytext=(0, 10), textcoords="offset points", ha="center", va="bottom", color=GREEN_DARK, fontsize=9.8, fontweight="bold")
    ax.annotate("94.7%", (1.0, 94.70), xytext=(10, -14), textcoords="offset points", ha="left", va="top", color=RED_ALT, fontsize=9.6, fontweight="bold")
    ax.annotate("98.2%", (2.0, 98.18), xytext=(0, 10), textcoords="offset points", ha="center", va="bottom", color=GREEN_DARK, fontsize=9.8, fontweight="bold")
    ax.annotate("96.2%", (2.0, 96.16), xytext=(0, -16), textcoords="offset points", ha="center", va="top", color=RED_ALT, fontsize=9.6, fontweight="bold")
    ax.annotate("99.82%", (3.0, 99.82), xytext=(0, 11), textcoords="offset points", ha="center", va="bottom", color=GREEN_DARK, fontsize=10.0, fontweight="bold")

    ax.annotate("", xy=(0.08, 92.35), xytext=(0.08, 79.40), arrowprops=dict(arrowstyle="<->", color=GREEN_DARK, lw=2.0), zorder=7)
    ax.annotate(
        "+13.5 pts\n(2.8× fewer errors)", xy=(0.10, 84.8), xytext=(0.56, 82.6),
        ha="left", va="center", color=GREEN_DARK, fontsize=10.4, fontweight="bold", linespacing=1.25,
        arrowprops=dict(arrowstyle="-|>", color=GREEN_DARK, lw=1.3, connectionstyle="arc3,rad=-0.12"), zorder=8,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, color=INK, fontsize=10.2, fontweight="bold")
    ax.set_xlim(-0.34, 3.24)
    ax.set_ylim(76.2, 102.2)
    ax.set_yticks([80, 85, 90, 95, 100])
    ax.set_yticklabels([f"{v}%" for v in [80, 85, 90, 95, 100]], color=INK, fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Training Examples per Class", color=INK, fontsize=11.5, fontweight="bold", labelpad=10)
    ax.set_ylabel("MNIST Test Accuracy (%)", color=INK, fontsize=11.5, fontweight="bold", labelpad=10)
    ax.legend(loc="lower right", bbox_to_anchor=(0.985, 0.045), facecolor=BG, edgecolor=SPINE, labelcolor=INK, fontsize=10.5, framealpha=0.96, borderpad=0.75, handlelength=2.4)

    plt.subplots_adjust(left=0.10, right=0.965, top=0.955, bottom=0.145)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_path}")


def make_ood_robustness_plot(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.2, 6.3), dpi=220)
    fig.patch.set_facecolor(BG)
    _style_axes(ax, grid_axis="y")

    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    x_labels = ["MNIST\n(Clean)", "Rotate", "Stroke\nWidth", "Scale +\nShift", "Real USPS\nZip Codes", "325 Unseen\nWild Fonts"]

    z_v5 = [99.82, 99.22, 99.05, 99.65, 97.91, 99.58]
    z_v3 = [99.69, 98.22, 98.38, 99.64, 97.76, 98.97]
    ecaps = [99.69, 98.17, 97.45, 98.10, 92.13, 89.85]
    byerly_x = np.array([0.0, 1.0, 2.0, 3.0, 5.0])
    byerly_y = [99.57, 99.03, 98.37, 96.43, 86.49]

    ax.axvline(0.48, color="#cbd5e1", linestyle=":", linewidth=1.5, zorder=2)
    ax.text(0.42, 85.4, "Clean", color=MUTED, fontsize=9.3, fontweight="bold", ha="right", va="bottom")
    ax.text(0.54, 85.4, "Zero-Shot Out-of-Distribution →", color=MUTED, fontsize=9.3, fontweight="bold", ha="left", va="bottom")

    ax.fill_between(x, ecaps, z_v5, color=GREEN_DARK, alpha=0.06, zorder=1)
    ax.plot(x, z_v5, "-*", color=GREEN_DARK, linewidth=3.4, markersize=14.0, markeredgecolor=BG, markeredgewidth=1.1, zorder=6, label="Zebra-v5 (Ours)")
    ax.plot(x, z_v3, "-o", color=GREEN_LITE, linewidth=2.6, markersize=8.8, markeredgecolor=BG, markeredgewidth=1.5, zorder=5, label="Zebra-v3 (Ours)")
    ax.plot(x, ecaps, "--s", color=RED_ALT, linewidth=2.6, markersize=8.5, markeredgecolor=BG, markeredgewidth=1.5, zorder=4, label="Efficient-CapsNet")
    ax.plot(byerly_x, byerly_y, ":D", color=RED_DARK, linewidth=2.5, markersize=8.2, markeredgecolor=BG, markeredgewidth=1.5, zorder=4, label="Byerly-style HVC (Raw Pixels)")

    ax.annotate("99.8%", (0.0, 99.82), xytext=(0, 10), textcoords="offset points", ha="center", va="bottom", color=GREEN_DARK, fontsize=9.8, fontweight="bold")
    ax.annotate("99.7%", (3.0, 99.65), xytext=(0, 10), textcoords="offset points", ha="center", va="bottom", color=GREEN_DARK, fontsize=9.8, fontweight="bold")
    ax.annotate("96.4%", (3.0, 96.43), xytext=(0, -16), textcoords="offset points", ha="center", va="top", color=RED_DARK, fontsize=9.6, fontweight="bold")
    ax.annotate("97.9%", (4.0, 97.91), xytext=(0, 10), textcoords="offset points", ha="center", va="bottom", color=GREEN_DARK, fontsize=10.0, fontweight="bold")
    ax.annotate("92.1%", (4.0, 92.13), xytext=(12, 3), textcoords="offset points", ha="left", va="bottom", color=RED_ALT, fontsize=9.8, fontweight="bold")
    ax.annotate("99.6%", (5.0, 99.58), xytext=(0, 10), textcoords="offset points", ha="center", va="bottom", color=GREEN_DARK, fontsize=10.4, fontweight="bold")
    ax.annotate("89.9%", (5.0, 89.85), xytext=(-14, -8), textcoords="offset points", ha="right", va="top", color=RED_ALT, fontsize=9.8, fontweight="bold")
    ax.annotate("86.5%", (5.0, 86.49), xytext=(0, -16), textcoords="offset points", ha="center", va="top", color=RED_DARK, fontsize=10.0, fontweight="bold")

    ax.annotate("", xy=(4.00, 97.45), xytext=(4.00, 92.55), arrowprops=dict(arrowstyle="<->", color=GREEN_DARK, lw=1.9), zorder=7)
    ax.text(4.10, 95.3, "3.8× fewer\nerrors", color=GREEN_DARK, fontsize=9.7, fontweight="bold", ha="left", va="center", linespacing=1.2, zorder=8)

    ax.annotate("", xy=(5.10, 99.45), xytext=(5.10, 90.00), arrowprops=dict(arrowstyle="<->", color=GREEN_DARK, lw=2.0), zorder=7)
    ax.text(5.19, 94.7, "24× fewer\nfont errors", color=GREEN_DARK, fontsize=10.3, fontweight="bold", ha="left", va="center", linespacing=1.2, zorder=8)

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, color=INK, fontsize=10.0, fontweight="bold")
    ax.set_xlim(-0.35, 5.92)
    ax.set_ylim(84.4, 101.6)
    ax.set_yticks([85, 90, 95, 100])
    ax.set_yticklabels([f"{v}%" for v in [85, 90, 95, 100]], color=INK, fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Evaluation Shift (Zero-Shot)", color=INK, fontsize=11.5, fontweight="bold", labelpad=10)
    ax.set_ylabel("Test Accuracy (%)", color=INK, fontsize=11.5, fontweight="bold", labelpad=10)
    ax.legend(loc="lower left", bbox_to_anchor=(0.015, 0.115), facecolor=BG, edgecolor=SPINE, labelcolor=INK, fontsize=10.2, framealpha=0.96, borderpad=0.72, handlelength=2.4)

    plt.subplots_adjust(left=0.095, right=0.965, top=0.955, bottom=0.145)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    make_clean_white_pareto(RESULTS_DIR / "sota_verification_audit.json", ASSETS_DIR / "pareto_frontier.png")
    make_data_efficiency_plot(ASSETS_DIR / "data_efficiency.png")
    make_ood_robustness_plot(ASSETS_DIR / "ood_robustness.png")
