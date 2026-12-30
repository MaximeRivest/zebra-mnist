"""Regenerate the clean white Pareto Frontier plot from results/sota_verification_audit.json."""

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


def make_clean_white_pareto(audit_json: Path, out_path: Path) -> None:
    with open(audit_json) as f:
        audit = json.load(f)

    rows = {r["name"]: r for r in audit["comparison_table"]}

    BG = "#ffffff"
    INK = "#0f172a"
    MUTED = "#64748b"
    GRID = "#e2e8f0"
    SPINE = "#cbd5e1"
    GREEN = "#059669"
    RED = "#dc2626"
    CEIL = "#475569"

    fig, ax = plt.subplots(figsize=(11.2, 6.3), dpi=220)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)
    ax.spines["left"].set_linewidth(1.2)
    ax.spines["bottom"].set_linewidth(1.2)

    ax.set_xscale("log")
    ax.set_xlim(220.0, 42_000.0)
    ax.set_ylim(99.670, 99.866)
    ax.grid(True, which="major", color=GRID, linestyle="-", linewidth=0.85, alpha=0.95)
    ax.set_axisbelow(True)

    # MNIST Label-Noise Ceiling (~15 verified mislabeled digits)
    ax.axhspan(99.85, 99.866, color="#f1f5f9", alpha=0.9, zorder=1)
    ax.axhline(99.85, color=CEIL, linestyle=":", linewidth=1.5, alpha=0.85, zorder=2)
    ax.text(
        245.0, 99.854,
        "MNIST label-noise ceiling (~15 mislabeled test digits)",
        color=CEIL, fontsize=9.5, fontweight="bold", ha="left", va="bottom", zorder=3,
    )

    # Published MNIST SOTA (Red)
    sota_keys = [
        "Efficient-CapsNet Single (Mazzia '21)",
        "An et al. M5 Single (2020, 5x5 CNN)",
        "Byerly HVC Single (2021, 3-branch)",
        "Efficient-CapsNet ~16x Ens (Mazzia '21)",
    ]
    sf_x = [rows[k]["b1_us"] for k in sota_keys]
    sf_y = [rows[k]["mnist_acc"] for k in sota_keys]
    ax.plot(sf_x, sf_y, "--", color=RED, linewidth=2.6, alpha=0.92, zorder=4, label="Published MNIST SOTA")
    ax.scatter(sf_x, sf_y, s=110, marker="s", color=RED, edgecolors=BG, linewidths=1.8, zorder=6)

    # Ours (Green)
    z_v3 = rows["ZebraField-v3 Single (14.5k C99)"]
    z_v5 = rows["ZebraHVC-v5 Cascade (LIVE C99+PT)"]
    ax.plot(
        [z_v3["b1_us"], z_v5["b1_us"]],
        [z_v3["mnist_acc"], z_v5["mnist_acc"]],
        "-", color=GREEN, linewidth=3.8, zorder=5, label="Ours",
    )
    ax.scatter([z_v3["b1_us"]], [z_v3["mnist_acc"]], s=120, marker="o", color=GREEN, edgecolors=BG, linewidths=1.8, zorder=7)
    ax.scatter([z_v5["b1_us"]], [z_v5["mnist_acc"]], s=480, marker="o", color=GREEN, alpha=0.14, linewidths=0, zorder=6)
    ax.scatter([z_v5["b1_us"]], [z_v5["mnist_acc"]], s=260, marker="*", color=GREEN, edgecolors=BG, linewidths=1.3, zorder=8)

    byerly = rows["Byerly HVC Single (2021, 3-branch)"]
    ec_ens = rows["Efficient-CapsNet ~16x Ens (Mazzia '21)"]
    ec_1 = rows["Efficient-CapsNet Single (Mazzia '21)"]
    an_m5 = rows["An et al. M5 Single (2020, 5x5 CNN)"]

    speedup = byerly["b1_us"] / z_v5["b1_us"]
    ax.annotate(
        "", xy=(z_v5["b1_us"] * 1.14, 99.826), xytext=(byerly["b1_us"] * 0.88, 99.826),
        arrowprops=dict(arrowstyle="<->", color=GREEN, lw=2.0), zorder=7,
    )
    ax.text(
        np.sqrt(z_v5["b1_us"] * byerly["b1_us"]), 99.8315,
        f"{speedup:.1f}× faster", color=GREEN, fontsize=11.0, fontweight="bold", ha="center", va="bottom", zorder=8,
    )

    ax.annotate(f"Zebra-v5\n{z_v5['mnist_acc']:.2f}% · {z_v5['b1_us']:.0f} µs", (z_v5["b1_us"], z_v5["mnist_acc"]),
                xytext=(-12, 14), textcoords="offset points", ha="right", va="bottom", color=GREEN, fontsize=10.5, fontweight="bold", linespacing=1.25)
    ax.annotate(f"Zebra-v3\n{z_v3['mnist_acc']:.2f}% · {z_v3['b1_us']:.0f} µs", (z_v3["b1_us"], z_v3["mnist_acc"]),
                xytext=(12, -2), textcoords="offset points", ha="left", va="center", color=GREEN, fontsize=9.8, fontweight="bold", linespacing=1.25)
    ax.annotate(f"Efficient-CapsNet\n{ec_1['mnist_acc']:.2f}% · {ec_1['b1_us']/1000:.1f} ms", (ec_1["b1_us"], ec_1["mnist_acc"]),
                xytext=(12, -6), textcoords="offset points", ha="left", va="top", color=RED, fontsize=9.6, fontweight="bold", linespacing=1.25)
    ax.annotate(f"An et al. (M5)\n{an_m5['mnist_acc']:.2f}% · {an_m5['b1_us']/1000:.1f} ms", (an_m5["b1_us"], an_m5["mnist_acc"]),
                xytext=(12, -6), textcoords="offset points", ha="left", va="top", color=RED, fontsize=9.6, fontweight="bold", linespacing=1.25)
    ax.annotate(f"Byerly HVC\n{byerly['mnist_acc']:.2f}% · {byerly['b1_us']/1000:.1f} ms", (byerly["b1_us"], byerly["mnist_acc"]),
                xytext=(10, -14), textcoords="offset points", ha="left", va="top", color=RED, fontsize=9.6, fontweight="bold", linespacing=1.25)
    ax.annotate(f"Efficient-CapsNet Ensemble\n{ec_ens['mnist_acc']:.2f}% · {ec_ens['b1_us']/1000:.1f} ms", (ec_ens["b1_us"], ec_ens["mnist_acc"]),
                xytext=(0, -16), textcoords="offset points", ha="center", va="top", color=RED, fontsize=9.6, fontweight="bold", linespacing=1.25)

    xticks = [300, 600, 1_000, 2_000, 5_000, 10_000, 25_000]
    ax.set_xticks(xticks)
    ax.set_xticklabels(["300 µs", "600 µs", "1 ms", "2 ms", "5 ms", "10 ms", "25 ms"], color=INK, fontsize=10.2, fontweight="bold")
    ax.tick_params(axis="x", which="minor", bottom=False)
    ax.tick_params(axis="both", colors=MUTED, length=4)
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


if __name__ == "__main__":
    make_clean_white_pareto(RESULTS_DIR / "sota_verification_audit.json", ASSETS_DIR / "pareto_frontier.png")
