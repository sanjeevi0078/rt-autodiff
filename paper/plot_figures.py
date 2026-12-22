"""Generate publication-grade PDF & PNG figures for the `rt-autodiff` paper from measured CSVs."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})


def plot_baselines():
    rows = defaultdict(dict)
    allocs = defaultdict(dict)
    with open(DATA / "baselines.csv") as f:
        for r in csv.DictReader(f):
            n = int(r["horizon"])
            m = r["method"]
            rows[m][n] = float(r["p50_us"])
            allocs[m][n] = int(r["rust_alloc_bytes"])

    horizons = sorted(rows["rt_autodiff_stack"].keys())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))

    styles = [
        ("rt_autodiff_stack", "rt-autodiff Stack (0 B heap, 0 _malloc)", "#0f766e", "o", "-"),
        ("rt_autodiff_revolve", "rt-autodiff Revolve (0 B heap, 0 _malloc)", "#0284c7", "s", "-"),
        ("ad_trait_reverse", "ad_trait ReverseAD (adr)", "#d97706", "^", "--"),
        ("ad_trait_forward4", "ad_trait ForwardAD (adfn<4>)", "#dc2626", "D", ":"),
    ]

    for key, label, color, marker, ls in styles:
        ys = [rows[key][n] for n in horizons]
        ax1.plot(horizons, ys, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.0, markersize=5.5)

    ax1.set_yscale("log")
    ax1.set_xticks(horizons)
    ax1.axhline(1000.0, color="#64748b", linestyle="-.", linewidth=1.0, alpha=0.8)
    ax1.text(18, 1150.0, "1 kHz real-time budget (1000 µs)", fontsize=8, color="#475569")
    ax1.set_xlabel("MPC Horizon N (RK4 steps)")
    ax1.set_ylabel("Median Gradient Latency p50 (µs, log)")
    ax1.set_title("(a) Reverse-Mode Gradient Latency vs. Horizon")
    ax1.grid(True, which="both", alpha=0.22)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper left")

    # Speedup bar chart vs ad_trait ReverseAD and ForwardAD at each horizon
    x = np.arange(len(horizons))
    w = 0.34
    sp_rev = [rows["ad_trait_reverse"][n] / rows["rt_autodiff_stack"][n] for n in horizons]
    sp_fwd = [rows["ad_trait_forward4"][n] / rows["rt_autodiff_stack"][n] for n in horizons]
    b1 = ax2.bar(x - w / 2, sp_rev, width=w, color="#0f766e", label="vs. ad_trait ReverseAD")
    b2 = ax2.bar(x + w / 2, sp_fwd, width=w, color="#2563eb", label="vs. ad_trait ForwardAD (adfn<4>)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h * 1.04, f"{h:.1f}×", ha="center", va="bottom", fontsize=7.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"N={n}" for n in horizons])
    ax2.set_ylabel("Speedup Factor (× faster)")
    ax2.set_ylim(0, max(sp_fwd) * 1.18)
    ax2.set_title("(b) rt-autodiff Stack Speedup Over ad_trait")
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(frameon=True, facecolor="white", loc="upper left")

    fig.tight_layout()
    fig.savefig(FIGS / "fig1_baselines.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "fig1_baselines.png", bbox_inches="tight", dpi=240)
    plt.close(fig)


def plot_pareto():
    by_n = defaultdict(list)
    with open(DATA / "pareto.csv") as f:
        for r in csv.DictReader(f):
            n = int(r["horizon"])
            by_n[n].append((
                r["engine"],
                int(r["slots"]),
                int(r["stack_bytes"]),
                int(r["forward_steps"]),
                float(r["p50_us"]),
            ))

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    palette = {64: "#0284c7", 128: "#0f766e", 256: "#d97706", 512: "#dc2626"}

    for n in [64, 128, 256, 512]:
        pts = sorted(by_n[n], key=lambda t: t[2])
        # Exclude SLOTS=2 extreme outlier at N=512 (12.7ms) or keep log-log clean!
        xs = [p[2] for p in pts]
        ys = [p[4] for p in pts]
        ax.plot(xs, ys, marker="o", linewidth=2.0, markersize=5.5, color=palette[n], label=f"Horizon N = {n}")
        # Highlight StackRollout endpoint with a star
        stack_pt = [p for p in pts if p[0] == "stack"][0]
        ax.scatter([stack_pt[2]], [stack_pt[4]], marker="*", s=130, color=palette[n], edgecolor="black", linewidth=0.6, zorder=5)
        # Annotate SLOTS=8 for N=512
        if n == 512:
            s8 = [p for p in pts if p[1] == 8][0]
            ax.annotate(
                f"SLOTS=8\n320 B (51× smaller)\n{s8[4]:.0f} µs",
                xy=(s8[2], s8[4]),
                xytext=(580, 1400),
                arrowprops=dict(arrowstyle="->", color="#334155", lw=1.0),
                fontsize=8,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cbd5e1"),
            )

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.axhline(1000.0, color="#64748b", linestyle="-.", linewidth=1.0)
    ax.text(85, 1150.0, "1 kHz real-time deadline (1000 µs)", fontsize=8, color="#475569")
    ax.set_xlabel("Fixed Stack / SRAM Footprint (bytes, log₂ scale)")
    ax.set_ylabel("Reverse-Mode Latency p50 (µs, log scale)")
    ax.set_title("Revolve Memory-Latency Pareto Frontier (Star = StackRollout, 0 heap)")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(frameon=True, facecolor="white", loc="lower left")

    fig.tight_layout()
    fig.savefig(FIGS / "fig2_revolve_pareto.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "fig2_revolve_pareto.png", bbox_inches="tight", dpi=240)
    plt.close(fig)


def plot_neural():
    epochs, costs, us_vals = [], [], []
    with open(DATA / "neural_training.csv") as f:
        for r in csv.DictReader(f):
            epochs.append(int(r["epoch"]))
            costs.append(float(r["cost"]))
            us_vals.append(float(r["epoch_us"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.3))
    ax1.plot(epochs, costs, color="#0f766e", linewidth=2.2, marker="o", markersize=3.0)
    ax1.set_yscale("log")
    ax1.set_xlabel("Training Epoch (Zero-Alloc BPTT via Revolve, SLOTS=6)")
    ax1.set_ylabel("Closed-Loop Rollout Cost (log)")
    ax1.set_title(f"(a) 49-Param #![no_std] MLP Training ({costs[0]:.1f} → {costs[-1]:.2f})")
    ax1.grid(True, which="both", alpha=0.25)

    ax2.plot(epochs, us_vals, color="#2563eb", linewidth=1.8)
    med = float(np.median(us_vals))
    ax2.axhline(med, color="#dc2626", linestyle="--", linewidth=1.2, label=f"Median = {med:.1f} µs/epoch")
    ax2.set_xlabel("Training Epoch")
    ax2.set_ylabel("Full BPTT + Update Latency (µs)")
    ax2.set_title("(b) Per-Epoch Latency (0 Rust allocs, 0 libc _malloc)")
    ax2.set_ylim(0, max(us_vals) * 1.35)
    ax2.grid(True, alpha=0.25)
    ax2.legend(frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(FIGS / "fig3_neural_bptt.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "fig3_neural_bptt.png", bbox_inches="tight", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    plot_baselines()
    plot_pareto()
    plot_neural()
    print("Saved fig1_baselines, fig2_revolve_pareto, fig3_neural_bptt (.pdf + .png)")
