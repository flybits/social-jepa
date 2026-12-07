#!/usr/bin/env python3
"""Generate the paper's data figures.

The plotted values are hardcoded below, transcribed from the evaluation
output JSONs. Writes PDFs to figures/ at the repository root.

Usage:
    python scripts/generate_paper_figures.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

# Colors from Paul Tol's bright, vibrant and muted qualitative schemes, plus greys
C = {
    "sjepa":         "#4477AA",
    "genwm":         "#EE7733",
    "opt":           "#CC3311",
    "opt350":        "#882255",
    "finetuned_rep": "#228833",
    "reconwm":       "#AA3377",
    "oracle":        "#888888",
    "meanrev":       "#BBBBBB",
    "random":        "#AAAAAA",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.5,
    "lines.markersize": 5,
    "patch.linewidth": 0.6,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.3,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "pdf.fonttype": 42,  # TrueType for editability
    "ps.fonttype": 42,
})


K_RANGE = np.arange(1, 6)

# T1 multi-step R² (5-seed mean ± std)
SJEPA = {
    "mean": np.array([0.128, 0.106, 0.086, 0.068, 0.053]),
    "std":  np.array([0.004, 0.003, 0.002, 0.002, 0.002]),
}
GENWM_TEXT = {
    "mean": np.array([0.033, 0.022, 0.008, 0.000, -0.009]),
    "std":  np.array([0.006, 0.003, 0.004, 0.005, 0.004]),
}
GENWM_INT = {
    "mean": np.array([0.074, 0.066, 0.058, 0.051, 0.045]),
    "std":  np.array([0.015, 0.011, 0.010, 0.010, 0.010]),
}
# Finetuned-Rep
FINETUNED_REP = {
    "mean": np.array([0.121, 0.077, 0.043, 0.015, -0.011]),
    "std":  np.array([0.014, 0.023, 0.029, 0.037, 0.045]),
}
OPT_TEXT = {
    "mean": np.array([0.044, 0.033, 0.024, 0.015, 0.006]),
    "std":  np.array([0.006, 0.004, 0.002, 0.005, 0.003]),
}
OPT_INT = {
    "mean": np.array([0.055, 0.058, 0.058, 0.058, 0.056]),
    "std":  np.array([0.013, 0.012, 0.009, 0.007, 0.007]),
}
# OPT-350M (5-seed mean ± std, alpha=10k)
OPT350_TEXT = {
    "mean": np.array([0.045, 0.030, 0.022, 0.013, 0.003]),
    "std":  np.array([0.004, 0.004, 0.006, 0.005, 0.005]),
}
OPT350_INT = {
    "mean": np.array([0.066, 0.049, 0.041, 0.035, 0.029]),
    "std":  np.array([0.010, 0.016, 0.013, 0.013, 0.013]),
}
# ReconWM
RECONWM = {
    "mean": np.array([-0.607, -0.710, -0.787, -0.876, -0.973]),
    "std":  np.array([0.343, 0.423, 0.442, 0.473, 0.513]),
}

# Oracle baselines (single deterministic, id_test)
ORACLE_K5 = 0.941
MEANREV_K5 = 0.300

# Alpha tradeoff (5-seed mean)
ALPHA_VALS = [1, 10, 100, 1000, 10000, 100000]
ALPHA_DATA = {
    1:      np.array([0.081, 0.089, 0.077, 0.063, 0.048]),
    10:     np.array([0.104, 0.099, 0.083, 0.067, 0.051]),
    100:    np.array([0.128, 0.106, 0.086, 0.068, 0.053]),
    1000:   np.array([0.131, 0.105, 0.083, 0.065, 0.049]),
    10000:  np.array([0.118, 0.092, 0.068, 0.049, 0.034]),
    100000: np.array([0.096, 0.069, 0.046, 0.027, 0.010]),
}

# OOD R² (5-seed mean)
OOD_SHIFTS = ["ID-test", "Delay", "Threshold", "Rare", "Family", "Noise"]
# Deployable methods only; GenWM internal probes are not plotted.
OOD_DATA_K5 = {
    "Social-\nJEPA":  [0.053, 0.084, 0.057, 0.036, 0.053, -0.001],
    "FT-\nRep":       [-0.011, 0.022, -0.009, -0.010, 0.021, -0.077],
    "GenWM\nGPT-2":   [-0.009, -0.011, -0.022, -0.036, -0.026, -0.049],
    "OPT-\n125M":     [0.006, 0.012, 0.001, -0.010, 0.002, -0.049],
    "OPT-\n350M":     [0.003, 0.002, -0.007, -0.026, -0.011, -0.041],
}
OOD_DATA_K1 = {
    "Social-\nJEPA":  [0.128, 0.150, 0.128, 0.105, 0.099, 0.065],
    "FT-\nRep":       [0.121, 0.148, 0.113, 0.106, 0.101, 0.019],
    "GenWM\nGPT-2":   [0.033, 0.062, 0.050, 0.023, 0.022, 0.057],
    "OPT-\n125M":     [0.044, 0.040, 0.034, -0.002, 0.007, 0.021],
    "OPT-\n350M":     [0.045, 0.040, 0.036, -0.000, 0.009, 0.021],
}

# Collapse diagnostics (effective rank)
COLLAPSE_STEPS = ["Enc", "k=1", "k=2", "k=3", "k=4", "k=5"]
COLLAPSE = {
    "Social-JEPA": [23.1, 21.7, 20.0, 19.1, 18.3, 17.8],
    "ReconWM":    [27.1, 30.5, 22.0, 21.0, 20.6, 20.4],
    "Finetuned-Rep": [11.4, 10.4, 9.6, 9.3, 9.0, 8.9],
}
RANDOM_RANK = 37.6

# KODIS selectivity (ΔR² over confound baseline)
KODIS_TRAITS = [
    "SVI-relationship", "SVI-process", "Honor",
    "SVI-self", "SVI-instrumental", "Face", "Dignity",
]
KODIS = {
    "JEPA":     [0.032, 0.025, 0.017, 0.011, 0.011, 0.005, 0.001],
    "Backbone": [0.038, 0.030, 0.028, 0.015, 0.011, 0.012, 0.007],
    "SimCSE":   [0.024, 0.026, 0.016, 0.015, 0.015, 0.001, 0.002],
}
KODIS_STD = [0.006, 0.005, 0.004, 0.003, 0.002, 0.001, 0.001]

# Horizon sweep (seed 42, cooperative)
HORIZON_H = [5, 10, 15, 20]
HORIZON_SJEPA = [0.832, 0.791, 0.703, 0.755]
HORIZON_FINETUNED_REP = [0.450, 0.410, 0.441, 0.491]

# Latency in ms, from eval_efficiency.py output (data/lid1k_v1/efficiency_results_*.json).
# Rollout: K=5 autoregressive steps at batch size 1 (jepa.rollout_bs1, genwm.multistep_bs1).
# CEM step: one CEM planning call, 256 candidates × 5 iterations, horizon 5 (jepa.cem_step,
# genwm.theoretical_cem_ms).
EFF_ROLLOUT_SJEPA = 0.43
EFF_ROLLOUT_GPT2 = 500.1
EFF_ROLLOUT_OPT125 = 461.3
EFF_ROLLOUT_OPT350 = 1016.4
EFF_CEM_SJEPA = 5.65
EFF_CEM_GPT2 = 679_024
EFF_CEM_OPT125 = 628_028
EFF_CEM_OPT350 = 971_945


# Multi-step forecast quality and bottleneck decomposition (two panels)
def fig_multistep_decay():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(5.5, 2.15),
        gridspec_kw={"width_ratios": [0.9, 1.1], "wspace": 0.22},
    )

    # Panel (a): multi-step R² decay curves
    def plot_line(ax, k, data, color, label, marker="o", ls="-", zorder=3, ms=3.0):
        ax.plot(k, data["mean"], marker=marker, ls=ls, color=color,
                label=label, markersize=ms, zorder=zorder)
        if "std" in data and data["std"] is not None:
            ax.fill_between(k, data["mean"] - data["std"],
                           data["mean"] + data["std"],
                           color=color, alpha=0.15, zorder=zorder - 1)

    # Social-JEPA and GenWM text-decoded lines (solid)
    plot_line(ax1, K_RANGE, SJEPA, C["sjepa"], "Social-JEPA", "o", "-", zorder=5)
    plot_line(ax1, K_RANGE, GENWM_TEXT, C["genwm"], "GenWM GPT-2 (text)", "s", "-", zorder=3)
    plot_line(ax1, K_RANGE, OPT_TEXT, C["opt"], "GenWM OPT-125M (text)", "D", "-", zorder=3)
    plot_line(ax1, K_RANGE, OPT350_TEXT, C["opt350"], "GenWM OPT-350M (text)", "p", "-", zorder=3)
    # Ablation (dashed, thinner)
    ax1.plot(K_RANGE, FINETUNED_REP["mean"], marker="^", ls="--", color=C["finetuned_rep"],
             label="Finetuned-Rep", markersize=3.0, lw=1.0, zorder=3, alpha=0.7)
    ax1.fill_between(K_RANGE, FINETUNED_REP["mean"] - FINETUNED_REP["std"], FINETUNED_REP["mean"] + FINETUNED_REP["std"],
                     color=C["finetuned_rep"], alpha=0.08, zorder=2)

    ax1.axhline(0, color="black", ls=":", lw=0.5, alpha=0.5, zorder=1)

    # k=1 ratio bracket (Social-JEPA vs GenWM GPT-2 text), labeled on its left
    y_sjepa_k1, y_genwm_k1 = SJEPA["mean"][0], GENWM_TEXT["mean"][0]
    mid_y = (y_sjepa_k1 + y_genwm_k1) / 2
    bx = 1.48
    ax1.plot([bx, bx], [y_genwm_k1, y_sjepa_k1], color="#777777", lw=0.7, zorder=1)
    ax1.plot([bx - 0.06, bx + 0.06], [y_sjepa_k1, y_sjepa_k1], color="#777777", lw=0.7, zorder=1)
    ax1.plot([bx - 0.06, bx + 0.06], [y_genwm_k1, y_genwm_k1], color="#777777", lw=0.7, zorder=1)
    ax1.text(bx - 0.10, mid_y, r"$3.9\times$", fontsize=5.5, fontweight="bold",
             color="#444444", ha="right", va="center")

    # Oracle and MeanRev k=5 R² are above the y-range, so they are printed as text
    ax1.text(5.4, 0.145, f"Oracle: {ORACLE_K5:.2f}", fontsize=5, color=C["oracle"],
             ha="right", va="top", style="italic")
    ax1.text(5.4, 0.135, f"MeanRev: {MEANREV_K5:.2f}", fontsize=5, color=C["meanrev"],
             ha="right", va="top", style="italic")
    ax1.text(3.0, -0.064, r"ReconWM: $R^2{=}{-}0.61$ at $k{=}1$ (off chart)",
             fontsize=5.5, color=C["reconwm"], ha="center", va="top", fontweight="bold")

    ax1.set_xlabel("Rollout horizon $k$", fontsize=7)
    ax1.set_ylabel("Multi-step probe $R^2$", fontsize=7)
    ax1.set_xticks(K_RANGE)
    ax1.set_xlim(0.7, 5.5)
    ax1.set_ylim(-0.08, 0.155)
    ax1.tick_params(labelsize=5.5)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.9, edgecolor="none",
               fontsize=4.2, handlelength=1.5, bbox_to_anchor=(0.0, 0.06))
    ax1.set_title("(a) World model paradigm comparison", fontsize=8, fontweight="bold", loc="left", pad=4, x=-0.02)

    # Panel (b): bottleneck decomposition bars
    # Three model pairs per horizon: GPT-2 | OPT-125M | OPT-350M
    # Each pair = hatched internal bar + solid text bar
    bar_w = 0.11
    pair_gap = 0.02  # gap within a pair (internal vs text)
    group_gap = 0.06  # gap between model pairs
    x = np.arange(1, 6)

    # Total width of 3 pairs: 3*(2*bar_w + pair_gap) + 2*group_gap
    total_w = 3 * (2 * bar_w + pair_gap) + 2 * group_gap
    start = -total_w / 2  # left edge of leftmost bar

    # GPT-2 pair (leftmost)
    g_int = start
    g_txt = start + bar_w + pair_gap
    # OPT-125M pair (middle)
    o_int = g_txt + bar_w + group_gap
    o_txt = o_int + bar_w + pair_gap
    # OPT-350M pair (rightmost)
    o3_int = o_txt + bar_w + group_gap
    o3_txt = o3_int + bar_w + pair_gap

    # Social-JEPA line first (so it's index 0 in legend)
    ax2.plot(x, SJEPA["mean"], "o-", color=C["sjepa"], markersize=3.0, lw=1.5,
             label="Social-JEPA", zorder=5)

    ax2.bar(x + g_int + bar_w/2, GENWM_INT["mean"], bar_w, color=C["genwm"],
            label="GenWM GPT-2 (int.)", edgecolor="#BB5500", linewidth=0.6,
            hatch="////", alpha=0.85, zorder=3)
    ax2.bar(x + g_txt + bar_w/2, GENWM_TEXT["mean"], bar_w, color=C["genwm"],
            label="GenWM GPT-2 (text)", edgecolor="white", linewidth=0.3, zorder=3)
    ax2.bar(x + o_int + bar_w/2, OPT_INT["mean"], bar_w, color=C["opt"],
            label="GenWM OPT-125M (int.)", edgecolor="#992200", linewidth=0.6,
            hatch="////", alpha=0.85, zorder=3)
    ax2.bar(x + o_txt + bar_w/2, OPT_TEXT["mean"], bar_w, color=C["opt"],
            label="GenWM OPT-125M (text)", edgecolor="white", linewidth=0.3, zorder=3)
    ax2.bar(x + o3_int + bar_w/2, OPT350_INT["mean"], bar_w, color=C["opt350"],
            label="GenWM OPT-350M (int.)", edgecolor="#661144", linewidth=0.6,
            hatch="////", alpha=0.85, zorder=3)
    ax2.bar(x + o3_txt + bar_w/2, OPT350_TEXT["mean"], bar_w, color=C["opt350"],
            label="GenWM OPT-350M (text)", edgecolor="white", linewidth=0.3, zorder=3)

    ax2.axhline(0, color="black", ls=":", lw=0.5, alpha=0.5, zorder=1)

    # Signal-lost percentages at k=1, k=2, and k=5 (k=3, k=4 readable from bars)
    gpt2_mid = lambda ki: ki + (g_int + g_txt) / 2 + bar_w / 2
    opt_mid = lambda ki: ki + (o_int + o_txt) / 2 + bar_w / 2
    opt3_mid = lambda ki: ki + (o3_int + o3_txt) / 2 + bar_w / 2

    # k=1: horizontal labels above internal bars
    ax2.text(gpt2_mid(x[0]), GENWM_INT["mean"][0] + 0.005, "56%",
             fontsize=3.8, color="#BB5500", ha="center", va="bottom", fontweight="bold")
    ax2.text(opt_mid(x[0]), OPT_INT["mean"][0] + 0.005, "20%",
             fontsize=3.8, color="#992200", ha="center", va="bottom", fontweight="bold")
    ax2.text(opt3_mid(x[0]), OPT350_INT["mean"][0] + 0.005, "32%",
             fontsize=3.8, color="#661144", ha="center", va="bottom", fontweight="bold")

    # k=2: above internal bars
    ax2.text(gpt2_mid(x[1]), GENWM_INT["mean"][1] + 0.005, "67%",
             fontsize=3.8, color="#BB5500", ha="center", va="bottom", fontweight="bold")
    ax2.text(opt_mid(x[1]), OPT_INT["mean"][1] + 0.005, "43%",
             fontsize=3.8, color="#992200", ha="center", va="bottom", fontweight="bold")
    ax2.text(opt3_mid(x[1]), OPT350_INT["mean"][1] + 0.005, "39%",
             fontsize=3.8, color="#661144", ha="center", va="bottom", fontweight="bold")

    # k=5: staggered above bars to avoid overlap with each other and SJEPA line
    ax2.text(gpt2_mid(x[4]), 0.064, ">100%",
             fontsize=3.8, color="#BB5500", ha="center", va="bottom", fontweight="bold")
    ax2.text(opt_mid(x[4]), 0.057, "89%",
             fontsize=3.8, color="#992200", ha="center", va="bottom", fontweight="bold")
    ax2.text(opt3_mid(x[4]), OPT350_INT["mean"][4] + 0.005, "91%",
             fontsize=3.8, color="#661144", ha="center", va="bottom", fontweight="bold")

    ax2.set_xlabel("Rollout horizon $k$", fontsize=7)
    ax2.set_xticks(x)
    ax2.set_xlim(0.45, 5.55)
    ax2.set_ylim(-0.02, 0.145)
    ax2.tick_params(labelsize=5.5)
    # Legend: SJEPA is index 0, then bars in plot order (GPT-2 int/text, 125M int/text, 350M int/text)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9, edgecolor="none",
               fontsize=4.2, ncol=1, handlelength=1.2, labelspacing=0.3)
    ax2.set_title("(b) Bottleneck decomposition", fontsize=8, fontweight="bold", loc="left", pad=4, x=-0.02)

    fig.savefig(FIGURES_DIR / "multistep_decay.pdf")
    plt.close(fig)
    print(f"  Saved: {FIGURES_DIR / 'multistep_decay.pdf'}")


def fig_ood_heatmap():
    methods = list(OOD_DATA_K1.keys())
    data_k1 = np.array([OOD_DATA_K1[m] for m in methods]).T  # shifts x methods
    data_k5 = np.array([OOD_DATA_K5[m] for m in methods]).T

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 1.50),
                                    gridspec_kw={"wspace": 0.06})

    vmax = 0.16  # one color scale for both panels

    for ax, data, k_label, show_ylabel in [
        (ax1, data_k1, "$k{=}1$", True),
        (ax2, data_k5, "$k{=}5$", False),
    ]:
        im = ax.imshow(data, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")

        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, fontsize=7, rotation=0, linespacing=1.1)
        ax.set_yticks(range(len(OOD_SHIFTS)))
        ax.tick_params(top=True, bottom=False, labeltop=True, labelbottom=False)

        for i in range(len(OOD_SHIFTS)):
            for j in range(len(methods)):
                val = data[i, j]
                color = "white" if abs(val) > vmax * 0.5 else "black"
                sign = "+" if val > 0 else ""
                ax.text(j, i, f"{sign}{val:.3f}", ha="center", va="center",
                        fontsize=6, color=color, fontweight="medium")

        # Horizontal line separating ID from OOD
        ax.axhline(0.5, color="black", lw=1.0, zorder=5)
        ax.set_title(f"({['a', 'b'][0 if show_ylabel else 1]}) {k_label}",
                     fontsize=8.5, fontweight="bold", pad=4)

        if show_ylabel:
            ax.set_yticklabels(OOD_SHIFTS, fontsize=7.5)
        else:
            ax.set_yticklabels([])

    cbar = fig.colorbar(im, ax=[ax1, ax2], shrink=0.82, pad=0.03, extend="both")
    cbar.solids.set_edgecolor("face")
    cbar.ax.set_rasterized(True)       # rasterize entire colorbar to kill arrow-body seam
    cbar.set_label("Multi-step $R^2$", fontsize=7.5)
    cbar.ax.tick_params(labelsize=6.5)

    fig.tight_layout(rect=[0, 0, 0.87, 1.0])
    fig.savefig(FIGURES_DIR / "ood_heatmap.pdf", dpi=300)
    plt.close(fig)
    print(f"  Saved: {FIGURES_DIR / 'ood_heatmap.pdf'}")


def fig_alpha_tradeoff():
    fig, ax = plt.subplots(figsize=(3.5, 2.5))

    blues = plt.cm.Blues(np.linspace(0.25, 0.95, len(ALPHA_VALS)))

    for i, alpha in enumerate(ALPHA_VALS):
        lw = 2.2 if alpha == 100 else 1.2
        marker = "o" if alpha == 100 else ""
        ms = 4 if alpha == 100 else 0
        label = rf"$\alpha$={alpha}" + (" (chosen)" if alpha == 100 else "")
        ax.plot(K_RANGE, ALPHA_DATA[alpha], color=blues[i], lw=lw,
                marker=marker, markersize=ms, label=label, zorder=5 if alpha == 100 else 3)

    ax.axhline(0, color="black", ls=":", lw=0.5, alpha=0.5)
    ax.set_xlabel("Rollout horizon $k$")
    ax.set_ylabel("Multi-step probe $R^2$")
    ax.set_xticks(K_RANGE)
    ax.legend(fontsize=6, frameon=True, framealpha=0.9, edgecolor="none",
              loc="upper right", ncol=2)
    ax.set_title("Regularization\u2013horizon tradeoff", fontsize=9, fontweight="bold")

    fig.savefig(FIGURES_DIR / "alpha_tradeoff.pdf")
    plt.close(fig)
    print(f"  Saved: {FIGURES_DIR / 'alpha_tradeoff.pdf'}")


def fig_planning_efficiency():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(5.5, 2.2),
        gridspec_kw={"wspace": 0.4},
    )

    # Panel (a): planning horizon sweep
    ax1.plot(HORIZON_H, HORIZON_SJEPA, "o-", color=C["sjepa"], label="Social-JEPA",
             markersize=6, zorder=5)
    ax1.plot(HORIZON_H, HORIZON_FINETUNED_REP, "^--", color=C["finetuned_rep"], label="Finetuned-Rep",
             markersize=6, zorder=4)
    ax1.axhline(0, color="black", ls=":", lw=0.5, alpha=0.5)

    ax1.set_xlabel("Planning horizon $H$")
    ax1.set_ylabel("Normalised improvement (NI)")
    ax1.set_xticks(HORIZON_H)
    ax1.set_ylim(-0.05, 1.0)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.9, edgecolor="none")
    ax1.set_title("(a) Planning quality vs. horizon", fontsize=9, fontweight="bold", loc="left")

    # Panel (b): latency per model, log scale
    categories = ["Rollout\n($K{=}5$)", "CEM step"]
    sjepa_vals  = [EFF_ROLLOUT_SJEPA,  EFF_CEM_SJEPA]
    gpt2_vals   = [EFF_ROLLOUT_GPT2,   EFF_CEM_GPT2]
    opt125_vals = [EFF_ROLLOUT_OPT125, EFF_CEM_OPT125]
    opt350_vals = [EFF_ROLLOUT_OPT350, EFF_CEM_OPT350]

    x = np.arange(len(categories))
    w = 0.18
    ax2.bar(x - 1.5*w, sjepa_vals,  w, color=C["sjepa"],  label="Social-JEPA", edgecolor="white", linewidth=0.3)
    ax2.bar(x - 0.5*w, gpt2_vals,   w, color=C["genwm"],  label="GPT-2",       edgecolor="white", linewidth=0.3)
    ax2.bar(x + 0.5*w, opt125_vals, w, color=C["opt"],    label="OPT-125M",    edgecolor="white", linewidth=0.3)
    ax2.bar(x + 1.5*w, opt350_vals, w, color=C["opt350"], label="OPT-350M",    edgecolor="white", linewidth=0.3)

    # ~1 s turn-taking threshold (Stivers et al. 2009)
    ax2.axhline(1000, color="#888888", linestyle="--", linewidth=0.7, zorder=0)
    ax2.text(1.35, 1300, r"$\sim$1s (Stivers et al.)",
             fontsize=5.5, color="black", ha="right", va="bottom", style="italic")

    ax2.set_yscale("log")
    ax2.set_ylabel("Latency (ms)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories, fontsize=7)
    ax2.set_ylim(0.1, 50_000_000)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor="none",
               fontsize=5.5, ncol=1, handlelength=1.0, handletextpad=0.4)
    ax2.set_title("(b) Computational cost", fontsize=9, fontweight="bold", loc="left")

    # Per-bar absolute time labels (rendered as plain text, not LaTeX, to avoid \, issues)
    # Social-JEPA (small bars near bottom)
    ax2.text(0 - 1.5*w, sjepa_vals[0] * 2.0, "0.4 ms",
             ha="center", fontsize=5.5, color=C["sjepa"], fontweight="bold")
    ax2.text(1 - 1.5*w, sjepa_vals[1] * 2.0, "5.7 ms",
             ha="center", fontsize=5.5, color=C["sjepa"], fontweight="bold")
    # GenWM rollout labels (ms); OPT-125M is close to GPT-2 and not labeled
    rollout_label_y = opt350_vals[0] * 1.5
    ax2.text(0 - 0.5*w, rollout_label_y, "500 ms",  ha="center", fontsize=5.5, color=C["genwm"],  fontweight="bold")
    ax2.text(0 + 1.5*w, rollout_label_y, "1016 ms", ha="center", fontsize=5.5, color=C["opt350"], fontweight="bold")
    # GenWM CEM labels (s); OPT-125M is close to GPT-2 and not labeled
    ax2.text(1 - 0.7*w, gpt2_vals[1]   * 2.5, "679 s",   ha="center", fontsize=5.5, color=C["genwm"],  fontweight="bold")
    ax2.text(1 + 1.7*w, opt350_vals[1] * 2.5, "972 s",   ha="center", fontsize=5.5, color=C["opt350"], fontweight="bold")

    fig.savefig(FIGURES_DIR / "planning_efficiency.pdf")
    plt.close(fig)
    print(f"  Saved: {FIGURES_DIR / 'planning_efficiency.pdf'}")


def fig_collapse_rank():
    fig, ax = plt.subplots(figsize=(3.2, 2.5))

    x = np.arange(len(COLLAPSE_STEPS))

    ax.plot(x, COLLAPSE["Social-JEPA"], "o-", color=C["sjepa"], label="Social-JEPA",
            markersize=5, zorder=5)
    ax.plot(x, COLLAPSE["ReconWM"], "D-", color=C["reconwm"], label="ReconWM",
            markersize=5, zorder=4)
    ax.plot(x, COLLAPSE["Finetuned-Rep"], "^-", color=C["finetuned_rep"], label="Finetuned-Rep",
            markersize=5, zorder=4)
    ax.axhline(RANDOM_RANK, color=C["random"], ls="--", lw=1.0, alpha=0.7, zorder=2,
               label=f"Random ({RANDOM_RANK})")

    # ReconWM rank jump at k=1
    ax.annotate("rank jumps\n(instability)",
                xy=(1, COLLAPSE["ReconWM"][1]), xytext=(2.5, 33),
                fontsize=6, color=C["reconwm"], ha="center",
                arrowprops=dict(arrowstyle="->", color=C["reconwm"], lw=0.8))

    ax.set_xlabel("Rollout step")
    ax.set_ylabel("Effective rank")
    ax.set_xticks(x)
    ax.set_xticklabels(COLLAPSE_STEPS, fontsize=7)
    ax.set_ylim(5, 42)
    ax.legend(loc="right", bbox_to_anchor=(1.0, 0.7),
              frameon=True, framealpha=0.9, edgecolor="none", fontsize=6.5)
    ax.set_title("Representational collapse diagnostics", fontsize=9, fontweight="bold")

    fig.savefig(FIGURES_DIR / "collapse_rank.pdf")
    plt.close(fig)
    print(f"  Saved: {FIGURES_DIR / 'collapse_rank.pdf'}")


def fig_kodis_selectivity():
    fig, ax = plt.subplots(figsize=(3.5, 2.8))

    y = np.arange(len(KODIS_TRAITS))
    h = 0.22

    ax.barh(y + h, KODIS["Backbone"], h, color="#888888", label="Backbone",
            edgecolor="white", linewidth=0.3)
    ax.barh(y, KODIS["JEPA"], h, color=C["sjepa"], label="JEPA (5-seed)",
            edgecolor="white", linewidth=0.3,
            xerr=KODIS_STD, error_kw=dict(lw=0.5, capsize=1.5, capthick=0.5))
    ax.barh(y - h, KODIS["SimCSE"], h, color=C["finetuned_rep"], label="SimCSE",
            edgecolor="white", linewidth=0.3)

    # Dashed separator below the first five traits: the four dynamics-mapped
    # traits and SVI-self
    ax.axhline(4.5, color="#AAAAAA", ls="--", lw=0.8)
    ax.text(0.001, 3.9, "dynamics-\nmapped", fontsize=5.5, color="#999999",
            ha="left", va="bottom", style="italic", transform=ax.get_yaxis_transform())
    ax.text(0.001, 5.1, "non-\ndynamics", fontsize=5.5, color="#999999",
            ha="left", va="top", style="italic", transform=ax.get_yaxis_transform())

    ax.set_yticks(y)
    ax.set_yticklabels(KODIS_TRAITS, fontsize=7)
    ax.set_xlabel(r"$\Delta R^2$ over confound baseline")
    ax.invert_yaxis()
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, edgecolor="none", fontsize=6.5)
    ax.set_title("KODIS trait recovery (selectivity gradient)", fontsize=9, fontweight="bold")

    fig.savefig(FIGURES_DIR / "kodis_selectivity.pdf")
    plt.close(fig)
    print(f"  Saved: {FIGURES_DIR / 'kodis_selectivity.pdf'}")


if __name__ == "__main__":
    print("Generating paper figures...")
    print()
    print("Main text:")
    fig_multistep_decay()
    fig_ood_heatmap()
    print()
    print("Appendix:")
    fig_alpha_tradeoff()
    fig_planning_efficiency()
    fig_collapse_rank()
    fig_kodis_selectivity()
    print()
    print(f"All figures saved to {FIGURES_DIR}/")
