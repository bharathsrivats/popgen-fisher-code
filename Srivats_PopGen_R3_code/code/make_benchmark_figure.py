#!/usr/bin/env python3
"""
make_benchmark_figure.py
========================
Figure 2 of Srivats (Theory in Biosciences, R2), from ../out/benchmark_results.json
(produced by run_benchmark.py). No simulation is run here.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans", "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.formatter.use_mathtext": True, "font.size": 8, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.7, "axes.edgecolor": "black",
    "xtick.color": "black", "ytick.color": "black",
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})

# categorical slots in fixed order; colors darkened for print, each estimator also has its own marker and line style
EST = [("PK", "Pollak $F_k$ (Fisher-weighted)", "#0B4F9E", "o"),
       ("NT", "Nei-Tajima $F_c$", "#B3360B", "s"),
       ("JR", "Jorde-Ryman $F_s'$", "#00714D", "^"),
       ("PKx", "$F_k$, exact accumulation", "#7A5200", "D"),
       ("ML_flat", "likelihood, flat prior", "#A0235E", "v"),
       ("ML_oracle", "likelihood, true initial law", "#000000", "P")]
LSTY = {"PK": "-", "NT": "--", "JR": "-.", "PKx": ":", "ML_flat": (0, (5, 1.5, 1, 1.5, 1, 1.5)), "ML_oracle": (0, (1, 1))}

res = json.load(open("../out/benchmark_results.json"))
A = res["A"]["results"]
B = res["B"]["results"]
NeA = [50, 100, 250, 500, 1000]

fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.8), gridspec_kw=dict(wspace=0.5, width_ratios=[1, 1, 0.9]))
fig.subplots_adjust(left=0.08, right=0.99, bottom=0.36)
off = {k: f for (k, *_), f in zip(EST, np.linspace(0.90, 1.10, len(EST)))}

ax = axes[0]
for key, lab, col, mk in EST:
    m = np.array([100 * A[str(n)][key]["median_rel_bias"] for n in NeA])
    lo = np.array([100 * A[str(n)][key]["mrb_lo"] for n in NeA])
    hi = np.array([100 * A[str(n)][key]["mrb_hi"] for n in NeA])
    x = np.array(NeA) * off[key]
    ax.errorbar(x, m, yerr=[m - lo, hi - m], fmt=mk, ls=LSTY[key], color=col, ms=4, lw=1.0 if key != "PK" else 1.6,
                elinewidth=0.8, capsize=0, mec="white", mew=0.5)
ax.axhline(0, color="#8a8a8a", lw=0.6, zorder=0)
ax.set_xscale("log"); ax.set_xticks(NeA); ax.set_xticklabels([str(n) for n in NeA])
ax.minorticks_off()
ax.set_xlabel(r"true $N_e$ (regime A)")
ax.set_ylabel(r"median relative bias of $\hat N_e$ (%)")

ax = axes[1]
for key, lab, col, mk in EST:
    r = np.array([A[str(n)][key]["rel_rmse_phi"] / A[str(n)]["_bounds"]["crb_exact"] for n in NeA])
    lo = np.array([A[str(n)][key]["rr_lo"] / A[str(n)]["_bounds"]["crb_exact"] for n in NeA])
    hi = np.array([A[str(n)][key]["rr_hi"] / A[str(n)]["_bounds"]["crb_exact"] for n in NeA])
    x = np.array(NeA) * off[key]
    ax.errorbar(x, r, yerr=[r - lo, hi - r], fmt=mk, ls=LSTY[key], color=col, ms=4, lw=1.0 if key != "PK" else 1.6,
                elinewidth=0.8, capsize=0, mec="white", mew=0.5)
ax.axhline(1, color="black", lw=0.7, zorder=0)
ax.text(1050, 0.945, "exact Cram\u00e9r-Rao\nbound = 1", fontsize=8, color="black", ha="right", va="top")
ax.set_xscale("log"); ax.set_xticks(NeA); ax.set_xticklabels([str(n) for n in NeA]); ax.minorticks_off()
ax.set_ylim(0.80, 1.5)
ax.set_xlabel(r"true $N_e$ (regime A)")
ax.set_ylabel(r"RMSE of $1/\hat N_e$ relative to the bound")

ax = axes[2]
NeB = [50, 200]
w = 0.12
for j, (key, lab, col, mk) in enumerate(EST):
    for i, n in enumerate(NeB):
        s = B[str(n)][key]
        m, lo, hi = 100 * s["median_rel_bias"], 100 * s["mrb_lo"], 100 * s["mrb_hi"]
        xpos = i + (j - 2.5) * w
        ax.errorbar([xpos], [m], yerr=[[m - lo], [hi - m]], fmt=mk, color=col, ms=4.5, elinewidth=0.8,
                    mec="white", mew=0.5)
ax.axhline(0, color="#8a8a8a", lw=0.6, zorder=0)
ax.set_xticks([0, 1]); ax.set_xticklabels([r"$N_e=50$", r"$N_e=200$"])
ax.set_xlim(-0.6, 1.6)
ax.set_ylabel(r"median relative bias (%)")
ax.set_xlabel("regime B (rare alleles)")

handles = [plt.Line2D([], [], color=c, marker=mk, ms=4.5, ls=LSTY[k], lw=1.6 if k == "PK" else 1.0, mec="white", mew=0.5, label=l)
           for k, l, c, mk in EST]
fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, 0.0),
           handlelength=3.4, columnspacing=1.6)
for ax, L in zip(axes, "abc"):
    ax.tick_params(labelsize=8)
    ax.text(0.0, 1.03, L.join("()"), transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")
fig.savefig("../figs/fig2_benchmark.pdf", bbox_inches="tight")
fig.savefig("../figs/fig2_benchmark.png", bbox_inches="tight", dpi=220)
print("figure 2 written")
