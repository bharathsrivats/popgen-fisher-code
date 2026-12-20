#!/usr/bin/env python3
"""
make_stationary_figure.py
=========================
Figure 1 of Srivats (Theory in Biosciences, R2): stationary laws of the Wright-Fisher
model with symmetric mutation, in the centered coordinate V and in the Fisher-Rao arc
length s = arcsin V, together with the scale coordinates u_alpha, alpha = 2 theta - 1.

Simulation (discrete model): N = 500 diploids (2N = 1000 genes); per generation,
symmetric mutation at rate mu/2 in each direction (total rate mu, theta = 2 N mu),
followed by binomial sampling of 2N genes. Every replicate starts at p = 1/2. Because
the initial law and the dynamics are both symmetric under p -> 1 - p, the odd spectral
modes vanish identically; the slowest even mode decays at rate 1/(2N) + 2 mu per
generation, so the burn-in of T = 6000 generations is at least 9 relaxation times (exactly 9
for the smallest theta used). R = 40000 independent replicates per theta; the state at
generation T is recorded.

Outputs: ../figs/fig1_stationary.pdf/.png and ../out/stationary_check.json
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import beta as beta_dist, chi2
from scipy.special import hyp2f1

plt.rcParams.update({
    "text.usetex": False,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.formatter.use_mathtext": True,
    "font.size": 8,
    "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.7,
    "axes.edgecolor": "black",
    "xtick.color": "black", "ytick.color": "black",
    "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "xtick.direction": "out", "ytick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False,
})

THETAS = [0.25, 0.5, 1.0, 2.0]
COL = {0.25: "#0072B2", 0.5: "#B3360B", 1.0: "#000000", 2.0: "#6A2C91"}   # dark, high-contrast; also distinguished by line style
LS = {0.25: (0, (1, 1.4)), 0.5: (0, (5, 2)), 1.0: "-", 2.0: (0, (5, 1.6, 1, 1.6))}  # dotted, dashed, solid, dash-dot
N, T, R, SEED = 500, 6000, 40000, 20261111
NBINS = 40


def simulate(theta, rng):
    mu = theta / (2 * N)
    u = mu / 2.0
    p = np.full(R, 0.5)
    for _ in range(T):
        pm = p * (1 - u) + (1 - p) * u
        p = rng.binomial(2 * N, pm) / (2.0 * N)
    return p


def discrete_stationary(theta):
    """Exact stationary distribution of the discrete chain (mutation then binomial sampling)."""
    from scipy.special import gammaln
    mu = theta / (2 * N)
    u = mu / 2.0
    n = 2 * N
    i = np.arange(n + 1)
    pm = (i / n) * (1 - u) + (1 - i / n) * u          # strictly inside (0,1) for theta > 0
    k = np.arange(n + 1)
    logc = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    P = np.exp(logc[None, :] + k[None, :] * np.log(pm)[:, None] + (n - k)[None, :] * np.log1p(-pm)[:, None])
    P /= P.sum(axis=1, keepdims=True)
    A = P.T - np.eye(n + 1)
    A[-1, :] = 1.0
    rhs = np.zeros(n + 1); rhs[-1] = 1.0
    pi = np.linalg.solve(A, rhs)
    assert np.all(pi > -1e-12) and abs(pi.sum() - 1) < 1e-10 and np.max(np.abs(pi @ P - pi)) < 1e-12
    return np.clip(pi, 0, None)


def main():
    rng = np.random.default_rng(SEED)
    edgesV = np.linspace(-1, 1, NBINS + 1)
    edgesS = np.linspace(-np.pi / 2, np.pi / 2, NBINS + 1)
    sims, checks = {}, {}
    import os, sys
    reuse = "--reuse" in sys.argv
    for th in THETAS:
        fn = f"../out/stationary_samples_theta{th}.npy"
        if reuse and os.path.exists(fn):
            p = np.load(fn)
        else:
            p = simulate(th, rng)
            np.save(fn, p)
        V = 2 * p - 1
        s = np.arcsin(V)
        sims[th] = (V, s)
        # theoretical bin probabilities from Beta(theta, theta) on p
        PV = np.diff(beta_dist.cdf((edgesV + 1) / 2, th, th))
        PS = np.diff(beta_dist.cdf((1 + np.sin(edgesS)) / 2, th, th))
        cV = np.histogram(V, bins=edgesV)[0]
        cS = np.histogram(s, bins=edgesS)[0]
        # include the boundary atoms V = +-1 in the end bins (np.histogram already includes the right edge)
        out = {}
        pid = discrete_stationary(th)                      # exact stationary law of the discrete chain
        states = np.arange(2 * N + 1) / (2.0 * N)
        Vst = 2 * states - 1
        DV = np.histogram(Vst, bins=edgesV, weights=pid)[0]
        DS = np.histogram(np.arcsin(Vst), bins=edgesS, weights=pid)[0]
        for name, c, P, D in (("V", cV, PV, DV), ("s", cS, PS, DS)):
            E = R * D
            keep = E >= 5
            chi = float(np.sum((c[keep] - E[keep]) ** 2 / E[keep]))
            df = int(keep.sum()) - 1
            out[name] = dict(chi2_vs_discrete=chi, df=df, p_value_vs_discrete=float(chi2.sf(chi, df)),
                             tv_discrete_vs_diffusion=float(0.5 * np.sum(np.abs(D - P))),
                             max_abs_dev_sim_vs_discrete=float(np.max(np.abs(c / R - D))))
        out["frac_at_boundary"] = float(np.mean((p == 0) | (p == 1)))
        checks[str(th)] = out
        print(f"theta={th}: sim vs exact discrete law: chi2(V)={out['V']['chi2_vs_discrete']:.1f} (df {out['V']['df']}) "
              f"p={out['V']['p_value_vs_discrete']:.3f}; chi2(s)={out['s']['chi2_vs_discrete']:.1f} (df {out['s']['df']}) "
              f"p={out['s']['p_value_vs_discrete']:.3f}; TV(discrete, diffusion) V-bins {out['V']['tv_discrete_vs_diffusion']:.4f} "
              f"s-bins {out['s']['tv_discrete_vs_diffusion']:.4f}; at boundary {out['frac_at_boundary']:.4f}", flush=True)

    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.75), gridspec_kw=dict(wspace=0.5))
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.36)
    vv = np.linspace(-0.999, 0.999, 801)
    ss = np.linspace(-np.pi / 2 + 1e-3, np.pi / 2 - 1e-3, 801)
    cV = 0.5 * (edgesV[1:] + edgesV[:-1])
    cS = 0.5 * (edgesS[1:] + edgesS[:-1])
    for th in THETAS:
        lw = 1.8 if th in (0.5, 1.0) else 1.4
        # (a) density in V
        dens = beta_dist.pdf((vv + 1) / 2, th, th) / 2
        axes[0].plot(vv, dens, color=COL[th], lw=lw, ls=LS[th], zorder=2)
        hV = np.histogram(sims[th][0], bins=edgesV)[0] / (R * np.diff(edgesV))
        axes[0].plot(cV[1:-1], hV[1:-1], "o", ms=2.6, color=COL[th], mec="white", mew=0.4, zorder=3)
        # (b) density in arc length s
        dS = beta_dist.pdf((1 + np.sin(ss)) / 2, th, th) * np.cos(ss) / 2
        axes[1].plot(ss, dS, color=COL[th], lw=lw, ls=LS[th], zorder=2)
        hS = np.histogram(sims[th][1], bins=edgesS)[0] / (R * np.diff(edgesS))
        axes[1].plot(cS[1:-1], hS[1:-1], "o", ms=2.6, color=COL[th], mec="white", mew=0.4, zorder=3)
        # (c) scale coordinate u_alpha, alpha = 2 theta - 1, u'(V) = (1 - V^2)^(-theta)
        vfine = np.linspace(-0.99999, 0.99999, 4001)
        u = vfine * hyp2f1(0.5, th, 1.5, vfine ** 2)     # = int_0^V (1 - v^2)^(-theta) dv
        axes[2].plot(vfine, u, color=COL[th], lw=lw, ls=LS[th])

    ax = axes[0]
    ax.set_xlim(-1, 1); ax.set_ylim(0, 1.6)
    ax.set_xlabel(r"centred frequency $V = 2p-1$")
    ax.set_ylabel(r"stationary density of $V$")
    ax = axes[1]
    ax.set_xlim(-np.pi / 2, np.pi / 2); ax.set_ylim(0, 1.0)
    ax.set_xticks([-np.pi / 2, 0, np.pi / 2]); ax.set_xticklabels([r"$-\pi/2$", r"$0$", r"$\pi/2$"])
    ax.set_xlabel("Fisher-Rao arc length\n" + r"$s = \arcsin V$")
    ax.set_ylabel(r"stationary density of $s$")
    ax = axes[2]
    ax.set_xlim(-1, 1); ax.set_ylim(-3.2, 3.2)
    ax.set_xlabel(r"centred frequency $V$")
    ax.set_ylabel("scale ($\\alpha$-affine)\ncoordinate $u_\\alpha(V)$")
    ax.axhline(np.pi / 2, color="#8a8a8a", lw=0.5, zorder=0); ax.axhline(-np.pi / 2, color="#8a8a8a", lw=0.5, zorder=0)
    labels = {0.25: r"$\theta=1/4$ ($\alpha=-1/2$)", 0.5: r"$\theta=1/2$ ($\alpha=0$)", 1.0: r"$\theta=1$ ($\alpha=1$)", 2.0: r"$\theta=2$ ($\alpha=3$)"}
    handles = [plt.Line2D([], [], color=COL[th], ls=LS[th], lw=1.8 if th in (0.5, 1.0) else 1.4, label=labels[th]) for th in THETAS]
    handles.append(plt.Line2D([], [], ls="none", marker="o", ms=3.5, color="black", label=r"simulation"))
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 0.0), handlelength=3.2, columnspacing=1.6)
    # in-panel legend entries (replace the former annotations, which crossed curves)
    axes[0].legend(handles=[plt.Line2D([], [], color=COL[1.0], ls=LS[1.0], lw=1.8, label=r"$\theta=1$:" + "\n" + r"uniform in $V$")],
                   loc="upper center", bbox_to_anchor=(0.5, 1.0), fontsize=8, handlelength=1.6, borderaxespad=0.1)
    axes[1].legend(handles=[plt.Line2D([], [], color=COL[0.5], ls=LS[0.5], lw=1.8, label=r"$\theta=1/2$: uniform" + "\n" + r"in $s$ (Jeffreys law)")],
                   loc="upper center", bbox_to_anchor=(0.5, 1.0), fontsize=8, handlelength=1.6, borderaxespad=0.1)
    axes[2].text(-0.97, np.pi / 2 + 0.12, r"$\pi/2$", fontsize=8, color="black", ha="left")
    for ax, L in zip(axes, "abc"):
        ax.tick_params(labelsize=8)
        ax.text(0.0, 1.03, L.join("()"), transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")
    fig.savefig("../figs/fig1_stationary.pdf", bbox_inches="tight")
    fig.savefig("../figs/fig1_stationary.png", bbox_inches="tight", dpi=220)
    with open("../out/stationary_check.json", "w") as fh:
        json.dump(dict(N=N, T=T, R=R, seed=SEED, nbins=NBINS, checks=checks), fh, indent=1)
    print("figure written")


if __name__ == "__main__":
    main()
