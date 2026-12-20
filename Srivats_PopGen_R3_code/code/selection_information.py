#!/usr/bin/env python3
"""
selection_information.py
========================
Section 6 of Srivats (Theory in Biosciences, R2): Fisher information about selection.

Model. Discrete diploid Wright-Fisher population with 2*Ne gene copies. Genic selection acts
before sampling: with fitness 1 + sigma for the focal allele, p' = p(1 + sigma)/(1 + sigma p),
and the next generation is Binomial(2 Ne, p')/(2 Ne). Scaled coefficient gamma = 2 Ne sigma.
(In the code the scaled coefficient is called gam; S0 and St are sample sizes, as in Section 5.)

What is computed (all exact in the discrete model; no random numbers are used):
 (1) Figure 3a: the Fisher information about gamma carried by the whole census history of one
     locus, by the chain rule sum_t E_gamma[i(p_t)], where i(p) = 2Ne (dp'/dgamma)^2 / (p'(1-p'))
     is the information of one binomial generation, evaluated with the fundamental matrix of the
     transient states. It is compared with the diffusion value (u_gamma(p0) - p0)/gamma,
     u_gamma Kimura's fixation probability, for p0 = 0.5, 0.2, 0.05 (Ne = 100).
 (2) Table S4 and Figure 3b: the Fisher information about gamma at gamma = 0 retained by the
     two-sample temporal design of Section 5 (regimes A and B), from the exact joint law of the
     two sample counts and its exact derivative dA/dgamma = E[(p_t - p_0) 1{counts}] (the score
     of the census path at gamma = 0 is p_t - p_0, Proposition 5), compared with the census bound
     E[h0](1 - lambda^t), h0 = p0(1 - p0), lambda = 1 - 1/(2 Ne), and with the closed-form lower
     bound (1 - lambda^t)/[(1 - lambda^t)(1 - 1/(2 St)) + kappa] given by the linear statistic
     y - x (Remark 8). The cross information with Ne is reported as a correlation (it vanishes
     for these symmetric initial laws).

Writes ../out/selection_information.json, ../tex/table_selection.tex and
../figs/fig3_selection.pdf/png. Run time: about 20 s on a two-core machine.
"""
import json
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from wf_temporal import _binom_rows, _wf_matrix, init_quadrature, joint_table


def sel_matrix(Ne, gam):
    """Wright-Fisher transition matrix with genic selection, scaled coefficient gam = 2 Ne sigma."""
    n = 2 * Ne
    g = np.arange(n + 1) / n
    sig = gam / (2.0 * Ne)
    return _binom_rows(n, g * (1 + sig) / (1 + sig * g))


def per_generation_info(Ne, gam):
    """Fisher information about gamma of one binomial generation, as a function of the census count."""
    n = 2 * Ne
    g = np.arange(n + 1) / n
    sig = gam / (2.0 * Ne)
    pp = g * (1 + sig) / (1 + sig * g)
    dpp = g * (1 - g) / (2.0 * Ne) / (1 + sig * g) ** 2
    out = np.zeros(n + 1)
    m = (pp > 0) & (pp < 1)
    out[m] = n * dpp[m] ** 2 / (pp[m] * (1 - pp[m]))
    return out


def total_info_discrete(Ne, gam, j0):
    """Fisher information about gamma in the whole census history from count j0 (chain rule and
    the fundamental matrix of the transient states 1..2Ne-1)."""
    n = 2 * Ne
    Q = sel_matrix(Ne, gam)[1:n, 1:n]
    e = np.zeros(n - 1)
    e[j0 - 1] = 1.0
    visits = np.linalg.solve((np.eye(n - 1) - Q).T, e)      # expected visits to each transient state
    return float(visits @ per_generation_info(Ne, gam)[1:n])


def total_info_diffusion(gam, p0):
    """E_gamma <p>_inf = (u_gamma(p0) - p0)/gamma, with the limit p0(1 - p0) at gamma = 0."""
    if abs(gam) < 1e-12:
        return p0 * (1 - p0)
    u = np.expm1(-2 * gam * p0) / np.expm1(-2 * gam)
    return float((u - p0) / gam)


def linear_retention(Ne, t, S0, St):
    """Closed-form lower bound on the retained fraction: information in the linear statistic y - x,
    Cov(y - x, p_t - p_0)^2 / Var(y - x), divided by the census bound (Remark 8)."""
    d = 1 - (1 - 1 / (2.0 * Ne)) ** t
    kappa = 1 / (2.0 * S0) + 1 / (2.0 * St)
    return d / (d * (1 - 1 / (2.0 * St)) + kappa)


def two_sample_tables(Ne, t, S0, St, init, lo=0.1, hi=0.9, Q=400):
    """Exact joint pmf A of the sample counts (a, b) at gamma = 0 and its exact gamma-derivative
    dA/dgamma = E[(p_t - p_0) 1{a, b}]; also E[h0] under the initial law."""
    n = 2 * Ne
    g = np.arange(n + 1) / n
    Bt = _binom_rows(2 * St, g)
    W, W1 = Bt.copy(), g[:, None] * Bt
    if t > 1:
        M = _wf_matrix(Ne)
        for _ in range(t - 1):
            W = M @ W
            W1 = M @ W1
        del M
    pq, wq = init_quadrature(init, lo, hi, Q)
    B0 = _binom_rows(2 * S0, pq)
    C1 = _binom_rows(n, pq)
    H, H1 = C1 @ W, C1 @ W1
    A = (B0 * wq[:, None]).T @ H
    dA = (B0 * wq[:, None]).T @ (H1 - pq[:, None] * H)
    return A, dA, float(np.sum(wq * pq * (1 - pq)))


def two_sample_information(Ne, t, S0, St, init, lo=0.1, hi=0.9, Q=400):
    A, dG, Eh0 = two_sample_tables(Ne, t, S0, St, init, lo, hi, Q)
    h = max(1, int(round(0.01 * Ne)))
    dN = (joint_table(Ne + h, t, S0, St, init, lo, hi, Q) - joint_table(Ne - h, t, S0, St, init, lo, hi, Q)) / (2.0 * h)
    m = A > 1e-300
    Igg = float(np.sum(dG[m] ** 2 / A[m]))
    INN = float(np.sum(dN[m] ** 2 / A[m]))
    INg = float(np.sum(dN[m] * dG[m] / A[m]))
    bound = Eh0 * (1 - (1 - 1 / (2.0 * Ne)) ** t)
    return dict(I_gg=Igg, census_bound=bound, retained=Igg / bound,
                retained_linear_lower=linear_retention(Ne, t, S0, St), sd_floor_per_locus=1 / np.sqrt(Igg),
                corr_N_g=INg / np.sqrt(Igg * INN), Eh0=Eh0, table_mass=float(A.sum()))


if __name__ == "__main__":
    t_start = time.time()
    out = {"model": "genic selection p' = p(1+sigma)/(1+sigma p), gamma = 2 Ne sigma"}

    # (1) whole-history information, discrete (Ne = 100) and diffusion
    Ne_h = 100
    P0 = [0.5, 0.2, 0.05]
    G_line = np.linspace(-10, 10, 401)
    G_pts = [-8.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 8.0]
    hist = {}
    for p0 in P0:
        j0 = int(round(p0 * 2 * Ne_h))
        hist[str(p0)] = dict(
            gamma_line=G_line.tolist(),
            diffusion=[total_info_diffusion(gm, p0) for gm in G_line],
            gamma_points=G_pts,
            discrete=[total_info_discrete(Ne_h, gm, j0) for gm in G_pts])
    out["whole_history"] = dict(Ne=Ne_h, by_p0=hist)
    grid_p = np.linspace(0.0005, 0.9995, 1999)
    sup = 0.0
    for gm in np.concatenate([-np.logspace(-4, 2, 400)[::-1], np.logspace(-4, 2, 400)]):
        u = np.expm1(-2 * gm * grid_p) / np.expm1(-2 * gm)
        sup = max(sup, float(((u - grid_p) / gm).max()))
    out["whole_history"]["sup_over_p0_gamma"] = sup

    # (2) two-sample design of Section 5
    designs = {"A": dict(init="uniform", t=20, S=100, Ne=[50, 100, 250, 500, 1000]),
               "B": dict(init="beta", t=10, S=25, Ne=[50, 200, 800])}
    two = {}
    for reg, d in designs.items():
        two[reg] = {}
        for Ne in d["Ne"]:
            two[reg][str(Ne)] = two_sample_information(Ne, d["t"], d["S"], d["S"], d["init"])
            r = two[reg][str(Ne)]
            print(f"regime {reg} Ne={Ne:5d}: census bound {r['census_bound']:.6f}  two samples {r['I_gg']:.6f}  "
                  f"retained {r['retained']:.3f} (linear lower bound {r['retained_linear_lower']:.3f})  "
                  f"SD floor per locus {r['sd_floor_per_locus']:.2f}  corr(Ne,gamma) {r['corr_N_g']:+.1e}")
    out["two_sample"] = two
    out["runtime_s"] = time.time() - t_start
    with open("../out/selection_information.json", "w") as fh:
        json.dump(out, fh, indent=1)

    # Table S4 rows
    rows = []
    for reg in ("A", "B"):
        for Ne in designs[reg]["Ne"]:
            r = two[reg][str(Ne)]
            rows.append(f"{reg} & {Ne} & {r['census_bound']:.5f} & {r['I_gg']:.5f} & {r['retained']:.3f} & "
                        f"{r['retained_linear_lower']:.3f} & {r['sd_floor_per_locus']:.1f} \\\\")
    with open("../tex/table_selection.tex", "w") as fh:
        fh.write("\n".join(rows) + "\n")
    print(f"sup over (p0, gamma) of the whole-history information: {sup:.10f}")
    for p0 in P0:
        print(f"p0={p0}: discrete (Ne={Ne_h}) at gamma=0 {hist[str(p0)]['discrete'][4]:.10f}, h0 = {p0 * (1 - p0):.10f}")

    # Figure 3
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans", "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.formatter.use_mathtext": True, "font.size": 8, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.linewidth": 0.7, "axes.edgecolor": "black",
        "xtick.color": "black", "ytick.color": "black",
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    })
    COL = ["#0B4F9E", "#B3360B", "#00714D"]          # dark colors; each series also has its own marker and line style
    MK = ["o", "s", "^"]
    LSV = ["-", "--", "-."]
    INK = "black"
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.7), gridspec_kw=dict(wspace=0.4))
    fig.subplots_adjust(left=0.1, right=0.99, bottom=0.2)
    ax = axes[0]
    for p0, c, mk, lsv in zip(P0, COL, MK, LSV):
        h = hist[str(p0)]
        ax.plot(G_line, h["diffusion"], color=c, lw=1.6, ls=lsv)
        ax.plot(G_pts, h["discrete"], mk, color=c, ms=4.5, mec="white", mew=0.6, zorder=3)
    ax.axhline(0.25, color=INK, lw=0.7, ls=(0, (1, 2)), zorder=0)
    ax.text(9.8, 0.254, r"$1/4$", fontsize=8, color=INK, ha="right", va="bottom")
    for p0, (xl, yl, ha) in {0.5: (1.6, 0.253, "left"), 0.2: (5.2, 0.160, "left"),
                             0.05: (6.0, 0.030, "left")}.items():
        ax.text(xl, yl, rf"$p_0={p0}$", fontsize=8, color=INK, ha=ha, va="bottom")
    ax.set_xlim(-10, 10)
    ax.set_ylim(0, 0.33)
    ax.set_xlabel(r"scaled selection coefficient $\gamma = 2N_e\sigma$")
    ax.set_ylabel("Fisher information about $\\gamma$\n(whole history, one locus)")
    ax.plot([], [], "-", color=INK, lw=1.6, label="diffusion")
    ax.plot([], [], "o", color=INK, ms=4.5, mec="white", mew=0.6, label=r"exact, $N_e=100$")
    ax.legend(loc="upper left", fontsize=8, ncol=1, bbox_to_anchor=(0.0, 1.03), handlelength=1.8, borderaxespad=0.0)

    ax = axes[1]
    for (reg, lab), c, mk, lsv in zip([("A", "regime A"), ("B", "regime B (rare alleles)")], COL, MK, LSV):
        Nes = designs[reg]["Ne"]
        ret = [two[reg][str(n)]["retained"] for n in Nes]
        ax.plot(Nes, ret, mk, color=c, ms=4.5, mec="white", mew=0.6, zorder=3, label=lab)
        Ngrid = np.geomspace(40, 1250, 200)
        d = designs[reg]
        ax.plot(Ngrid, [linear_retention(x, d["t"], d["S"], d["S"]) for x in Ngrid], ls=lsv, color=c, lw=1.3)
    ax.axhline(1.0, color=INK, lw=0.7, ls=(0, (1, 2)), zorder=0)
    ax.text(1050, 1.015, "census bound", fontsize=8, color=INK, ha="right", va="bottom")
    ax.set_xscale("log")
    ax.set_xticks([50, 100, 200, 500, 1000])
    ax.set_xticklabels(["50", "100", "200", "500", "1000"])
    ax.minorticks_off()
    ax.set_ylim(0, 1.12)
    ax.set_xlabel(r"true $N_e$ (designs of Section 5)")
    ax.set_ylabel("fraction of information about $\\gamma$\nretained (two samples)")
    ax.plot([], [], "-", color=INK, lw=1.3, label="closed-form lower bound")
    ax.legend(loc="lower left", fontsize=8, handlelength=1.4, borderaxespad=0.0)
    for a, L in zip(axes, "ab"):
        a.tick_params(labelsize=8)
        a.text(0.0, 1.03, L.join("()"), transform=a.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")
    fig.savefig("../figs/fig3_selection.pdf", bbox_inches="tight")
    fig.savefig("../figs/fig3_selection.png", bbox_inches="tight", dpi=220)
    print(f"figure 3 written; done in {time.time() - t_start:.0f} s")
