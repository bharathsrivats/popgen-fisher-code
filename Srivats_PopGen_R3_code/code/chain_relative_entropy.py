#!/usr/bin/env python3
"""
chain_relative_entropy.py
=========================
Section 6 of Srivats (Theory in Biosciences, R3): the relative entropies of Proposition 6(c), and the
bounds on tests that follow from them, computed exactly for the discrete Wright-Fisher chain.

Model, as in selection_information.py: a diploid population with n = 2 Ne gene copies; genic selection
with fitness 1 + sigma for the focal allele acts before sampling, p' = p(1 + sigma)/(1 + sigma p), and the
next census count is Binomial(n, p'). Scaled coefficient gamma = 2 Ne sigma.

For the census history from p0 = j0/n until absorption, the chain rule for relative entropy gives
    D(P_0 || P_gamma) = E_0     sum_{t < tau} KL( Bin(n, p_t)       || Bin(n, p_t^gamma) ),
    D(P_gamma || P_0) = E_gamma sum_{t < tau} KL( Bin(n, p_t^gamma) || Bin(n, p_t)       ),
where p^gamma = p(1 + sigma)/(1 + sigma p) and KL(Bin(n, a) || Bin(n, b)) = n [a log(a/b) + (1-a) log((1-a)/(1-b))].
Once a boundary is reached both chains stay there, so only the transient states 1..n-1 contribute, and the
expected sums are taken with the fundamental matrix (I - Q)^{-1} of the chain under P_0 or P_gamma.

The diffusion values (Proposition 6(c)) are D(P_0 || P_gamma) = gamma^2 h0 / 2 and
D(P_gamma || P_0) = gamma [phi_gamma(p0) - p0] / 2, with h0 = p0 (1 - p0) and phi_gamma Kimura's fixation probability.
Total variation obeys Pinsker's inequality in either direction, so for L independent replicates
    power - level <= TV <= sqrt( L * min(D01, D10) / 2 ),
and a test of neutrality with level a and power 1 - b against gamma needs L >= 2 (1 - a - b)^2 / min(D01, D10).

Writes ../out/chain_relative_entropy.json and ../tex/table_chain_kl.tex (Online Resource 1, Table S6).
Exact computation; no random numbers. Run time: a few seconds.
"""
import json
import math
import time
import numpy as np
from selection_information import sel_matrix

LEVEL, POWER = 0.05, 0.80


def kl_binom(n, a, b):
    """KL(Bin(n, a) || Bin(n, b)) for arrays a, b in (0, 1)."""
    return n * (a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b)))


def phi(gam, p0):
    """Kimura's fixation probability (1 - exp(-2 gam p0)) / (1 - exp(-2 gam)), equal to p0 at gam = 0."""
    if abs(gam) < 1e-14:
        return p0
    return float(np.expm1(-2 * gam * p0) / np.expm1(-2 * gam))


def chain_kl(Ne, gam, j0):
    """Exact whole-history relative entropies (D01, D10) of the chain from count j0."""
    n = 2 * Ne
    g = np.arange(1, n) / n                          # transient frequencies
    sig = gam / n
    pg = g * (1 + sig) / (1 + sig * g)               # p^gamma
    f01 = kl_binom(n, g, pg)                         # per-generation KL under P_0
    f10 = kl_binom(n, pg, g)                         # per-generation KL under P_gamma
    e = np.zeros(n - 1)
    e[j0 - 1] = 1.0
    Q0 = sel_matrix(Ne, 0.0)[1:n, 1:n]
    Qg = sel_matrix(Ne, gam)[1:n, 1:n]
    v0 = np.linalg.solve((np.eye(n - 1) - Q0).T, e)  # expected visits under P_0
    vg = np.linalg.solve((np.eye(n - 1) - Qg).T, e)  # expected visits under P_gamma
    return float(v0 @ f01), float(vg @ f10)


def diffusion_kl(gam, p0):
    h0 = p0 * (1 - p0)
    return 0.5 * gam ** 2 * h0, 0.5 * gam * (phi(gam, p0) - p0)


def min_replicates(Dmin, level=LEVEL, power=POWER):
    """Smallest integer L with sqrt(L Dmin / 2) >= power - level (necessary for any test)."""
    need = 2.0 * (power - level) ** 2 / Dmin
    return need, int(math.ceil(need - 1e-12))


def main():
    t0 = time.time()
    rows = []
    for Ne in (50, 100, 200, 400):
        n = 2 * Ne
        for p0 in (0.5, 0.2):
            j0 = int(round(p0 * n))
            for gam in (-8.0, -4.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 4.0, 8.0):
                c01, c10 = chain_kl(Ne, gam, j0)
                d01, d10 = diffusion_kl(gam, p0)
                rows.append(dict(Ne=Ne, p0=p0, gamma=gam, chain_D01=c01, chain_D10=c10,
                                 diff_D01=d01, diff_D10=d10,
                                 rel_gap_D01=c01 / d01 - 1, rel_gap_D10=c10 / d10 - 1))
    # replicate numbers at p0 = 1/2, level 5%, power 80%
    reps = []
    for gam in (1.0, 2.0):
        d01, d10 = diffusion_kl(gam, 0.5)
        r_old = min_replicates(d01)
        r_new = min_replicates(min(d01, d10))
        c01, c10 = chain_kl(100, gam, 100)
        r_chain = min_replicates(min(c01, c10))
        reps.append(dict(gamma=gam, diff_D01=d01, diff_D10=d10,
                         L_from_D01=r_old, L_from_min=r_new,
                         chain_Ne100_D01=c01, chain_Ne100_D10=c10, L_chain_Ne100=r_chain,
                         tv_bound_single_min=math.sqrt(min(d01, d10) / 2),
                         tv_bound_single_D01=math.sqrt(d01 / 2)))
    sel = [r for r in rows if r["Ne"] == 100 and abs(r["gamma"]) <= 2]
    out = dict(model="discrete diploid Wright-Fisher chain, genic selection before binomial sampling",
               level=LEVEL, power=POWER, rows=rows, replicates=reps,
               max_abs_rel_gap_Ne100_absgamma_le2=max(max(abs(r["rel_gap_D01"]), abs(r["rel_gap_D10"])) for r in sel),
               max_abs_rel_gap_Ne100_absgamma_le8=max(max(abs(r["rel_gap_D01"]), abs(r["rel_gap_D10"]))
                                                     for r in rows if r["Ne"] == 100),
               runtime_s=round(time.time() - t0, 2))
    with open("../out/chain_relative_entropy.json", "w") as fh:
        json.dump(out, fh, indent=1)

    # Table S6: Ne = 100 and 400, p0 = 1/2, positive and negative gamma
    lines = []
    for Ne in (100, 400):
        lines.append(r"\multicolumn{7}{l}{\emph{$\Ne = %d$, $p_0 = 1/2$}}\\" % Ne)
        for r in rows:
            if r["Ne"] == Ne and r["p0"] == 0.5:
                lines.append("$%+g$ & %.5f & %.5f & %+.2f\\%% & %.5f & %.5f & %+.2f\\%% \\\\" % (
                    r["gamma"], r["chain_D01"], r["diff_D01"], 100 * r["rel_gap_D01"],
                    r["chain_D10"], r["diff_D10"], 100 * r["rel_gap_D10"]))
        if Ne == 100:
            lines.append(r"\addlinespace")
    with open("../tex/table_chain_kl.tex", "w") as fh:
        fh.write("\n".join(lines) + "\n")

    for r in reps:
        print("gamma %+.0f: D01 %.5f D10 %.5f | L(D01) %.3f -> %d | L(min) %.3f -> %d | chain Ne=100 L %.3f -> %d" % (
            r["gamma"], r["diff_D01"], r["diff_D10"], *r["L_from_D01"], *r["L_from_min"], *r["L_chain_Ne100"]))
    print("max |rel gap| Ne=100, |gamma|<=2: %.4f; |gamma|<=8: %.4f" % (
        out["max_abs_rel_gap_Ne100_absgamma_le2"], out["max_abs_rel_gap_Ne100_absgamma_le8"]))
    for Ne in (50, 100, 200, 400):
        g8 = [r for r in rows if r["Ne"] == Ne and r["p0"] == 0.5 and r["gamma"] == 8.0][0]
        g1 = [r for r in rows if r["Ne"] == Ne and r["p0"] == 0.5 and r["gamma"] == 1.0][0]
        print("Ne %d p0 0.5: gap gamma=1 D01 %+.4f D10 %+.4f; gamma=8 D01 %+.4f D10 %+.4f" % (
            Ne, g1["rel_gap_D01"], g1["rel_gap_D10"], g8["rel_gap_D01"], g8["rel_gap_D10"]))
    print("done in %.2f s" % out["runtime_s"])


if __name__ == "__main__":
    main()
