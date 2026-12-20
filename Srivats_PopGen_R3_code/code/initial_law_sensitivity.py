#!/usr/bin/env python3
"""
initial_law_sensitivity.py
==========================
Dependence of the exact Fisher information about Ne (Section 5, Online Resource 1 Table S5) on the
law of the initial census frequencies, which the Cramer-Rao bound of Section 5 treats as known.

For each design of Section 5 (regime A: L = 100, t = 20, S0 = St = 100; regime B: L = 50, t = 10,
S0 = St = 25) and each Ne, the script computes, with no simulation,

  (1) the per-locus Fisher information I1 about Ne when the initial law is a stated law, and the
      resulting relative Cramer-Rao bound 1 / (Ne sqrt(L I1)) for an unbiased estimator of Ne
      (or of 1/Ne) from L unlinked loci with that law known;
  (2) the efficient information about Ne when the initial law belongs to a one-parameter family
      whose parameter xi is unknown and shared by all loci:
          I_eff = I_NN - I_Nxi^2 / I_xixi,
      with xi = c in the family U(c, 1 - c) (regime A, true c = 0.1) and xi = a in the family
      Beta(a, a) (regime B, true a = 1/2). The resulting bound is 1 / (Ne sqrt(L I_eff)).

Derivatives are central differences (Ne on the integer lattice, as in wf_temporal.fisher_info_Ne;
xi with a step that is varied to check stability). Output: ../out/initial_law_sensitivity.json and
../tex/table_initial_law.tex. Run time about ten seconds.
"""
import json
import pathlib
import time
import numpy as np
from scipy.special import roots_jacobi, roots_legendre
import wf_temporal as wt

OUT = pathlib.Path(__file__).resolve().parent.parent / "out"
TEX = pathlib.Path(__file__).resolve().parent.parent / "tex"
Q = 400


def quad(law):
    """Quadrature (p, w) for an initial law: ('uniform', lo, hi) or ('beta', a) meaning Beta(a, a)."""
    if law[0] == "uniform":
        _, lo, hi = law
        xq, wq = roots_legendre(Q)
        return lo + (hi - lo) * (xq + 1) / 2, wq / 2.0
    _, a = law
    xq, wq = roots_jacobi(Q, a - 1.0, a - 1.0)         # weight (1-x)^(a-1) (1+x)^(a-1) on [-1, 1]
    return (1 + xq) / 2, wq / wq.sum()


def joint(W, Ne, S0, law):
    """Exact joint pmf of the two sample counts for the initial law (same algebra as wf_temporal)."""
    pq, wq = quad(law)
    B0 = wt._binom_rows(2 * S0, pq)
    C1 = wt._binom_rows(2 * Ne, pq)
    return (B0 * wq[:, None]).T @ (C1 @ W)


def info_rows(Ne, t, S0, St, law):
    """Per-locus I1 for Ne, plus the tables needed for the nuisance calculation."""
    h = max(1, int(round(0.01 * Ne)))
    Wp, Wm, W0 = (wt.W_matrix(Ne + h, t, St), wt.W_matrix(Ne - h, t, St), wt.W_matrix(Ne, t, St))
    return h, Wp, Wm, W0


def run_design(name, t, S0, St, L, Nes, laws, fam):
    res = {"design": name, "t": t, "S0": S0, "St": St, "L": L, "rows": []}
    for Ne in Nes:
        h, Wp, Wm, W0 = info_rows(Ne, t, S0, St, None)
        row = {"Ne": Ne, "laws": {}}
        for lname, law in laws:
            A0 = joint(W0, Ne, S0, law)
            dN = (joint(Wp, Ne + h, S0, law) - joint(Wm, Ne - h, S0, law)) / (2.0 * h)
            m = A0 > 1e-300
            I1 = float(np.sum(dN[m] ** 2 / A0[m]))
            row["laws"][lname] = dict(I1=I1, rel_bound=1.0 / (Ne * np.sqrt(L * I1)), mass=float(A0.sum()))
        # nuisance parameter: family fam = ('c',) or ('a',) at the design law (first entry of laws)
        kind, xi0, steps = fam
        law_of = (lambda xi: ("uniform", xi, 1.0 - xi)) if kind == "c" else (lambda xi: ("beta", xi))
        A0 = joint(W0, Ne, S0, law_of(xi0))
        dN = (joint(Wp, Ne + h, S0, law_of(xi0)) - joint(Wm, Ne - h, S0, law_of(xi0))) / (2.0 * h)
        m = A0 > 1e-300
        I_NN = float(np.sum(dN[m] ** 2 / A0[m]))
        eff = []
        for hx in steps:
            dX = (joint(W0, Ne, S0, law_of(xi0 + hx)) - joint(W0, Ne, S0, law_of(xi0 - hx))) / (2.0 * hx)
            I_xx = float(np.sum(dX[m] ** 2 / A0[m]))
            I_Nx = float(np.sum(dN[m] * dX[m] / A0[m]))
            eff.append(dict(step=hx, I_xx=I_xx, I_Nxi=I_Nx, I_eff=I_NN - I_Nx ** 2 / I_xx,
                            corr=I_Nx / np.sqrt(I_NN * I_xx)))
        row["nuisance"] = dict(family=kind, xi0=xi0, I_NN=I_NN, runs=eff,
                               ratio=eff[0]["I_eff"] / I_NN,
                               rel_bound_known=1.0 / (Ne * np.sqrt(L * I_NN)),
                               rel_bound_eff=1.0 / (Ne * np.sqrt(L * eff[0]["I_eff"])),
                               step_stability=abs(eff[0]["I_eff"] / eff[1]["I_eff"] - 1.0))
        res["rows"].append(row)
        print(f"  {name} Ne={Ne}: " + ", ".join(f"{k}={v['rel_bound']:.4f}" for k, v in row["laws"].items()) +
              f" | known {row['nuisance']['rel_bound_known']:.4f} unknown-{kind} {row['nuisance']['rel_bound_eff']:.4f}", flush=True)
    return res


def main():
    t0 = time.time()
    lawsA = [("U(0.1,0.9)", ("uniform", 0.1, 0.9)), ("U(0.2,0.8)", ("uniform", 0.2, 0.8)),
             ("U(0.05,0.95)", ("uniform", 0.05, 0.95)), ("Beta(2,2)", ("beta", 2.0)),
             ("Beta(1/2,1/2)", ("beta", 0.5))]
    lawsB = [("Beta(1/2,1/2)", ("beta", 0.5)), ("U(0.1,0.9)", ("uniform", 0.1, 0.9)),
             ("U(0,1)", ("beta", 1.0)), ("Beta(2,2)", ("beta", 2.0))]
    A = run_design("A", 20, 100, 100, 100, [50, 100, 250, 500, 1000], lawsA, ("c", 0.1, [0.005, 0.01]))
    B = run_design("B", 10, 25, 25, 50, [50, 200, 800], lawsB, ("a", 0.5, [0.01, 0.02]))
    out = {"note": "exact; no simulation", "regimeA": A, "regimeB": B, "runtime_s": time.time() - t0}
    (OUT / "initial_law_sensitivity.json").write_text(json.dumps(out, indent=1))

    def f4(x):
        return f"{x:.3f}"
    lines = []
    for tag, D, order in (("A", A, [l[0] for l in lawsA]), ("B", B, [l[0] for l in lawsB])):
        lines.append(rf"\multicolumn{{{len(order) + 3}}}{{l}}{{\emph{{Regime {tag}}}}}\\")
        lab = {"U(0.1,0.9)": r"$U(0.1,0.9)$", "U(0.2,0.8)": r"$U(0.2,0.8)$", "U(0.05,0.95)": r"$U(0.05,0.95)$",
               "U(0,1)": r"$U(0,1)$", "Beta(2,2)": r"$\mathrm{B}(2,2)$", "Beta(1/2,1/2)": r"$\mathrm{B}(\frac12,\frac12)$"}
        hdr = " & ".join(lab[k] for k in order)
        lines.append(rf"$\Ne$ & {hdr} & \emph{{eff.}} & ratio \\")
        lines.append(r"\cmidrule(lr){1-1}\cmidrule(lr){2-%d}\cmidrule(lr){%d-%d}" % (len(order) + 1, len(order) + 2, len(order) + 3))
        for r in D["rows"]:
            cells = " & ".join(f4(r["laws"][k]["rel_bound"]) for k in order)
            nu = r["nuisance"]
            lines.append(f"{r['Ne']} & {cells} & {f4(nu['rel_bound_eff'])} & {nu['ratio']:.3f} \\\\")
        lines.append(r"\midrule" if tag == "A" else "")
    (TEX / "table_initial_law.tex").write_text("\n".join(l for l in lines if l) + "\n")
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
