#!/usr/bin/env python3
"""
make_tables.py
==============
Writes the LaTeX bodies of Table 2 (regime A), Supplementary Table S1 (regime B) and
Supplementary Table S2 (continuity statistics for both regimes) from ../out/benchmark_results.json, so that no
number in the manuscript is transcribed by hand. Also prints the summary numbers quoted
in the text.
"""
import json
import numpy as np

res = json.load(open("../out/benchmark_results.json"))
A, B = res["A"]["results"], res["B"]["results"]
KEYS = ["NT", "PK", "PKx", "JR", "ML_flat", "ML_oracle"]


def sgn(x, nd=1):
    return f"${'+' if x >= 0 else '-'}{abs(x):.{nd}f}$"


def rows_bias(R, Ns):
    out, hw = [], []
    for n in Ns:
        cells = []
        for k in KEYS:
            s = R[str(n)][k]
            cells.append(sgn(100 * s["median_rel_bias"]))
            hw.append(100 * (s["mrb_hi"] - s["mrb_lo"]) / 2)
        out.append(f"{n} & " + " & ".join(cells) + r" \\")
    return out, max(hw)


def rows_rmse(R, Ns):
    out, hw = [], []
    for n in Ns:
        b = R[str(n)]["_bounds"]
        cells = []
        for k in KEYS:
            s = R[str(n)][k]
            cells.append(f"{s['rel_rmse_phi']:.3f}")
            hw.append((s["rr_hi"] - s["rr_lo"]) / 2)
        cells += [f"{b['crb_exact']:.3f}", f"{b['crb_gauss']:.3f}"]
        out.append(f"{n} & " + " & ".join(cells) + r" \\")
    return out, max(hw)


NA = [50, 100, 250, 500, 1000]
NB = [50, 200, 800]
bA, hwA = rows_bias(A, NA)
rA, hwrA = rows_rmse(A, NA)
bB, hwB = rows_bias(B, NB)
rB, hwrB = rows_rmse(B, NB)

with open("../tex/table_regimeA_bias.tex", "w") as fh:
    fh.write("\n".join(bA) + "\n")
with open("../tex/table_regimeA_rmse.tex", "w") as fh:
    fh.write("\n".join(rA) + "\n")
with open("../tex/table_regimeB_bias.tex", "w") as fh:
    fh.write("\n".join(bB) + "\n")
with open("../tex/table_regimeB_rmse.tex", "w") as fh:
    fh.write("\n".join(rB) + "\n")

# continuity statistics (R1 reported CV of finite estimates); fraction of infinite estimates
cont = []
for reg, R, Ns in (("A", A, NA), ("B", B, NB)):
    for n in Ns:
        cells = []
        for k in KEYS:
            s = R[str(n)][k]
            _pi = 100 * s['frac_inf']
            cells.append(f"{s['cv_finite']:.2f} ({_pi:.1f})" if 0 < _pi < 0.5 else f"{s['cv_finite']:.2f} ({_pi:.0f})")
        cont.append(f"{reg} & {n} & " + " & ".join(cells) + r" \\")
with open("../tex/table_continuity.tex", "w") as fh:
    fh.write("\n".join(cont) + "\n")

print(f"max bootstrap half-width, bias A: {hwA:.2f} pp; rmse A: {hwrA:.4f}; bias B: {hwB:.2f} pp; rmse B: {hwrB:.4f}")
for n in NA:
    b = A[str(n)]["_bounds"]
    eff = (b["crb_exact"] / A[str(n)]["PK"]["rel_rmse_phi"]) ** 2
    effJR = (b["crb_exact"] / A[str(n)]["JR"]["rel_rmse_phi"]) ** 2
    ratio = (b["crb_gauss"] / b["crb_exact"]) ** 2
    print(f"A Ne={n}: (bound/RMSE)^2 PK = {eff:.3f}, JR = {effJR:.3f}; exact/Gaussian information ratio = {ratio:.2f}; "
          f"drift signal exact {b['drift_signal_exact']:.4f} vs linear {b['drift_signal_linear']:.4f}; I1 = {b['I1']:.4e}")
for n in NB:
    b = B[str(n)]["_bounds"]
    print(f"B Ne={n}: CRB exact {b['crb_exact']:.3f}; monomorphic-in-both fraction {B[str(n)]['_monomorphic_frac']:.3f}")
print("A monomorphic fractions:", [round(A[str(n)]["_monomorphic_frac"], 4) for n in NA])

# ---------------------------------------------------------------------------------------------
# Numbers quoted in the text of Section 5 (regime A), all computed here from the saved outputs.
print("\nRMSE of 1/Ne relative to the exact bound, regime A (Fig. 2b):")
for n in NA:
    b = A[str(n)]["_bounds"]["crb_exact"]
    print(f"  Ne={n:5d}: " + "  ".join(f"{k}={A[str(n)][k]['rel_rmse_phi'] / b:.3f}" for k in KEYS))
mom = ["NT", "PK", "PKx", "JR"]
big = [A[str(n)][k]["rel_rmse_phi"] / A[str(n)]["_bounds"]["crb_exact"] for n in (250, 500, 1000) for k in mom]
small = [A["50"][k]["rel_rmse_phi"] / A["50"]["_bounds"]["crb_exact"] for k in mom]
print(f"  moment estimators, Ne >= 250: ratio range {min(big):.3f} to {max(big):.3f}; Ne = 50: {min(small):.3f} to {max(small):.3f}")
print("\nCensus-weighted comparison PKo (true h0 = p0(1-p0) weights, exact inversion), regime A:")
for n in NA:
    s = A[str(n)]["PKo"]
    print(f"  Ne={n:5d}: rel.RMSE(1/Ne) {s['rel_rmse_phi']:.3f} [{s['rr_lo']:.3f}, {s['rr_hi']:.3f}]  "
          f"(PK {A[str(n)]['PK']['rel_rmse_phi']:.3f}, bound {A[str(n)]['_bounds']['crb_exact']:.3f})")
raw = np.load("../out/benchmark_raw.npz")
rngb = np.random.default_rng(20261111)
paired = {"NT": {}, "PKo": {}}
print("\nPaired bootstrap (2000 resamples), RMSE(NT) - RMSE(PK), relative RMSE of 1/Ne, regime A:")
for n in NA:
    u, v = raw[f"A_{n}_NT"], raw[f"A_{n}_PK"]
    m = u.size
    f = lambda i: n * np.sqrt(np.mean((u[i] - 1 / n) ** 2)) - n * np.sqrt(np.mean((v[i] - 1 / n) ** 2))
    d0 = f(np.arange(m))
    bs = np.array([f(rngb.integers(0, m, m)) for _ in range(2000)])
    paired["NT"][n] = (d0, np.percentile(bs, 2.5), np.percentile(bs, 97.5))
    print(f"  Ne={n:5d}: {d0:+.4f}  95% interval [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")
print("\nPaired bootstrap (2000 resamples), RMSE(PKo) - RMSE(PK), relative RMSE of 1/Ne, regime A:")
for n in NA:
    u, v = raw[f"A_{n}_PKo"], raw[f"A_{n}_PK"]
    m = u.size
    f = lambda i: n * np.sqrt(np.mean((u[i] - 1 / n) ** 2)) - n * np.sqrt(np.mean((v[i] - 1 / n) ** 2))
    d0 = f(np.arange(m))
    bs = np.array([f(rngb.integers(0, m, m)) for _ in range(2000)])
    paired["PKo"][n] = (d0, np.percentile(bs, 2.5), np.percentile(bs, 97.5))
    print(f"  Ne={n:5d}: {d0:+.4f}  95% interval [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")


def _m(x):
    return f"${x:+.3f}$".replace("+", "{+}") if x >= 0 else f"${x:.3f}$"


rows = []
for n in NA:
    b = A[str(n)]["_bounds"]["crb_exact"]
    pk = A[str(n)]["PK"]["rel_rmse_phi"]
    po = A[str(n)]["PKo"]
    dpo, dnt = paired["PKo"][n], paired["NT"][n]
    rows.append(f"{n} & {b:.3f} & {pk:.3f} & {po['rel_rmse_phi']:.3f} [{po['rr_lo']:.3f}, {po['rr_hi']:.3f}] & "
                f"{_m(dpo[0])} [{_m(dpo[1])}, {_m(dpo[2])}] & {_m(dnt[0])} [{_m(dnt[1])}, {_m(dnt[2])}] \\\\")
with open("../tex/table_paired.tex", "w") as fh:
    fh.write("\n".join(rows) + "\n")
print("\nShare of loci monomorphic for the same allele in both samples (dropped by moment estimators):")
print("  regime A:", [round(A[str(n)]["_monomorphic_frac"], 3) for n in NA])
print("  regime B:", [round(B[str(n)]["_monomorphic_frac"], 3) for n in NB])
