#!/usr/bin/env python3
"""
run_benchmark.py
================
Reproduces Table 2, Supplementary Tables S1 to S3 and Figure 2 of Srivats (Theory in Biosciences, R2).

Regime A (baseline, identical in design to the R1 benchmark):
  initial census frequencies U(0.1, 0.9); L = 100 loci; t = 20; S0 = St = 100 diploids;
  R = 3000 replicate data sets per Ne; Ne in {50, 100, 250, 500, 1000}.
Regime B (harder): initial frequencies Beta(1/2, 1/2) (many rare alleles); L = 50; t = 10;
  S0 = St = 25 diploids; R = 2000; Ne in {50, 200, 800}.

Outputs: ../out/benchmark_results.json and ../out/benchmark_raw.npz
Runtime: about 6 minutes on a two-core machine (dominated by the exact likelihood
tables for large Ne on the grid).
"""
import json
import sys
import time
import numpy as np
from wf_temporal import (simulate, phi_NT, phi_PK, phi_PKx, phi_PKo, phi_JR, W_matrix, A_from_W,
                         fisher_info_Ne, ml_estimates, summarize)

SEED = 20261111            # revision deadline as seed


def gaussian_bounds(Ne, t, S0, St, L):
    """Referee's bound sqrt(2/L) and the Gaussian bound with exact accumulation and sampling noise."""
    lam = 1 - 1 / (2 * Ne)
    kappa = 1 / (2 * S0) + 1 / (2 * St)
    sd2 = (1 - lam ** t) * (1 - 1 / (2 * St))
    dsd2 = t * lam ** (t - 1) / (2 * Ne ** 2) * (1 - 1 / (2 * St))
    I_g = 0.5 * (dsd2 / (sd2 + kappa)) ** 2
    return float(np.sqrt(2 / L)), float(1 / (Ne * np.sqrt(L * I_g)))


def run_regime(name, Ne_list, t, S0, St, L, R, init, lo, hi, grid_lo, grid_hi, G, rng, Q=400):
    print(f"\n=== Regime {name}: init={init} L={L} t={t} S0=St={S0} R={R} ===", flush=True)
    grid = np.unique(np.round(np.geomspace(grid_lo, grid_hi, G)).astype(int))
    logA_or, logA_fl = [], []
    t0 = time.time()
    for Ng in grid:
        W = W_matrix(int(Ng), t, St)
        A_or = A_from_W(W, int(Ng), S0, init, lo, hi, Q)
        A_fl = A_from_W(W, int(Ng), S0, "uniform", 0.0, 1.0, Q)
        assert abs(A_or.sum() - 1) < 1e-8 and abs(A_fl.sum() - 1) < 1e-8
        logA_or.append(np.log(np.maximum(A_or, 1e-300)))
        logA_fl.append(np.log(np.maximum(A_fl, 1e-300)))
    print(f"  likelihood tables for {grid.size} grid values of Ne in [{grid[0]}, {grid[-1]}]: {time.time() - t0:.0f}s", flush=True)

    out, raw = {}, {}
    for Ne in Ne_list:
        t1 = time.time()
        a, b, p0 = simulate(Ne, t, S0, St, L, R, rng, init, lo, hi, return_p0=True)
        phis = {
            "NT": phi_NT(a, b, t, S0, St),
            "PK": phi_PK(a, b, t, S0, St),
            "PKx": phi_PKx(a, b, t, S0, St),
            "JR": phi_JR(a, b, t, S0, St),
        }
        N_or, _ = ml_estimates(a, b, logA_or, grid)
        N_fl, _ = ml_estimates(a, b, logA_fl, grid)
        phis["ML_flat"] = np.where(np.isfinite(N_fl), 1.0 / N_fl, 0.0)
        phis["ML_oracle"] = np.where(np.isfinite(N_or), 1.0 / N_or, 0.0)
        I1, tot = fisher_info_Ne(Ne, t, S0, St, init, lo, hi, Q)
        crb_exact = float(1 / (Ne * np.sqrt(L * I1)))
        crb_ref, crb_gauss = gaussian_bounds(Ne, t, S0, St, L)
        res = {k: summarize(v, Ne, rng) for k, v in phis.items()}
        # census-weighted comparison, summarised with its own generator so that the main random
        # stream, and hence every entry of Tables 2, S1 and S2, is unchanged
        phi_o = phi_PKo(a, b, p0, t, S0, St)
        res["PKo"] = summarize(phi_o, Ne, np.random.default_rng([SEED, Ne, 99]))
        raw[f"{name}_{Ne}_PKo"] = phi_o
        res["_bounds"] = dict(I1=I1, crb_exact=crb_exact, crb_gauss=crb_gauss, crb_referee=crb_ref,
                              table_mass=tot, drift_signal_linear=t / (2 * Ne),
                              drift_signal_exact=1 - (1 - 1 / (2 * Ne)) ** t,
                              kappa=1 / (2 * S0) + 1 / (2 * St))
        res["_monomorphic_frac"] = float(np.mean(((a == 0) & (b == 0)) | ((a == 2 * S0) & (b == 2 * St))))
        out[str(Ne)] = res
        for k, v in phis.items():
            raw[f"{name}_{Ne}_{k}"] = v
        print(f"  Ne={Ne:5d}  ({time.time() - t1:.0f}s)  CRB exact {crb_exact:.3f}  Gauss {crb_gauss:.3f}  referee {crb_ref:.3f}", flush=True)
        for k in list(phis) + ["PKo"]:
            s = res[k]
            print(f"     {k:10s} median Ne {s['median']:9.1f}  med.rel.bias {100 * s['median_rel_bias']:+6.1f}% "
                  f"[{100 * s['mrb_lo']:+5.1f},{100 * s['mrb_hi']:+5.1f}]  rel.RMSE(1/Ne) {s['rel_rmse_phi']:.3f} "
                  f"[{s['rr_lo']:.3f},{s['rr_hi']:.3f}]  rel.sd {s['rel_sd_phi']:.3f}  P(inf) {100 * s['frac_inf']:.1f}%  "
                  f"CV(finite) {s['cv_finite']:.3f}", flush=True)
    return dict(design=dict(init=init, lo=lo, hi=hi, L=L, t=t, S0=S0, St=St, R=R, grid=[int(g) for g in grid], Q=Q),
                results=out), raw


def main():
    rng = np.random.default_rng(SEED)
    T0 = time.time()
    resA, rawA = run_regime("A", [50, 100, 250, 500, 1000], t=20, S0=100, St=100, L=100, R=3000,
                            init="uniform", lo=0.1, hi=0.9, grid_lo=10, grid_hi=5000, G=52, rng=rng)
    resB, rawB = run_regime("B", [50, 200, 800], t=10, S0=25, St=25, L=50, R=2000,
                            init="beta", lo=0.0, hi=1.0, grid_lo=8, grid_hi=6000, G=52, rng=rng)
    allres = {"seed": SEED, "A": resA, "B": resB, "runtime_s": time.time() - T0,
              "numpy": np.__version__}
    with open("../out/benchmark_results.json", "w") as fh:
        json.dump(allres, fh, indent=1)
    np.savez_compressed("../out/benchmark_raw.npz", **rawA, **rawB)
    print(f"\nDone in {time.time() - T0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
