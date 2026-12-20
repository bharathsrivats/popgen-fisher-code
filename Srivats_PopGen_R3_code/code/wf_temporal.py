#!/usr/bin/env python3
"""
wf_temporal.py
==============
Library for the temporal-method analysis in Srivats (Theory in Biosciences, R2), Section 5.

Model. Neutral diploid Wright-Fisher population with 2*Ne gene copies and discrete
generations. L unlinked biallelic loci. Census allele frequency p0 at generation 0 is
drawn from an initial law (uniform on [lo, hi] or Beta(1/2, 1/2)). Samples follow the
model of sampling plan II of Waples (1989): 2*S0 genes are drawn binomially from the gene
pool at generation 0 and 2*St genes at generation t, so the two samples are conditionally
independent given the census frequencies.

Estimators of Ne (all from the sample counts a = 2*S0*x, b = 2*St*y):
  NT   Nei and Tajima (1981) F_c, biallelic form (x-y)^2/(z - xy), mean over loci,
       Waples plan-II correction, Ne = t / (2 (F - kappa)).
  PK   Pollak (1983) F_k, biallelic form (x-y)^2/(z(1-z)) (equal to the Fisher-weighted
       statistic (Delta V)^2 I(Vbar)), mean over loci, same correction and linear map.
  PKx  As PK, but inverting the exact drift accumulation
       E[(x-y)^2]/(p0(1-p0)) = (1-lam^t)(1-1/(2St)) + kappa,  lam = 1 - 1/(2Ne).
  JR   Jorde and Ryman (2007) F_s (ratio of sums) with their small-sample correction
       F_s' = [F_s(1 - 1/(4n)) - 1/n] / [(1 + F_s/4)(1 - 1/(2St))],  1/n = kappa,
       Ne = t/(2 F_s').
  PKo  Census-weighted comparison (not an estimator usable in practice): the mean over loci
       of (x-y)^2 / h0 with h0 = p0(1-p0) the TRUE census value at generation 0, inverted
       with the exact accumulation as in PKx. It weights each locus by its exact census
       Fisher information and is used only to test whether that weighting explains the
       precision of PK (it does not; Section 5 of the paper).
  ML   Exact likelihood of the discrete Wright-Fisher model, maximised over Ne on a grid
       with cubic-spline refinement, in two versions: ML (flat prior), with a uniform
       initial-frequency law on (0, 1); ML* (oracle), with the generating initial law.
       Williamson and Slatkin (1999) compute the same likelihood.

kappa = 1/(2 S0) + 1/(2 St) (sample sizes S in diploid individuals).

Exact Fisher information about Ne per locus, I1(Ne) = sum_{a,b} (dA/dNe)^2 / A, where
A[a,b] is the exact joint law of the two sample counts; the Cramer-Rao bound on the
relative precision of any unbiased estimator of Ne (equivalently of 1/Ne) from L loci is
1 / (Ne sqrt(L I1)).
"""
import numpy as np
from scipy.special import gammaln, roots_legendre, roots_jacobi
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar


# ----------------------------------------------------------------------------- simulation
def simulate(Ne, t, S0, St, L, R, rng, init="uniform", lo=0.1, hi=0.9, return_p0=False):
    """Return integer sample counts a (gen 0, out of 2*S0) and b (gen t, out of 2*St), shape (R, L).
    With return_p0=True also return the census frequencies p0 at generation 0 (the random
    stream is the same either way)."""
    if init == "uniform":
        p = rng.uniform(lo, hi, size=(R, L))
    elif init == "beta":
        p = rng.beta(0.5, 0.5, size=(R, L))
    else:
        raise ValueError(init)
    p0 = p.copy()
    a = rng.binomial(2 * S0, p)
    for _ in range(t):
        p = rng.binomial(2 * Ne, p) / (2.0 * Ne)
    b = rng.binomial(2 * St, p)
    return (a, b, p0) if return_p0 else (a, b)


# ----------------------------------------------------------------------------- moment estimators
def _xyz(a, b, S0, St):
    x = a / (2.0 * S0)
    y = b / (2.0 * St)
    z = 0.5 * (x + y)
    m = (z > 0.0) & (z < 1.0)          # drop loci monomorphic for the same allele in both samples
    return x, y, z, m


def phi_NT(a, b, t, S0, St):
    """Return the drift-rate estimate phi = 1/Ne_hat (may be <= 0, meaning Ne_hat = infinity)."""
    x, y, z, m = _xyz(a, b, S0, St)
    with np.errstate(divide="ignore", invalid="ignore"):
        Fc = np.where(m, (x - y) ** 2 / (z - x * y), np.nan)
    F = np.nanmean(Fc, axis=1)
    kappa = 1 / (2 * S0) + 1 / (2 * St)
    return 2.0 * (F - kappa) / t


def F_k(a, b, S0, St):
    x, y, z, m = _xyz(a, b, S0, St)
    with np.errstate(divide="ignore", invalid="ignore"):
        Fk = np.where(m, (x - y) ** 2 / (z * (1 - z)), np.nan)
    return np.nanmean(Fk, axis=1)


def phi_PK(a, b, t, S0, St):
    kappa = 1 / (2 * S0) + 1 / (2 * St)
    return 2.0 * (F_k(a, b, S0, St) - kappa) / t


def phi_PKx(a, b, t, S0, St):
    kappa = 1 / (2 * S0) + 1 / (2 * St)
    D = (F_k(a, b, S0, St) - kappa) / (1 - 1 / (2 * St))       # estimates 1 - lam^t
    with np.errstate(invalid="ignore"):
        lam = np.where(D < 1, (1 - np.minimum(D, 1 - 1e-12)) ** (1.0 / t), 0.0)
    return 2.0 * (1 - lam)                                        # 1/Ne = 2(1 - lam)


def phi_PKo(a, b, p0, t, S0, St):
    """Census-weighted comparison: mean of (x-y)^2/h0 with the true h0 = p0(1-p0), exact inversion."""
    x = a / (2.0 * S0)
    y = b / (2.0 * St)
    Fo = np.mean((x - y) ** 2 / (p0 * (1 - p0)), axis=1)
    kappa = 1 / (2 * S0) + 1 / (2 * St)
    D = (Fo - kappa) / (1 - 1 / (2 * St))                     # unbiased for 1 - lam^t
    with np.errstate(invalid="ignore"):
        lam = np.where(D < 1, (1 - np.minimum(D, 1 - 1e-12)) ** (1.0 / t), 0.0)
    return 2.0 * (1 - lam)


def F_s(a, b, S0, St):
    x, y, z, m = _xyz(a, b, S0, St)
    num = np.where(m, (x - y) ** 2, 0.0).sum(axis=1)
    den = np.where(m, z * (1 - z), 0.0).sum(axis=1)
    return num / den


def phi_JR(a, b, t, S0, St):
    kappa = 1 / (2 * S0) + 1 / (2 * St)                          # = 1/n_tilde (harmonic mean of S0, St)
    Fs = F_s(a, b, S0, St)
    Fsp = (Fs * (1 - kappa / 4) - kappa) / ((1 + Fs / 4) * (1 - 1 / (2 * St)))
    return 2.0 * Fsp / t


# ----------------------------------------------------------------------------- exact likelihood
def _binom_rows(n, probs):
    """Matrix [len(probs), n+1] with Bin(k; n, p) in row p (exact, log-space, boundary-safe)."""
    probs = np.asarray(probs, dtype=float)
    k = np.arange(n + 1)
    logc = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    out = np.zeros((probs.size, n + 1))
    inner = (probs > 0) & (probs < 1)
    pi = probs[inner]
    if pi.size:
        lp = logc[None, :] + k[None, :] * np.log(pi)[:, None] + (n - k)[None, :] * np.log1p(-pi)[:, None]
        out[inner] = np.exp(lp)
    out[probs <= 0, 0] = 1.0
    out[probs >= 1, n] = 1.0
    return out


def _wf_matrix(Ne, block=512):
    n = 2 * Ne
    M = np.empty((n + 1, n + 1))
    grid = np.arange(n + 1) / n
    for r0 in range(0, n + 1, block):
        r1 = min(n + 1, r0 + block)
        M[r0:r1] = _binom_rows(n, grid[r0:r1])
    return M


def init_quadrature(init="uniform", lo=0.1, hi=0.9, Q=400):
    if init == "uniform":
        xq, wq = roots_legendre(Q)
        p = lo + (hi - lo) * (xq + 1) / 2
        w = wq / 2.0                                   # integrates the uniform density on [lo, hi]
    elif init == "beta":
        xq, wq = roots_jacobi(Q, -0.5, -0.5)
        p = (1 + xq) / 2
        w = wq / np.pi                                 # integrates the Beta(1/2,1/2) density
    else:
        raise ValueError(init)
    return p, w


def W_matrix(Ne, t, St):
    """W[j, b] = P(gen-t sample count b | census count j after generation 1); prior-independent."""
    n = 2 * Ne
    W = _binom_rows(2 * St, np.arange(n + 1) / n)      # final sampling: (n+1, 2St+1)
    if t > 1:
        M = _wf_matrix(Ne)
        for _ in range(t - 1):
            W = M @ W
        del M
    return W


def A_from_W(W, Ne, S0, init="uniform", lo=0.1, hi=0.9, Q=400):
    """Joint pmf A[a, b] for a given initial-frequency law, from the prior-independent W."""
    pq, wq = init_quadrature(init, lo, hi, Q)
    B0 = _binom_rows(2 * S0, pq)                       # (Q, 2S0+1)
    C1 = _binom_rows(2 * Ne, pq)                       # first census step from continuous p0: (Q, n+1)
    H = C1 @ W                                         # (Q, 2St+1)
    return (B0 * wq[:, None]).T @ H                    # (2S0+1, 2St+1)


def joint_table(Ne, t, S0, St, init="uniform", lo=0.1, hi=0.9, Q=400):
    """Exact joint pmf A[a, b] of the gen-0 and gen-t sample counts at one locus."""
    return A_from_W(W_matrix(Ne, t, St), Ne, S0, init, lo, hi, Q)


def fisher_info_Ne(Ne, t, S0, St, init="uniform", lo=0.1, hi=0.9, Q=400, h=None):
    """Exact per-locus Fisher information about Ne (central difference in Ne, integer lattice)."""
    h = max(1, int(round(0.01 * Ne))) if h is None else h
    Ap = joint_table(Ne + h, t, S0, St, init, lo, hi, Q)
    Am = joint_table(Ne - h, t, S0, St, init, lo, hi, Q)
    A0 = joint_table(Ne, t, S0, St, init, lo, hi, Q)
    dA = (Ap - Am) / (2.0 * h)
    mask = A0 > 1e-300
    return float(np.sum(dA[mask] ** 2 / A0[mask])), float(A0.sum())


def ml_estimates(a, b, logA_list, grid):
    """Maximise the exact log-likelihood over Ne for each replicate.
    logA_list[g] is log A at Ne = grid[g]. Returns Ne_hat (np.inf if the maximum is at the
    upper grid end, i.e. censored) and the log-likelihood matrix."""
    R = a.shape[0]
    G = len(grid)
    LL = np.empty((R, G))
    for g in range(G):
        LL[:, g] = logA_list[g][a, b].sum(axis=1)
    lg = np.log(np.asarray(grid, float))
    out = np.empty(R)
    for r in range(R):
        j = int(np.argmax(LL[r]))
        if j == G - 1:
            out[r] = np.inf
            continue
        if j == 0:
            out[r] = grid[0]
            continue
        cs = CubicSpline(lg, LL[r])
        res = minimize_scalar(lambda u: -cs(u), bounds=(lg[j - 1], lg[j + 1]), method="bounded",
                              options={"xatol": 1e-6})
        out[r] = float(np.exp(res.x))
    return out, LL


# ----------------------------------------------------------------------------- summaries
def summarize(phi, Ne_true, rng, B=2000):
    """phi = 1/Ne_hat per replicate (<= 0 means Ne_hat = infinity).
    Returns median relative bias of Ne_hat and relative RMSE of phi, each with a bootstrap 95% CI."""
    phi = np.asarray(phi, float)
    R = phi.size
    Nhat = np.where(phi > 0, 1.0 / np.where(phi > 0, phi, 1.0), np.inf)

    def stats(ph, nh):
        med = np.median(nh)
        mb = (med - Ne_true) / Ne_true if np.isfinite(med) else np.inf
        rr = np.sqrt(np.mean((ph - 1.0 / Ne_true) ** 2)) * Ne_true
        sd = np.std(ph) * Ne_true
        return mb, rr, sd

    mb, rr, sd = stats(phi, Nhat)
    idx = rng.integers(0, R, size=(B, R))
    boots = np.array([stats(phi[i], Nhat[i]) for i in idx])
    lo_, hi_ = np.percentile(boots, [2.5, 97.5], axis=0)
    finite = Nhat[np.isfinite(Nhat)]
    cv_finite = float(np.std(finite) / np.mean(finite)) if finite.size > 1 else np.nan
    return dict(median_rel_bias=float(mb), mrb_lo=float(lo_[0]), mrb_hi=float(hi_[0]),
                rel_rmse_phi=float(rr), rr_lo=float(lo_[1]), rr_hi=float(hi_[1]),
                rel_sd_phi=float(sd), sd_lo=float(lo_[2]), sd_hi=float(hi_[2]),
                frac_inf=float(np.mean(~np.isfinite(Nhat))), cv_finite=cv_finite,
                median=float(np.median(Nhat)))
