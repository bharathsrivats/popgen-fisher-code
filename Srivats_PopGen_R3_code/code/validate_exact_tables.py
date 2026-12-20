"""validate_exact_tables.py: validation of the exact joint law of the two sample counts (Online Resource 1, S1)."""
import numpy as np, time, sys
sys.path.insert(0, '.')
from wf_temporal import joint_table, simulate, fisher_info_Ne
rng = np.random.default_rng(1)
for (Ne, t, S, init) in [(20, 5, 10, 'uniform'), (30, 8, 15, 'beta')]:
    t0 = time.time()
    A = joint_table(Ne, t, S, S, init=init, Q=300)
    a, b = simulate(Ne, t, S, S, 1, 400000, rng, init=init)
    emp = np.zeros_like(A)
    np.add.at(emp, (a[:, 0], b[:, 0]), 1)
    emp /= emp.sum()
    tv = 0.5 * np.abs(emp - A).sum()
    # chi-square statistic over cells with expected count >= 20 (df = cells - 1)
    E = A * 400000
    msk = E >= 20
    chi = ((emp * 400000 - E)[msk] ** 2 / E[msk]).sum()
    print(f"Ne={Ne} t={t} S={S} {init}: sum A={A.sum():.12f}  TV(emp,exact)={tv:.4f}  chi2={chi:.1f} on {msk.sum()} cells  ({time.time()-t0:.1f}s)")
# marginal check: E[(x-y)^2] exact vs formula
Ne, t, S = 50, 20, 100
A = joint_table(Ne, t, S, S, Q=400)
aa, bb = np.meshgrid(np.arange(2*S+1), np.arange(2*S+1), indexing='ij')
x, y = aa/(2*S), bb/(2*S)
lhs = np.sum(A * (x - y)**2)
# formula: E[p0(1-p0)] * [(1-lam^t)(1-1/(2St)) + 1/(2S0) + 1/(2St)], p0~U(0.1,0.9): E[p0(1-p0)] = E p0 - E p0^2
Ep = 0.5; Ep2 = (0.9**3 - 0.1**3)/(3*0.8)
H0 = Ep - Ep2
lam = 1 - 1/(2*Ne)
rhs = H0 * ((1 - lam**t)*(1 - 1/(2*S)) + 1/(2*S) + 1/(2*S))
print(f"E[(x-y)^2]: exact table {lhs:.8f}  vs closed form {rhs:.8f}  rel diff {abs(lhs-rhs)/rhs:.2e}")
t0 = time.time()
I1, tot = fisher_info_Ne(50, 20, 100, 100)
lam50 = 1 - 1/100
tau2 = (1 - lam50**20)*(1 - 1/200) + 0.01
dtau2 = 20*lam50**19/(2*50**2)*(1 - 1/200)
crb_gauss = 1/(50*np.sqrt(100*0.5*(dtau2/tau2)**2))
print(f"Fisher info about Ne at Ne=50: I1={I1:.6e}, exact CRB rel (L=100) = {1/(50*np.sqrt(100*I1)):.4f}, "
      f"Gaussian bound with exact accumulation (Table 2) = {crb_gauss:.4f}  ({time.time()-t0:.1f}s)")
for Ne in [1000, 2000]:
    t0 = time.time(); A = joint_table(Ne, 20, 100, 100); print(f"table Ne={Ne}: {time.time()-t0:.1f}s, sum={A.sum():.10f}")
