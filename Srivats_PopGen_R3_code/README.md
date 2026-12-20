# Code for "Genetic drift as inverse Fisher information: an information-geometric note on the Wright-Fisher diffusion"

Bharath G. Srivats (corresponding author; Independent Researcher, Sacramento, California, USA; bharathsrivats@outlook.com; ORCID 0009-0004-7889-6502), third revised manuscript (R3), *Theory in Biosciences*, submission 78726697-b6b0-4f39-9c5b-ccec523cd3d6. Version 1.1.0 of the archive (version 1.0.0 accompanied the previous revision, R2; this version adds `initial_law_sensitivity.py` and `chain_relative_entropy.py`, Tables S5 and S6, and verification groups K and L).

This archive is Online Resource 2 of the article. It contains the verification script for the identities and closed-form statements of the paper, and the code and saved output behind every simulation summary, table and figure in the paper and in Online Resource 1. It is archived at Zenodo: https://doi.org/10.5281/zenodo.23850754 (cited in the paper's Code availability statement); this archive is version 1.1.0 of that record.

## Requirements

Python 3.13 with the packages pinned in `requirements.txt` (NumPy, SciPy, SymPy, mpmath, Matplotlib). No LaTeX installation is needed. Figures use Arial or Helvetica when installed and otherwise Matplotlib's DejaVu Sans, with fonts embedded as TrueType.

```
pip install -r requirements.txt
cd code
```

All scripts are run from inside `code/` and write to `../out`, `../figs` and `../tex`.

## Scripts and what they reproduce

| Script | Reproduces | Seed | Run time (2-core VM) |
|---|---|---|---|
| `selection_information.py` | Section 6: the exact Fisher information about selection behind Fig. 3 and Table S4 (Online Resource 1, S4); writes `out/selection_information.json`, `tex/table_selection.tex` and `figs/fig3_selection.pdf/png`. Exact computation with the discrete chain; no random numbers. | none | about 20 s |
| `initial_law_sensitivity.py` | Section 5 and Online Resource 1, S5: the exact Cramer-Rao bound for N_e under alternative initial-frequency laws, and the efficient information when one parameter of the law is unknown; writes `out/initial_law_sensitivity.json` and `tex/table_initial_law.tex` (Table S5). Exact computation; no random numbers. | none | about 10 s |
| `chain_relative_entropy.py` | Section 6 and Online Resource 1, S6: the exact relative entropies of complete histories of the discrete chain with selection, from the fundamental matrix, against the diffusion values of Proposition 6(c), and the replicate numbers of Remark 7; writes `out/chain_relative_entropy.json` and `tex/table_chain_kl.tex` (Table S6). Exact computation; no random numbers. | none | about 3 s |
| `verify_identities.py` | The identities and closed-form statements of Sections 2 to 6 and Appendix A, and the numbers quoted in the text that are not simulation summaries: 225 checks in groups A to L (Online Resource 1, S3); group I verifies Proposition 4 (curvature) and Corollary 2 (entropy decay); group J verifies Section 6 (Propositions 5 and 6, Corollary 3, Remarks 6 to 8) and reads `out/selection_information.json`; group K verifies the statements added in this revision (Appendix A in full, Remarks 3 and 4, the biased Cramer-Rao inequality, the observed information, Table S5) and reads `out/initial_law_sensitivity.json`; group L verifies the statements added in the final stage of this revision (the second description of Remark 4, the curvature for k >= 3, the closed-form maximum of Proposition 6(b), Proposition 5(e), the exact chain relative entropies, the finite-difference bound for integer N_e, the van Trees constant, the attainment of Corollary 3 and the uniqueness argument of Appendix A.4) the score identity, the generator at theta = 0 and 1 for k = 3 to 5, the ratios of Table 2 and the retained-information excess, the step d of the finite-difference bound, and reads `out/chain_relative_entropy.json`, `out/benchmark_results.json` and `out/selection_information.json`. Run `selection_information.py`, `initial_law_sensitivity.py` and `chain_relative_entropy.py` first. Exits with status 1 if any check fails. | fixed | about 1 min |
| `validate_exact_tables.py` | Validation of the exact likelihood tables of Online Resource 1, S1: normalisation, chi-square against simulated loci, the closed-form moment, and the Fisher information at N_e = 50 | 1 | about 15 s |
| `run_benchmark.py` | All simulations behind Table 2, Tables S1 to S3 and Fig. 2; writes `out/benchmark_results.json` and `out/benchmark_raw.npz` | 20261111 | about 6 min |
| `make_tables.py` | The LaTeX rows of Table 2 and Tables S1 to S3 (in `tex/`) and the summary numbers quoted in Section 5, including the paired bootstrap comparisons of Table S3; log in `out/make_tables.log` | 20261111 (bootstrap) | about 1 s |
| `make_benchmark_figure.py` | Fig. 2 from `out/benchmark_results.json` | none | seconds |
| `make_stationary_figure.py` | Fig. 1, the simulation behind it, and the comparison with the exact stationary law of the discrete chain (`out/stationary_check.json`). Pass `--reuse` to replot from the saved samples `out/stationary_samples_theta*.npy`. | 20261111 | about 2 min |

Run in this order to regenerate everything:

```
python3 selection_information.py
python3 initial_law_sensitivity.py
python3 chain_relative_entropy.py
python3 verify_identities.py
python3 validate_exact_tables.py
python3 run_benchmark.py
python3 make_tables.py
python3 make_benchmark_figure.py
python3 make_stationary_figure.py
```

## Library

`selection_information.py` implements the Wright-Fisher chain with genic selection, the per-generation and whole-history Fisher information about the scaled selection coefficient, the exact derivative of the two-sample likelihood at neutrality, and the closed-form retention bound of Remark 8.

`wf_temporal.py` implements the simulation of the discrete Wright-Fisher model with plan II sampling; the temporal estimators; the exact joint law of the two sample counts at a locus, by quadrature over the initial-frequency law and powers of the Wright-Fisher transition matrix; the exact per-locus Fisher information about N_e; the maximum-likelihood estimator; and the bootstrap summaries. The module docstring defines every estimator with the formula used.

Labels used in the outputs, with the corresponding labels in the paper:

| Output label | Paper label | Estimator |
|---|---|---|
| `NT` | NT | Nei-Tajima F_c with the plan II correction |
| `PK` | PK | Pollak F_k with the plan II correction (the Fisher-weighted statistic) |
| `PKx` | PK* | F_k with the exact accumulation inverted for lambda |
| `JR` | JR | Jorde-Ryman F_s' |
| `ML_flat` | ML | exact likelihood, flat prior on initial frequencies |
| `ML_oracle` | ML* | exact likelihood, true initial-frequency law |
| `PKo` | census-weighted | diagnostic of Section 5: mean of (x - y)^2 / (p0 (1 - p0)) with the true census frequencies p0, inverted with the exact accumulation; it cannot be used in practice |

## Definitions used in the tables

- Median relative bias: median over replicates of (N_e estimate - N_e)/N_e, with infinite estimates included in the median.
- Relative RMSE of 1/N_e estimate: N_e * sqrt(mean((1/estimate - 1/N_e)^2)). For moment estimators 1/estimate is the drift-rate estimate, which may be negative.
- Bootstrap: 2000 resamples of the replicate data sets; 95% percentile intervals.
- Paired comparisons (Table S3): differences of relative RMSE computed on the same replicate data sets, with intervals from 2000 bootstrap resamples of the replicates.
- Exact bound: 1/(N_e sqrt(L I_1)), with I_1 the exact per-locus Fisher information about N_e, computed with the initial-frequency law known and a central difference of step max(1, 0.01 N_e) on the integer lattice; it agrees within 0.05% with the finite-difference (Hammersley-Chapman-Robbins) bound for L loci (check L16).

## Saved outputs

`out/` contains the outputs of the runs reported in the paper:

- `verify_final.log`: 225 checks, all PASS.
- `selection_information.json` and `selection_information.log`: the exact information about selection (Section 6, Fig. 3, Table S4).
- `initial_law_sensitivity.json` and `initial_law_sensitivity.log`: the dependence of the exact bound on the initial-frequency law (Section 5, Table S5).
- `chain_relative_entropy.json` and `chain_relative_entropy.log`: the exact relative entropies of the chain (Section 6, Table S6).
- `validate_exact_tables.log`.
- `benchmark_run.log`, `benchmark_results.json` (all summaries with bootstrap intervals, and the exact and Gaussian bounds) and `benchmark_raw.npz` (the estimate of 1/N_e for every replicate, estimator and design: 56 arrays).
- `make_tables.log`: the summary numbers quoted in Section 5.
- `stationary_check.json` and `stationary_samples_theta0.25.npy`, `..._theta0.5.npy`, `..._theta1.0.npy`, `..._theta2.0.npy`: the simulation behind Fig. 1.
- `reproducibility_check.txt`: the record of a rerun of every script from a clean copy of this archive (exit codes, run times and a value-by-value comparison with the saved outputs).
- `fresh_env_check.txt`: the same comparison for a rerun in a fresh Python virtual environment built from `requirements.txt` (pinned versions above).

Floating-point results can differ in the last digits across platforms and library versions; random streams are fixed by the seeds.

## Integrity

`SHA256SUMS.txt` lists checksums of every other file in this archive.
