# nomos

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/nomos/blob/main/paper/NOMOS.pdf)

**Causal gene regulatory network (GRN) inference, context-aware regulons, and nonlinear in-silico perturbation at million-cell scale.**

`nomos` is a GPU- and CPU-native Python library for reconstructing directed transcription factor (TF) $\to$ target regulatory networks from single-cell transcriptomics. Rather than relying on correlational tree regressions (`GRNBoost2` / `GENIE3`) or un-deconfounded cluster-wise linear regressions (`CellOracle`), `nomos` unifies Empirical-Bayes count modeling, Marchenko–Pastur spectral deconfounding, multi-scale cell-state Jacobians with James–Stein Sparse Bayesian Learning, cyclic non-Gaussian directionality, split-sample Mirror e-BH uncertainty, and cross-validated combinatorial perturbation rollouts in one self-calibrating pipeline.

![Benchmark Overview](figures/fig1_nomos_benchmark_plate.png)

---

## Core Mathematical Architecture

1. **Unified Count-to-Continuous Empirical-Bayes State ($\kappa_{\text{shot}} \in [0, 1]$):**
   Estimates a dimensionless shot-noise indicator $\kappa_{\text{shot}}$ from the lattice characteristic function $\mathbb{E}[\cos(2\pi X_{\text{nz}})]^2$ and low-mean Fano floor ($\kappa_{\text{shot}} \approx 1$ on integer UMI counts; $0$ on continuous trajectories or log-normalized matrices). For count inputs ($\kappa_{\text{shot}} > 0.5$), computes closed-form Empirical-Bayes Gamma-Poisson / Poisson-LogNormal (PLN) posterior log-rates $\hat{z}_{ig} = \psi(Y_{ig} + \theta_g) - \log(\ell_{i,-g} + \theta_g/\mu_g)$ using leave-gene-out bulk exposure (excluding dominant genes carrying $>2\%$ of total counts to suppress compositional artifacts) and explicitly masks silent/zero-variance genes to exact $0$. For continuous inputs, applies the Blom normal-score Gaussian copula for monotone Hill-switch invariance (and a mid-rank quantile copula mapper on streaming chunks).
2. **Non-TF-Anchored GLS / Lava Spectral Deconfounding:**
   Computes the Gavish–Donoho (2014) Marchenko–Pastur bulk edge $\tau_{\text{MP}} = \omega(\beta)\operatorname{median}(\sigma)$ strictly on the non-TF gene subspace ($K^* = 0$ automatically on closed TF-only circuits), applying soft Generalized Least Squares (Lava) spectral whitening $Q = I - U_k \operatorname{diag}(1 - \tau_{\text{MP}}/s_k) U_k^\top$ that suppresses dense macro-confounders without erasing observed master-TF cascades.
3. **Multi-Scale Cell-State Manifold Jacobians + Leave-Self-Out GCV & James–Stein SBL-ARD:**
   Extracts the intrinsic manifold subspace via the Gavish–Donoho MP rank, places deterministic farthest-point cell-state landmarks with bisection-calibrated Kish effective sample sizes, and solves leave-self-out eigendecomposition GCV Ridge followed by target-adaptive James–Stein Sparse Bayesian Learning (Tipping ARD) weighted continuously by $\pi_g^2$, where $\pi_g = \max(0, \frac{R_g^2 - T/N_{\text{eff}}}{R_g^2 + T/N_{\text{eff}}})$. High-$R^2$ deterministic circuits receive sharp indirect-edge pruning while noisy sparse single-cell targets retain smooth GCV regularization.
4. **Cyclic Non-Gaussian Directionality, Mirror e-BH Uncertainty & Nonlinear Perturbation Rollout:**
   - **Cyclic Directionality:** On count-bursting ($\kappa_{\text{shot}} > 0.5$) or unimodal leptokurtic TF cores (Sarle bimodality coefficient $BC = (\gamma_1^2 + 1)/\kappa_4 \le 5/9$ and kurtosis $> 3.3$), fits a block-triangular Cyclic Non-Gaussian Equilibrium Flow (`slogdet(I_T - W_TT^T)` + skewed heavy-tailed sinh-arcsinh Student-$t$ innovations) on up to the top 200 active TFs, resolving balanced negative-feedback cycles ($\operatorname{Cov}(z_1, z_2) = 0$) and TF$\to$TF directionality.
   - **Optional Trajectory Flux & Soft Priors:** When `pseudotime` is supplied, adds multi-window distributional weak-form flux and antisymmetric lead-lag currents; optional TF-motif/chromatin/ChIP `prior` matrices enter strictly as mean-1 normalized multiplicative weights and exact weighted e-BH multipliers.
   - **Mirror e-Values & Weighted e-BH:** Independent cell-split (or donor/batch-split via `split_key`) Mirror Statistics (Dai et al., 2023) produce valid Ren & Barber (2024) thresholded Mirror e-values ($\mathbb{E}_{H_0}[\sum e_j] \le m$ under conditional sign-symmetry) selected by Wang & Ramdas (2022) Weighted e-BH.
   - **Nonlinear `simulate_perturbation`:** Combines EIV-deattenuated cyclic multi-step propagation with a leak-free 2-fold cross-validated Gavish–Donoho rank-$R^*$ bilinear TF–TF epistasis head using unit-scale `tanh(z)` features.

---

## Transparent Constant & Design-Choice Audit

`nomos` derives all primary statistical scales (noise regime, confounder/manifold/epistasis ranks, per-target Ridge shrinkage, target-adaptive SBL sparsity, local bandwidths, and FDR thresholds) from the data. For full transparency, the table below distinguishes data-driven invariants from fixed architectural bounds, optimization budgets, and numerical safeguards:

| Component | Data-Driven Invariant | Fixed Design Bounds / Numerical Constants |
|---|---|---|
| Shot-noise regime $\kappa_{\text{shot}}$ | $\mathbb{E}[\cos(2\pi X_{\text{nz}})]^2 \cdot \min(1, \text{Fano}_{\text{low}})$ | Switch threshold $\kappa > 0.5$; lattice floor $0.05$; low-mean window $(10^{-4}, 2.0)$; bulk exposure max gene share $2\%$; $\theta_g \in [0.05, 10^4]$ |
| Spectral ranks ($K^*, d^*, R^*$) | Gavish–Donoho (2014) cubic $\omega(\beta)\operatorname{median}(\sigma)$ | Non-TF bulk guard $|\mathcal{N}| \ge \max(20, T/2)$; shrink cap $0.999$; $d^* \in [2, 12]$; $R^* \le 20$ (top 64 TFs) |
| Ridge & SBL-ARD | Leave-self-out GCV over data singular spectrum; James–Stein $\pi_g$ | 24-point log grid $[10^{-2.5}, 10^3] \cdot \text{med}(s^2)$; GCV denom floor $0.05$; SBL active threshold $\pi_g > 0.25$, weight $\pi_g^2$, 2 ARD iterations (1 for FDR halves) |
| Local cell states ($M^*, h_m$) | Kish ESS target via 10-step bisection | $M^* \le 14$, $N_{\text{eff,min}} = \max((5 - 2\bar{\pi})T, 120 - 60\bar{\pi})$; 0.5/0.5 global-local RMS blend; Hill occupancy blend $\alpha_h = 0.35\kappa$, MAD floor $0.25$ |
| Cyclic flow core | Sarle bimodality boundary $BC \le 5/9$ + Jarque–Bera SNR | Kurtosis $> 3.3$ (or $\kappa > 0.5$); top-200 active TFs; 180 Adam steps (`lr=0.05`, batch 512, `slogdet` floor $10^{-6}$); SNR threshold $0.2$ (`ng/(ng+50)`), blend weights $0.30$ / $0.45$ |
| Optional pseudotime flux | Window count $\lfloor\sqrt{N}/2\rfloor$ | Clamped to $[6, 16]$ windows; ODE/Granger weights $0.30\bar{\pi}$ / $0.30(1-\bar{\pi})+0.05$; lead-lag factor $1 + 0.35\tanh(2.5 C)$ |
| Epistasis & rollout | Leak-free 2-fold CV out-of-sample $R^2$ gain | Both folds $R^2 > 0.002$ and mean $> 0.005$; unit-scale $\tanh(z)$; 0.65/0.35 log/PLN elasticity blend; spectral cap $0.90 \to 0.85$; default `n_steps=5` |
| Streaming & FDR | Independent split Mirror e-values + weighted e-BH at $\alpha$ | Streaming threshold $N > 32{,}768$ (chunk size $16{,}384$, 16,384-cell reference sketch, 4,096-knot mid-rank copula) |

---

## Benchmark Summary

- **Baseline provenance:** `GRNBoost2` is the real installed `arboreto` library (16-worker Dask); `CellOracleRidge`, `PIDC`, `SCODE`, `SINCERITIES`, `PartialCorr`, `Pearson`, and `Lasso` (`LassoLarsIC` on DEV, universal theoretical $\alpha$ on Blind) are clean in-house reference implementations evaluated on identical inputs and TF candidate sets.
- **Perturb-seq evaluation protocol:** All three real CRISPR screens (`Norman 2019`, `Adamson 2016`, and blind `Replogle 2022 RPE1`) fit **strictly on unperturbed control / non-targeting cells** (raw integer UMI counts; HVGs selected strictly from control cells). Perturbed cells are used solely to define the downstream DE ground truth ($q < 0.01, |\Delta| \ge 0.10$) and the shared set of perturbed regulators with $\ge 5$ DE targets evaluated across every method.

### Development Suite (21 Benchmarks — Mean Directed EPR / AUPRC Ratio)

| Method | Stress (4) | BEELINE Syn (5) | BEELINE Cur (6) | BEELINE Real (4) | Perturb-seq DEV (2) | DirAcc (all / 15-traj) |
|---|---:|---:|---:|---:|---:|---:|
| `Pearson` | 2.97 / 3.24 | 3.16 / 2.56 | 1.58 / 1.60 | 1.00 / 0.97 | 7.46 / 4.18 | 0.502 / 0.501 |
| `PartialCorr` | 4.19 / 4.37 | 3.15 / 3.31 | 1.42 / 1.80 | 1.04 / 1.02 | 5.27 / 2.75 | 0.533 / 0.515 |
| `CellOracleRidge` | 3.81 / 4.31 | 3.45 / 3.40 | 1.48 / 1.69 | 1.05 / 1.02 | 7.72 / 4.94 | 0.535 / 0.508 |
| `Lasso` | 3.80 / 4.33 | 3.33 / 3.50 | 1.56 / 1.76 | 1.05 / 1.01 | 6.02 / 2.89 | 0.550 / 0.524 |
| `PIDC` | 3.46 / 3.45 | 3.18 / 2.62 | **1.83** / **1.96** | 1.08 / 1.02 | 2.92 / 1.87 | 0.524 / 0.486 |
| `GRNBoost2` *(arboreto)* | 2.98 / 3.09 | 2.84 / 2.75 | 1.61 / 1.77 | 0.96 / 0.98 | 2.10 / 1.23 | 0.499 / 0.499 |
| `SCODE` *(+pt)* | — | 1.35 / 1.64 | 1.14 / 1.19 | 0.91 / 0.99 | — | — / 0.494 |
| `SINCERITIES` *(+pt)* | — | 1.65 / 2.34 | 1.04 / 1.13 | **1.27 / 1.13** | — | — / 0.583 |
| **`nomos` (obs-only)** | **4.59 / 4.92** | 3.42 / 3.49 | 1.83 / 1.95 | 1.13 / 1.05 | **8.95 / 5.60** | **0.606** / 0.543 |
| **`nomos` (+pseudotime)** | — | **4.72 / 5.14** | 1.76 / 1.76 | 1.15 / 1.05 | — | — / **0.633** |

- **Real CRISPR Screens (`Norman 2019` DEV, `Adamson 2016` DEV, `Replogle 2022 RPE1` Blind):** `nomos` outperforms `GRNBoost2` by **2.6×–5.0×** and `PIDC` by **1.9×–3.2×** in directed early precision — and leads every compared method on all three screens:
  - `Norman 2019` (K562 CRISPRa, 11,835 controls, 62 TFs, 1,189 targets): `nomos` **10.02 / 6.06** vs `CellOracleRidge` 9.39 / 5.87, `Pearson` 7.44 / 3.91, `PIDC` 3.36 / 1.96, `GRNBoost2` 2.63 / 1.32 (**3.8× EPR**). *(Note: while `nomos` ranks first in target-set discovery, its raw edge-sign agreement on `Norman 2019` is `0.476` vs `Pearson` `0.711`, reflecting aggressive spectral deconfounding.)*
  - `Adamson 2016` (K562 UPR CRISPRi, 7,293 controls, 58 regulators, 1,652 targets): `nomos` **7.88 / 5.14** vs `Pearson` 7.49 / 4.45, `CellOracleRidge` 6.05 / 4.02, `PIDC` 2.49 / 1.78, `GRNBoost2` 1.57 / 1.13 (**5.0× EPR**).
  - `Replogle 2022 RPE1` (**Blind**, 11,485 controls, 43 regulators, 3,002 targets): `nomos` **3.39 / 2.48** vs `CellOracleRidge` 3.25 / 2.32, `Pearson` 3.20 / 2.30, `Lasso` 2.62 / 1.76, `PIDC` 1.83 / 1.54, `GRNBoost2` 1.29 / 0.97 (**2.6× EPR**).
- **In-Silico Perturbation & Double-TF Epistasis:** On the synthetic AND/OR epistasis benchmark (`stress_epistasis_and_or`), `nomos` achieves non-additive double-TF epistasis Pearson $r = \mathbf{+0.305}$ (`single_r = +0.518`, `double_r = +0.598`; note `PartialCorr` leads single/double linear shift at `+0.811/+0.826` with only `+0.055` epistasis $r$) vs `CellOracleRidge` ($+0.114$), `Lasso` ($+0.109$), `PIDC` ($-0.026$), and `GRNBoost2` ($-0.041$). On real `Norman 2019` perturbation shifts from control cells alone, all observational methods remain modest and comparable (`nomos` single $r = 0.061$, double $r = 0.111$, non-additive residual $r = 0.084$ vs `CellOracleRidge` $0.087 / 0.155 / 0.090$ and `GRNBoost2` $0.092 / 0.151 / 0.077$).

### Held-Out Benchmark Suite (9 Public Benchmarks — All 10 Methods)

The nine held-out benchmarks (`dyn-BFC`, `mCAD` at 0/50/70% dropout, `hHep`, `mHSC-GM`, `mESC-ChIP`, `mESC-LOF/GOF`, and `Replogle 2022 RPE1`) were kept untouched during method development and first scored blind on v1.0.0 (`nomos` obs-only: `dyn-BFC 2.80/2.93`, `mCAD 0.87/0.85`, `Real 1.13/1.09`, `Replogle RPE1 3.23/2.32`, `DirAcc 0.422`; `+pseudotime`: `dyn-BFC 2.80/2.76`, `mCAD 0.91/0.99`, `Real 1.07/1.05`, `DirAcc 0.510`). The table below shows v1.0.1 scores after applying bug fixes (silent-regulator masking, leave-self-out GCV, bulk exposure, and leak-free 2-fold CV epistasis) with zero tuning to held-out scores (`Real` moved `1.13 -> 1.10`, while `Replogle RPE1` rose `3.23 -> 3.39`). *(A fourth held-out screen, `Dixit 2016`, was prepared under the same standardized control-only protocol but yielded only 1 active regulator with $\ge 5$ DE targets and was excluded from summary averages.)*

| Method | Blind Syn (`dyn-BFC`) | Blind Cur (`mCAD` 0/50/70%) | Blind Real (4 sets) | Blind Perturb (`Replogle RPE1`) | DirAcc (mean) |
|---|---:|---:|---:|---:|---:|
| `Pearson` | 2.00 / 1.59 | 0.83 / 0.82 | 1.11 / 1.06 | 3.20 / 2.30 | 0.498 |
| `PartialCorr` | 2.40 / 2.27 | 0.83 / 0.85 | 0.96 / 0.99 | 1.34 / 1.16 | 0.501 |
| `CellOracleRidge` | 2.40 / 2.26 | 0.83 / 0.90 | 1.07 / 1.05 | 3.25 / 2.32 | 0.442 |
| `Lasso` | 2.40 / 2.14 | 0.79 / 0.92 | 1.07 / 1.04 | 2.62 / 1.76 | 0.510 |
| `PIDC` | 2.40 / 1.97 | 0.87 / 0.84 | 1.13 / 1.06 | 1.83 / 1.54 | 0.522 |
| `GRNBoost2` *(arboreto)* | 2.00 / 1.84 | 0.87 / 0.87 | 1.04 / 1.00 | 1.29 / 0.97 | 0.407 |
| `SCODE` *(+pt)* | 1.20 / 1.67 | 0.83 / 0.81 | **1.22 / 1.16** | — | 0.380 |
| `SINCERITIES` *(+pt)* | 0.40 / 0.90 | 0.91 / **1.02** | 1.07 / 1.04 | — | 0.476 |
| **`nomos` (obs-only)** | **2.80** / 2.90 | 0.87 / 0.85 | 1.10 / 1.07 | **3.39 / 2.48** | 0.430 |
| **`nomos` (+pseudotime)** | **2.80 / 3.12** | **0.95** / 0.97 | 1.06 / 1.04 | — | **0.532** |

---

## Million-Cell Scaling & Empirical Mirror e-BH Audit

![Scaling and Calibration](figures/fig2_nomos_scaling_calibration.png)

Warmed wall-clock runtimes on a **consistent structured rank-6 sparse CSR count generator** ($G = 2{,}000$ genes, $T = 150$ TFs, $K_{\text{conf}} = 27$ active at every scale, including Mirror e-BH FDR):

| Cells ($N$) | `nomos` (H100 GPU) | Peak VRAM | `nomos` (32c CPU) | `GRNBoost2` (16c) | `PIDC` (GPU) | `CellOracleRidge` |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 19.18 s | 1.21 GB | 18.20 s | 40.82 s | 1.07 s | 0.29 s |
| 50,000 | 35.75 s | 2.46 GB | 44.61 s | 208.72 s *(5.8× slower)* | 3.51 s | 0.98 s |
| 250,000 | 95.90 s | 2.46 GB | — | — | — | — |
| **1,000,000** | **319.15 s (5.3 min)** | **2.46 GB** | — | — | — | — |

---

## Installation & Quick Start

```bash
pip install -e .
```

```python
import anndata as ad
import nomos

adata = ad.read_h5ad("cells.h5ad")
model = nomos.Nomos(device="auto", seed=42)

result = model.fit(
    adata,
    tf_names=human_tf_list,
    layer="counts",
    compute_fdr=True,
    fdr_alpha=0.05,
)

# Directed regulons with q-values and valid Ren-Barber / Wang-Ramdas e-values
regulons_df = result.regulons(fdr=0.05)

# Cell-state-specific regulatory Jacobian & per-cell TF activity
state0_grn = result.cell_state_regulons(state=0)
activity_df = model.cell_activity(adata, layer="counts")

# Nonlinear multi-step single- or double-TF perturbation simulation
delta_single = model.simulate_perturbation({"KLF1": 2.0})
delta_double = model.simulate_perturbation({"CEBPE": 1.5, "KLF1": 1.5})
```

---

## Honest Limitations & Tradeoffs

1. **Mirror e-BH Controls Synthetic Independent Nulls, Not Compositional or Shared-Confounder Artifacts:** Independent split Mirror e-values + weighted e-BH yield `0 / 1,485` false calls on pure Gaussian nulls, `0 / 1,485` on library-coupled Poisson-NB nulls, and `0 / 490` on 3-dominant-gene NB nulls (where dominant genes exceed the 2% bulk-exposure cutoff). However, on **real single-cell count panels with moderately abundant genes just below the 2% bulk cutoff**, fully independent per-gene shuffles of `Norman 2019` controls still trigger `20–76` false calls across independent seeds (`29 / 68,758` on seed 42; median target share `1.73%`), violating strict complete-null FWER/FDR control. Likewise, when shared unremoved cell-state programs carry the same correlation sign in both cell halves, empirical FDP exceeds nominal $\alpha$ (`0.54` on 80%-confounded synthetic truth; `688` calls on TF-only shuffles vs `685` real). Supplying exogenous donor/batch labels via `split_key=` reduces cross-environment bias, and Mirror q-values/e-values should be treated as split-reproducibility filters rather than confounder-free causal proofs.
2. **Observational Identifiability Under Collinear Unmeasured Cofactors & Directionality Limits:** When an unmeasured cofactor is collinear with a single observed TF, observational scRNA-seq alone cannot separate $t \to g$ from $t \leftarrow Z \to g$ without perturbations or motif/chromatin priors (`prior=`). Purely observational directionality on real tissue ChIP-seq / dense cyclic circuits remains close to chance (`blind DirAcc = 0.430` obs-only vs `0.532` with pseudotime).
3. **Homeostatic Negative-Feedback Perturbations:** On `Adamson 2016` (UPR ER-chaperone CRISPRi knockdowns such as `HSPA5`/`SEC61B`), acute chaperone loss triggers compensatory UPR stress induction opposite in sign to homeostatic co-expression; `nomos` strongly identifies downstream targets (`EPR = 7.88`) while signed rollout correlation stays near zero ($r = 0.004$), as for all observational baselines (`CellOracleRidge -0.003`, `Lasso -0.008`, `GRNBoost2 +0.020`).
4. **Densely Cyclic Small Circuits (`mCAD`) & Streaming Pseudotime:** On tiny 5-gene 70%-dense reciprocal circuits (`mCAD`), all single-snapshot methods sit near random (`0.83–0.87`), with `nomos (+pseudotime)` reaching `0.95 / 0.97`. Above `32,768` cells, `nomos` streams in fixed-size blocks (holding VRAM flat at `2.46 GB` through `1,000,000` cells); optional pseudotime flux currently runs on the in-memory path.
5. **Compute Tradeoff:** At 10k–50k cells, plain global ridge (`CellOracleRidge`, `0.3–1.0 s`) and pairwise `PIDC` (`1.1–3.5 s`) are faster than `nomos` (`19–36 s` GPU), because `nomos` fits 14 local cell-state Jacobians, leave-self-out GCV + SBL-ARD, the cyclic non-Gaussian core, 2-fold CV epistasis, and split-half Mirror e-BH; `nomos` remains `5.8×` faster than `GRNBoost2` at 50k cells and scales cleanly to `1M` cells.

---

## License

MIT License — see [LICENSE](LICENSE).
