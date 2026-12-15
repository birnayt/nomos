# nomos

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/nomos/blob/main/paper/NOMOS.pdf)

**Causal gene regulatory network (GRN) inference, context-aware regulons, and nonlinear in-silico perturbation at million-cell scale.**

`nomos` is a GPU- and CPU-native Python library for reconstructing directed transcription factor (TF) $\to$ target regulatory networks from single-cell transcriptomics. Rather than relying on correlational tree regressions (`GRNBoost2` / `GENIE3`) or un-deconfounded cluster-wise linear regressions (`CellOracle`), `nomos` unifies collider-free Empirical-Bayes exposure normalization, Orthogonal-Subspace CATE-Lava spectral deconfounding, multi-scale cell-state Jacobians with smooth James–Stein Sparse Bayesian Learning, self-stopping cyclic non-Gaussian directionality, split-sample Mirror e-BH statistics, and cross-validated combinatorial perturbation rollouts in one unified pipeline.

![Benchmark Overview](figures/fig1_nomos_benchmark_plate.png)

---

## Core Mathematical Architecture (`v1.1.0`)

1. **Collider-Free Count-to-Continuous Canonical State ($\kappa_{\text{shot}} \in [0, 1]$):**
   Estimates a dimensionless shot-noise indicator $\kappa_{\text{shot}}$ from the lattice characteristic function $\mathbb{E}[\cos(2\pi X_{\text{nz}})]^2$ and low-mean Fano floor ($\kappa_{\text{shot}} \approx 1$ on integer UMI counts; $0$ on continuous trajectories or log-normalized matrices).
   - For count inputs ($\kappa_{\text{shot}} > 0.5$), `nomos` avoids Berkson's compositional collider paradox without arbitrary gene-share cutoffs: (i) exogenous cell exposure is computed strictly from the **disjoint non-TF gene pool** (leave-gene-out for pool genes) so regulators never self-couple into library size; (ii) shared sequencing-depth reliability $\rho_{\text{lib}} = \max(0, \operatorname{Corr}(\log(1+L_A), \log(1+L_B)))$ is estimated via a 50/50 split of the exposure pool and gated at $3/\sqrt{N}$ ($0$ on independently shuffled counts, $\sim 0.7\text{–}0.95$ on real scRNA-seq); (iii) each gene's depth elasticity is shrunk by a 3-$\sigma$ James–Stein positive-part factor $j_g \in [0, 1]$ ($j_g = 0$ for depth-independent/shuffled regulators); and (iv) counts map into one unified variance-stabilized log-rate $\log(1 + X_{ig}\cdot s / (1 + j_g(\ell_{ig} - 1)))$ with silent/zero-variance genes masked to exact $0$.
   - For continuous inputs ($\kappa_{\text{shot}} \le 0.5$), applies the Blom / van der Waerden normal-score Gaussian copula (and a mid-rank quantile copula mapper on streaming chunks above `32,768` cells) with relative variance scaling invariant down to $10^{-12}$ magnitude.
2. **Orthogonal-Subspace CATE-Lava Spectral Deconfounding:**
   Following Wang, Zhao, Hastie & Owen (2017) and Gavish & Donoho (2014), `nomos` projects the non-TF block orthogonal to the observed regulator span $R_{\mathcal{N}\perp\mathcal{T}} = (I - Q_{\mathcal{T}}Q_{\mathcal{T}}^\top)Z_{\mathcal{N}}$, standardizes each residual column to unit variance for an isotropic Marchenko–Pastur bulk, and gates each detected component's shrinkage by its orthogonal excess SNR $\min(1, (S_{r,j}/\tau_r)^2 - 1)$ (soft Lava for structural weights; orthogonal-evidence-weighted projection inside split-half Mirror FDR). Marginal MP-edge noise fluctuations ($S_r \approx 1.01\tau_r$) receive near-zero shrinkage — preserving nominal calibration on Gaussian unconfounded linear networks and shallow counts — while strong orthogonal structure ($S_r \ge \sqrt{2}\tau_r$) receives full projection (see Limitation 1 for nonlinear/skewed large-$N$ caveats).
3. **Multi-Scale Cell-State Manifold Jacobians + Batched Leave-Self-Out GCV & Smooth James–Stein SBL-ARD:**
   Extracts the intrinsic manifold subspace via Gavish–Donoho MP singular values, places deterministic farthest-point cell-state landmarks with bisection-calibrated Kish effective sample sizes, and solves **vectorized batched leave-self-out eigendecomposition GCV Ridge** followed by target-adaptive James–Stein Sparse Bayesian Learning (Tipping ARD) weighted smoothly by $\pi_g^2$, where $\pi_g = \max(0, \frac{R_g^2 - T/N_{\text{eff}}}{R_g^2 + T/N_{\text{eff}}})$.
4. **Self-Stopping Cyclic Directionality, Mirror e-BH & Centered Epistasis Rollout:**
   - **Cyclic Directionality:** On count-bursting ($\kappa_{\text{shot}} > 0.5$) or unimodal leptokurtic TF cores (Sarle bimodality coefficient $BC = (\gamma_1^2 + 1)/\kappa_4 \le 5/9$ and kurtosis $> 3.3$), fits a block-triangular Cyclic Non-Gaussian Equilibrium Flow (`slogdet(I_T - W_TT^T)` + skewed heavy-tailed sinh-arcsinh Student-$t$ innovations) with **convergence-based early stopping** on up to the top 200 active TFs.
   - **Optional Trajectory Flux & Soft Priors:** When `pseudotime` is supplied, adds multi-window distributional weak-form flux and antisymmetric lead-lag currents; optional TF-motif/chromatin/ChIP `prior` matrices enter strictly as mean-1 normalized multiplicative weights and weighted e-BH multipliers.
   - **Split-Sample Mirror e-Values & Weighted e-BH:** Independent cell-split (or donor/batch-split via `split_key`) CATE-Lava Mirror Statistics produce Ren & Barber (2024) thresholded Mirror e-values ($\mathbb{E}_{H_0}[\sum e_j] \le m$ under conditional sign-symmetry) selected by Wang & Ramdas (2022) Weighted e-BH.
   - **Nonlinear `simulate_perturbation`:** Combines unified collider-free log-rate multi-step cyclic propagation with a **centered, non-TF-validated, leak-free 2-fold CV** Gavish–Donoho rank-$R^*$ bilinear TF–TF epistasis head (`tanh(z) - mean(tanh(z))`).

---

## Transparent Constant & Design-Choice Audit

`nomos v1.1.0` eliminates seven v1.0.1 heuristics (the `2%` bulk-gene cutoff, `digamma`/`theta_g` clipping, `0.35·kappa` Hill blend, `mad` floor, `0.65/0.35` perturbation blend + `conv` floor, `pi_js > 0.25` step cutoff, and fixed 180-step Adam budget). The table below transparently separates data-driven invariants from remaining practical design bounds and numerical safeguards:

| Component | Data-Driven Invariant | Fixed Design Bounds / Numerical Constants |
|---|---|---|
| Shot-noise & exposure ($\kappa_{\text{shot}}, \rho_{\text{lib}}, j_g$) | Lattice/Fano $\kappa_{\text{shot}}$; 50/50 gene-split reliability $\rho_{\text{lib}}$; 3-$\sigma$ James–Stein elasticity $j_g$ | $\kappa$ subsample `8,192` cells / `200k` nonzeros; $\kappa > 0.5$ switch; lattice floor $0.05$; low-mean window $(10^{-4}, 2.0)$; non-TF pool guard $|\mathcal{N}| \ge 20$; $\rho_{\text{lib}} \ge 3/\sqrt{N}$; $3\sigma$ $j_g$ gate; `1e4` CP10k target scale; `16,384`-cell exposure median sample |
| CATE-Lava & ranks ($K^*, d^*, R^*$) | Gavish–Donoho (2014) cubic $\omega(\beta)\operatorname{median}(\sigma)$ on isotropic $R_{\mathcal{N}\perp\mathcal{T}}$ | Non-TF bulk guard $|\mathcal{N}| \ge \max(20, T/2)$, $N > T + 10$; TF SVD & residual-sd floor $10^{-6}$; orthogonal excess gate $\min(1, (S_r/\tau_r)^2 - 1)$ (full at $\sqrt{2}\tau_r$); shrink cap $0.999$; $d^* \in [2, 12]$; $R^* \le 20$ (top 64 TFs) |
| Ridge & smooth SBL-ARD | Batched leave-self-out GCV over singular spectrum; smooth James–Stein $\pi_g^2$ | 24-point log grid $[10^{-2.5}, 10^3]\cdot\text{med}(s^2)$; GCV denom floor $0.05$; ARD skip $\pi_g^2 \le 10^{-2}$; $\sigma^2$ dof cap $N_{\text{eff}}/2$ and floor $10^{-5}$; 2 ARD iterations (1 for FDR halves) |
| Local cell states ($M^*, h_m$) | Kish ESS target via 10-step bisection | $M^* \le 14$, $N_{\text{eff,min}} = \max((5 - 2\bar{\pi})T, 120 - 60\bar{\pi})$, target $\max(N_{\text{eff,min}}, N/(0.75 M^*))$; bisection bracket $[0.01, 0.95]$ quantiles; 0.5/0.5 global-local RMS blend |
| Cyclic flow core | Sarle bimodality boundary $BC \le 5/9$; Jarque–Bera $\chi^2_2$ ($p=10^{-4} \Rightarrow 18.42$) SNR; relative-loss early stopping | Kurtosis $> 3.3$ (or $\kappa > 0.5$); top-200 active TFs; Adam `lr=0.05`, batch 512, min 90 / max 300 steps, EMA $0.85$, tol $5\times 10^{-4}$, grad-clip $5$; $\nu \ge 2.5$, scale/tail clamps $\pm 4$/$\pm 1.5$; `slogdet` floor $10^{-6}$ & gate $> -2.0$; SNR $> 0.2$; blend $0.30$ / $0.45$ |
| Optional pseudotime flux | Window count $\operatorname{round}(\sqrt{N}/2)$ | Requires $\ge \max(40, 2T)$ finite cells; clamped to $[6, 16]$ windows; ODE/Granger weights $0.30\bar{\pi}$ / $0.30(1-\bar{\pi})+0.05$; lead-lag $1 + 0.35\tanh(2.5 C)$ |
| Epistasis & rollout | Centered non-TF leak-free 2-fold CV $R^2$ gain | Requires $N \ge 60$ ($\ge 10$ non-TF cols when available); unit-scale $\tanh(z)$; both folds $R^2 > 10^{-3}$ & mean $> 2\times 10^{-3}$; `512`-cell rollout cloud; spectral cap $0.90 \to 0.85$; default `n_steps=5` |
| Streaming & FDR | Independent split CATE-Lava Mirror e-values + weighted e-BH at $\alpha$ | Requires $N \ge 40$ ($\ge 20$ cells/half); streaming threshold $N > 32{,}768$ (chunk size $16{,}384$, 16,384-cell sketch, 4,096-knot mid-rank copula) |

---

## Benchmark Summary

- **Baseline provenance:** `GRNBoost2` is the real installed `arboreto` library (16-worker Dask); `CellOracleRidge`, `PIDC`, `SCODE`, `SINCERITIES`, `PartialCorr`, `Pearson`, and `Lasso` (`LassoLarsIC` on DEV, universal theoretical $\alpha$ on held-out) are clean in-house reference implementations evaluated on identical inputs and TF candidate sets.
- **Perturb-seq evaluation protocol:** All three real CRISPR screens (`Norman 2019`, `Adamson 2016`, and held-out `Replogle 2022 RPE1`) fit **strictly on unperturbed control / non-targeting cells** (raw integer UMI counts; HVGs selected strictly from control cells). Perturbed cells are used solely to define downstream DE ground-truth edges ($q < 0.01, |\Delta| \ge 0.10$) and the shared set of perturbed regulators with $\ge 5$ DE edges evaluated across every method.

### Development Suite (21 Benchmarks — Mean Directed EPR / AUPRC Ratio)

| Method | Stress (4) | BEELINE Syn (5) | BEELINE Cur (6) | BEELINE Real (4) | Perturb-seq DEV (2) | DirAcc (all / 15-traj) |
|---|---:|---:|---:|---:|---:|---:|
| `Pearson` | 2.97 / 3.24 | 3.16 / 2.56 | 1.58 / 1.60 | 1.00 / 0.97 | 7.46 / 4.18 | 0.502 / 0.501 |
| `PartialCorr` | 4.19 / 4.37 | 3.15 / 3.31 | 1.42 / 1.80 | 1.04 / 1.02 | 5.27 / 2.75 | 0.533 / 0.515 |
| `CellOracleRidge` | 3.81 / 4.31 | 3.45 / 3.40 | 1.48 / 1.69 | 1.05 / 1.02 | 7.72 / 4.94 | 0.535 / 0.508 |
| `Lasso` | 3.80 / 4.33 | 3.33 / 3.50 | 1.56 / 1.76 | 1.05 / 1.01 | 6.02 / 2.89 | 0.550 / 0.524 |
| `PIDC` | 3.46 / 3.45 | 3.18 / 2.62 | 1.83 / **1.96** | 1.08 / 1.02 | 2.92 / 1.87 | 0.524 / 0.486 |
| `GRNBoost2` *(arboreto)* | 2.98 / 3.09 | 2.84 / 2.75 | 1.61 / 1.77 | 0.96 / 0.98 | 2.10 / 1.23 | 0.499 / 0.499 |
| `SCODE` *(+pt)* | — | 1.35 / 1.64 | 1.14 / 1.19 | 0.91 / 0.99 | — | — / 0.494 |
| `SINCERITIES` *(+pt)* | — | 1.65 / 2.34 | 1.04 / 1.13 | **1.27 / 1.13** | — | — / 0.583 |
| **`nomos` (obs-only)** | **4.67 / 4.97** | 3.42 / 3.48 | **1.85** / 1.94 | 1.16 / 1.06 | **9.25 / 6.04** | **0.625** / 0.533 |
| **`nomos` (+pseudotime)** | — | **4.72 / 5.11** | 1.73 / 1.76 | 1.13 / 1.04 | — | — / **0.638** |

- **Real CRISPR Screens (`Norman 2019` DEV, `Adamson 2016` DEV, `Replogle 2022 RPE1` Held-Out):** `nomos v1.1.0` ranks first on both `Norman 2019` and `Adamson 2016` on both metrics and first on held-out `Replogle 2022 RPE1` on AUPRC ratio (`2.36` vs `CellOracleRidge 2.32`; `CellOracleRidge` edges EPR `3.25` vs `nomos 3.18`, `Pearson 3.20`), outperforming `GRNBoost2` by **2.5×–5.0×** and `PIDC` by **1.7×–3.2×**:
  - `Norman 2019` (K562 CRISPRa, 11,835 controls, 1,110 genes, 62 TFs, 1,189 DE edges): `nomos` **10.60 / 6.58** (`Dir = 0.79`, `Sign = 0.653`) vs `CellOracleRidge` 9.39 / 5.87, `Pearson` 7.44 / 3.91 (`Sign = 0.711`), `PIDC` 3.36 / 1.95, `GRNBoost2` 2.63 / 1.32 (**4.0× EPR**).
  - `Adamson 2016` (K562 UPR CRISPRi, 7,293 controls, 1,105 genes, 58 regulators, 1,652 DE edges): `nomos` **7.91 / 5.50** (`Sign = 0.562`) vs `Pearson` 7.48 / 4.45 (`Sign = 0.558`), `CellOracleRidge` 6.05 / 4.01, `PIDC` 2.49 / 1.78, `GRNBoost2` 1.57 / 1.13 (**5.0× EPR**).
  - `Replogle 2022 RPE1` (**Held-Out**, 11,485 controls, 1,060 genes, 43 regulators, 3,002 DE edges): `nomos` 3.18 / **2.36** (`Dir = 0.62`; blind v1.0.0 was `3.23 / 2.32`) vs `CellOracleRidge` **3.25** / 2.32 (`Dir = 0.14`), `Pearson` 3.20 / 2.30, `Lasso` 2.62 / 1.76, `PIDC` 1.83 / 1.54, `GRNBoost2` 1.29 / 0.97 (**2.5× EPR**).
- **In-Silico Perturbation & Double-TF Epistasis:** On the synthetic AND/OR epistasis benchmark (`stress_epistasis_and_or`), `nomos` achieves non-additive double-TF epistasis Pearson $r = \mathbf{+0.294}$ (`single_r = +0.517`, `double_r = +0.596`; `PartialCorr` leads linear single/double shift at `+0.811/+0.826` with only `+0.055` epistasis $r$) vs `CellOracleRidge` ($+0.114$), `Lasso` ($+0.109$), `PIDC` ($-0.026$), and `GRNBoost2` ($-0.041$). On real `Norman 2019` shifts from control cells alone, the 2-fold CV epistasis gate remains off (`R_epi = 0`, matching shuffled controls) and the clamped multi-step linear rollout achieves `single_r = 0.084`, `double_r = 0.156` (tied with `CellOracleRidge` `0.155`), and `non-additive r = 0.089` (vs `Lasso` `0.094`, `CellOracleRidge` `0.090`, `GRNBoost2` `0.092 / 0.151 / 0.077`).
- **Balanced Negative-Feedback Cycle (`stress_neg_feedback`):** `nomos v1.1.0` achieves **`DirAcc = 1.00`** (100% causal directionality) and `EPR = 1.77 / AUPRCr = 1.89` vs `GRNBoost2` (`Dir = 0.40, EPR = 1.40`) and `Pearson` (`Dir = 0.50, EPR = 1.21`).

### Held-Out Benchmark Suite (9 Public Benchmarks — All 10 Methods)

The nine held-out benchmarks (`dyn-BFC`, `mCAD` at 0/50/70% dropout, `hHep`, `mHSC-GM`, `mESC-ChIP`, `mESC-LOF/GOF`, and `Replogle 2022 RPE1`) were kept untouched during initial development and first scored blind on v1.0.0 (`nomos` obs-only: `dyn-BFC 2.80/2.93`, `mCAD 0.87/0.85`, `Real 1.13/1.09`, `Replogle RPE1 3.23/2.32`, `DirAcc 0.422`; `+pseudotime`: `dyn-BFC 2.80/2.76`, `mCAD 0.91/0.99`, `Real 1.07/1.05`, `DirAcc 0.510`). The table below reports v1.1.0 scores after canonicalization and bug fixes. *(A fourth held-out screen, `Dixit 2016`, yielded only 1 active regulator with $\ge 5$ DE edges under the standardized filter and was excluded from summary averages.)*

| Method | Held-Out Syn (`dyn-BFC`) | Held-Out Cur (`mCAD` 0/50/70%) | Held-Out Real (4 sets) | Held-Out Perturb (`Replogle RPE1`) | DirAcc (mean) |
|---|---:|---:|---:|---:|---:|
| `Pearson` | 2.00 / 1.59 | 0.83 / 0.82 | 1.11 / 1.06 | 3.20 / 2.30 | 0.498 |
| `PartialCorr` | 2.40 / 2.27 | 0.83 / 0.85 | 0.96 / 0.99 | 1.34 / 1.16 | 0.501 |
| `CellOracleRidge` | 2.40 / 2.26 | 0.83 / 0.90 | 1.07 / 1.05 | **3.25** / 2.32 | 0.442 |
| `Lasso` | 2.40 / 2.14 | 0.79 / 0.92 | 1.07 / 1.04 | 2.62 / 1.76 | 0.510 |
| `PIDC` | 2.40 / 1.97 | 0.87 / 0.84 | 1.13 / 1.06 | 1.83 / 1.54 | 0.522 |
| `GRNBoost2` *(arboreto)* | 2.00 / 1.84 | 0.87 / 0.87 | 1.04 / 1.00 | 1.29 / 0.97 | 0.407 |
| `SCODE` *(+pt)* | 1.20 / 1.67 | 0.83 / 0.81 | **1.22 / 1.16** | — | 0.380 |
| `SINCERITIES` *(+pt)* | 0.40 / 0.90 | 0.91 / **1.02** | 1.07 / 1.04 | — | 0.476 |
| **`nomos` (obs-only)** | **2.80** / 2.91 | 0.87 / 0.86 | 1.06 / 1.05 | 3.18 / **2.36** | 0.475 |
| **`nomos` (+pseudotime)** | **2.80 / 3.11** | **0.95** / 0.98 | 1.05 / 1.03 | — | **0.533** |

---

## Matched-Input Million-Cell Scaling & Empirical Mirror e-BH Audit

![Scaling and Calibration](figures/fig2_nomos_scaling_calibration.png)

Warmed wall-clock runtimes where **every method runs on the exact same structured rank-6 sparse CSR count matrix** ($G = 2{,}000$ genes, $T = 150$ TFs, $K_{\text{conf}} = 27$ active at every scale, including Mirror e-BH):

| Cells ($N$) | `nomos` (H100 GPU) | Peak VRAM | `nomos` (32c CPU) | `GRNBoost2` (16c) | `PIDC` (GPU) | `CellOracleRidge` |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | **6.29 s** | 1.31 GB | 16.22 s | 33.44 s *(5.3× slower)* | 0.99 s | 0.29 s |
| 50,000 | **20.71 s** | 2.42 GB | 54.32 s | 152.19 s *(7.4× slower)* | 3.03 s | 0.90 s |
| 250,000 | **80.68 s** | 2.43 GB | — | — | — | — |
| **1,000,000** | **268.14 s (4.5 min)** | **2.42 GB** | — | — | — | — |

---

## Installation & Quick Start

```bash
pip install nomos-grn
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

# Directed regulons with split-reproducibility q-values and Mirror e-values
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

1. **Mirror e-BH Calibration Scope (Zero Calls on Shuffled/Independent Nulls; Not an FDR Guarantee With True Nonlinear/Confounded Edges):** With collider-free exposure + CATE-Lava, `nomos v1.1.0` achieves **`0` false calls across all independent and shuffled null tests** — pure Gaussian (`0 / 1,485`), library-coupled Poisson-NB (`0 / 1,485`), 3-dominant-gene NB (`0 / 490`), **fully shuffled real `Norman 2019` controls (`0 / 68,758` on 5/5 seeds; `R_epi = 0`)**, and **TF-only shuffled real `Norman 2019` controls (`0 / 68,758` on 5/5 seeds vs `809` real calls; `R_epi = 0`; similarly `0` on shuffled `Adamson` and `Replogle`)** — and keeps false-call share near nominal (`2–6%`) on shuffled regulators embedded inside real Perturb-seq screens. However, **when true regulatory edges are present, empirical FDP at $\alpha = 0.05$ varies widely from `0.03` to `0.92` depending on input distribution, sequencing depth, hidden confounding, and sample size**: unconfounded Gaussian linear networks (`0.03–0.07`) and unconfounded shallow counts at `N=30,000` (`0.05–0.07`, weak/strong hidden factors `0.11–0.25`) stay low, whereas high-depth nonlinear Poisson counts (`0.53–0.90`), large-$N$ skewed-regulator continuous networks after copula transformation (`0.62–0.78`), and heavily confounded networks (`stress_confounded_master = 0.56`) inflate FDP because linear spectral deconfounding cannot separate nonlinear regulator-driven target curvature from hidden confounders. Accordingly, `qvalues`/`selected` should be used as **split-reproducibility filters calibrated against shuffled/independent nulls** (ideally with `split_key=<donor/batch>`), not as universal causal FDR guarantees.
2. **Observational Identifiability & Directionality Limits:** When an unmeasured cofactor is strictly collinear with a single observed TF, observational scRNA-seq alone cannot separate $t \to g$ from $t \leftarrow Z \to g$ without perturbations or motif/chromatin priors (`prior=`). Purely observational directionality on real tissue ChIP-seq / dense cyclic circuits stays near chance (`held-out DirAcc = 0.475` obs-only vs `0.533` with pseudotime).
3. **Homeostatic Negative-Feedback Perturbations:** On `Adamson 2016` (UPR ER-chaperone CRISPRi knockdowns such as `HSPA5`/`SEC61B`), acute chaperone loss triggers compensatory UPR stress induction opposite in sign to basal co-expression; `nomos` leads target-set discovery (`EPR = 7.91, AUPRCr = 5.50`) while signed rollout correlation stays near zero ($r = -0.019$), as for all observational baselines (`CellOracleRidge -0.003`, `Lasso -0.008`, `GRNBoost2 +0.020`).
4. **Densely Cyclic Small Circuits (`mCAD`) & Streaming Approximation:** On tiny 5-gene 70%-dense reciprocal circuits (`mCAD`), single-snapshot methods sit near random (`0.83–0.87`), with `nomos (+pseudotime)` reaching `0.95 / 0.98`. Above `32,768` cells, `nomos` uses a bounded-memory streaming sufficient-statistics approximation (estimating CATE-Lava & manifold landmarks on a `16,384`-cell sketch, holding VRAM flat at `2.42 GB` through `1,000,000` cells); optional pseudotime flux runs on the in-memory path.
5. **Compute Tradeoff:** At 10k–50k cells, plain global ridge (`CellOracleRidge`, `0.3–0.9 s`) and pairwise `PIDC` (`1.0–3.0 s`) are faster than `nomos` (`6.3–20.7 s` GPU), because `nomos` fits multi-scale local cell-state Jacobians, batched leave-self-out GCV + smooth SBL-ARD, the self-stopping cyclic non-Gaussian core, 2-fold CV epistasis, and split-half Mirror e-BH; `nomos` is `7.4×` faster than `GRNBoost2` on matched 50k inputs and scales cleanly to `1M` cells.

---

## License

MIT License — see [LICENSE](LICENSE).
