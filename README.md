# nomos

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/nomos/blob/main/paper/NOMOS.pdf)

**Zero-tuning causal gene regulatory network (GRN) inference, context-aware regulons, and nonlinear in-silico perturbation at million-cell scale.**

https://github.com/user-attachments/assets/660e1f7b-fced-461d-8e43-ec10849a3294

*nomos v1.0.1 — Which gene would you follow? (4:50 explainer; [full 1080p60 master MP4](https://github.com/openevidence/nomos/releases/download/v1.3.0/NOMOS_explainer_1080p60.mp4)).*


`nomos` is a GPU- and CPU-native Python library for reconstructing directed transcription factor (TF) $\to$ target regulatory networks from single-cell transcriptomics with **zero dataset-specific tuning knobs**. Rather than relying on correlational tree regressions (`GRNBoost2` / `GENIE3`) or un-deconfounded cluster-wise linear regressions (`CellOracle`), `nomos` runs **one unified chunked-Gram estimator at every sample size $N$** (from small datasets through 1,000,000+ cells), combining smooth count-to-continuous exposure normalization, exact full-$N$ non-TF Lava spectral whitening, converged Empirical-Bayes Sparse Bayesian Learning, unconditional Vuong-weighted cyclic non-Gaussian directionality, exact full-$N$ Schur-complement **CATE-RR** (Huber-warm-started Cauchy IRLS) split-sample Mirror e-BH statistics, and strictly monotone contractive combinatorial perturbation rollouts.

![Benchmark Overview](figures/fig1_nomos_benchmark_plate.png)

---

## Core Mathematical Architecture (`v1.3.0`)

1. **Smooth Continuous Count-to-Continuous Canonical State ($\kappa \in [0, 1]$):**
   Computes a $C^1$-smooth lattice count-ness weight $\kappa = \max(0, \mathbb{E}[\min(x, 1)^2 \cos(2\pi x)])^2 \in [0, 1]$ over positive entries ($\kappa = 0$ if any entry $< 0$; $\kappa = 1$ identically on nonnegative integer UMI counts; zero discontinuity at `0.5`).
   - Count-space terms use a strictly disjoint non-TF exposure pool (leave-gene-out for pool genes), deterministic variance-rank odd/even split reliability with smooth unbiased shrinkage $\rho_{\text{lib}} = \max(0, r^2 - 9/N)/r$, continuous positive-part exposure elasticity $j_g = \operatorname{clip}(1 - 9/t_g^2, 0, 1)$, variance-stabilized log-rates, and Analytic Pearson Residuals (Lause et al., 2021) with silent/zero-variance genes masked to exact $0$.
   - Continuous terms use a single unified mid-rank Blom normal-score Gaussian copula mapper (`8,192` evenly spaced empirical knots) at every $N$, blended continuously with count terms: $Z_{\text{canon}} = \kappa Z_{\text{count}} + (1 - \kappa) Z_{\text{copula}}$, $Z_{\text{pert\_in}} = \kappa Z_{\text{PR}} + (1 - \kappa) Z_{\text{canon}}$, $Z_{\text{pert\_out}} = \kappa Z_{\text{CP}} + (1 - \kappa) Z_{\text{canon}}$.
2. **Single-Path Full-$N$ Chunked-Gram Lava & Converged SBL-ARD:**
   Accumulates exact full-$N$ $(G \times G)$ centered Gram matrices in bounded-memory chunks (`chunk_size = 8,192`). Applies exact Gavish–Donoho (2014) Marchenko–Pastur soft Lava whitening strictly over active non-TF genes ($G_{\text{gls}} = G_{\text{full}} - (U_k^\top Z)^\top \operatorname{diag}(2s - s^2)(U_k^\top Z)$), and fits one coherent global GRN via vectorized batched leave-self-out GCV Ridge + converged Tipping SBL-ARD (`rel_diff < 1e-3`, up to 8 iterations). Cell-state-specific regulons (`cell_state_regulons(state)`) are fit separately over k-means manifold centroids on full-$N$ PCA coordinates with Kish-ESS bandwidths.
3. **Unconditional Vuong-Weighted Cyclic Directionality & Affine-Invariant Trajectory Drift:**
   - **Cyclic Directionality:** Fits a full-$T$ block-triangular Cyclic Non-Gaussian Equilibrium Flow (`slogdet(I_T - W_TT^T)` + skewed heavy-tailed sinh-arcsinh Student-$t$ innovations) unconditionally on pre-copula TF states using exact full-data chunked gradients (invariant across chunk boundaries at every $N$, with zero bimodality, kurtosis, SNR, $T$-cap, or pattern-rescue cutoffs). Evaluates out-of-sample Vuong (1989) likelihood ratios against both the reversed graph $W_{\text{cyc}}^\top$ and the Gaussian covariance baseline, forming a smooth continuous weight $\lambda_{\text{cyc}} = 0.5 \cdot \exp(-\max(0, -\log|\det|)) \cdot w_{\text{Vuong}} \cdot \text{asym}(W_{\text{cyc}})$ for one linear convex combination $W_{\mathcal{T}\mathcal{T}} \leftarrow (1 - \lambda_{\text{cyc}}) W_{\mathcal{T}\mathcal{T}} + \lambda_{\text{cyc}} \tilde{W}_{\text{cyc}}$.
   - **Optional Trajectory Drift & Soft Priors:** When `pseudotime` is supplied, normalizes finite pseudotime to dimensionless $[0, 1]$ (exact affine invariance) across $n_{\text{win}} = \operatorname{round}(\sqrt{N_v})$ windows and fuses one weak-form ODE drift regression via symmetric GCV predictive-$R^2$ weighting $\alpha_{\text{ode}, g} = 0.5 R^2_{\text{ode}, g} / (R^2_{\text{ode}, g} + R^2_{\text{glob}, g})$. Optional `prior` matrices enter strictly as mean-1 normalized multiplicative weights and weighted e-BH multipliers.
4. **Exact Full-$N$ Schur-Complement `CATE-RR` Split-Half Mirror e-BH:**
   From exact full-$N/2$ centered split-half Gram matrices $G^{(1)}, G^{(2)}$, fits un-deconfounded GCV Ridge $\Gamma^{(h)}$, computes the exact Schur complement $R_\perp^{(h)\top} R_\perp^{(h)} = G_{\mathcal{N}\mathcal{N}}^{(h)} - G_{\mathcal{N}\mathcal{T}}^{(h)} (G_{\mathcal{T}\mathcal{T}}^{(h)})^+ G_{\mathcal{T}\mathcal{N}}^{(h)}$ over active non-TF genes, estimates $\hat{\Omega}^{(h)}$ via **Huber-warm-started Cauchy IRLS** (5 convex Huber initialization steps followed by smooth redescending strictly positive Cauchy weights $w(u) = 1 / (1 + (u/2.385)^2) \in (0, 1]$, zero OLS fallback, explicit convergence `tol = 1e-4`), and applies exact full-$N/2$ TF–TF Gram deconfounding before Ren & Barber (2024) Mirror e-values and Wang & Ramdas (2022) Weighted e-BH.
5. **Smooth Contractive Perturbation Rollout (`simulate_perturbation`):**
   Uses exact full-$N$ centered `Z_pert_in -> Z_pert_out` elasticities coupled to a **strictly monotone $C^\infty$ spectral contraction** on the recurrent TF–TF block ONLY ($A_{\mathcal{T}\mathcal{T}} \leftarrow A_{\mathcal{T}\mathcal{T}} \cdot \tanh(\rho)/\rho$, leaving non-TF targets unattenuated with zero downward jump) iterated to steady-state convergence (`max |Δ| < 1e-5`), plus a chunked 2-fold CV orthogonally invariant $\operatorname{Sym}^2$ epistasis head over the active `tanh(Z_tf)` subspace (strictly active genes only; invariant to silent genes and continuous across $T$) scaled by exact 3-SE positive-part out-of-sample James–Stein shrinkage $\gamma_{\text{epi}} = \operatorname{clip}((\hat{S}_{\text{cv}} - 3\,\text{SE}_{\text{cv}}) / \|\hat{R}^{\text{cv}}\|_F^2, 0, 1)$.

---

## Transparent Constant & Design-Choice Audit

`nomos v1.3.0` requires **zero user tuning knobs** and removes all discontinuous regime cutoffs, non-monotone spectral jumps, subsampling estimator swaps, and OLS fallback patches from earlier versions. All remaining fixed numerical tolerances and structural bounds are listed openly below:

| Component | Data-Driven Rule | Fixed Numerical Tolerances / Bounds |
|---|---|---|
| Shot-noise & exposure ($\kappa, \rho_{\text{lib}}, j_g$) | $C^1$ lattice $\kappa = \max(0, \mathbb{E}[\min(x,1)^2\cos(2\pi x)])^2$; odd/even rank split $\rho_{\text{lib}} = \max(0, r^2 - 9/N)/r$; $j_g = \operatorname{clip}(1 - 9/t_g^2, 0, 1)$; full-$N$ NB dispersion $\theta_g^{-1}$ | Active-gene floor $10^{-8}\cdot\sigma_{\max}$; Blom $0.375/0.25$ & $[10^{-6}, 1-10^{-6}]$ clip; `8,192`-row copula reference; `16,384`-row median reference; `1e4` CP10k scale; exposure floor $10^{-4}$; $\theta_g^{-1} \in [10^{-4}, 20]$; PR clip $\pm\sqrt{N}$ |
| Exact Gram Lava & CATE-RR | Gavish–Donoho (2014) cubic $\omega(\beta)\operatorname{median}(\sigma)$; textbook 95%-efficiency Huber ($1.345$, 5 warm-start steps) + smooth Cauchy ($2.385$) IRLS | Active non-TF min $|\mathcal{N}| \ge 3$, $N > T + 2$; eigenvalue/MAD/jitter floors $10^{-12}/10^{-6}/10^{-5}$; shrink cap $0.999$; IRLS `tol=1e-4`, `max_iter=50` |
| GCV Ridge & Converged SBL-ARD | Batched leave-self-out GCV over singular spectrum; adjusted $R^2$ signal weight $\pi_g^2$ | 24-point log grid $[10^{-2.5}, 10^3]\cdot\text{med}(s^2)$; GCV gap floor $10^{-3}$; $\sigma^2$ floor $10^{-6}$; ARD precision floor $10^{-5}$, `tol=1e-3`, `max_iter=8` |
| Cell-state regulons (`state_weights`) | Full-$N$ Gavish–Donoho PCA ($d^* \le 16$); k-means centroids (5 Lloyd steps); auto-expanding Kish-ESS bisection (16 steps) | $N_{\text{eff,min}} = \max(4T, 60)$, $M^* = \max(1, \min(N // N_{\text{eff,min}}, 12))$; stored strictly in `state_weights` (never blended into global `W`) |
| Cyclic flow core | Unconditional full-$T$ sinh-arcsinh Student-$t$ flow (exact full-data chunked gradients); out-of-sample Vuong (1989) ratio $\times \exp(-\max(0, -\log|\det|)) \times \text{asym}$ | Adam `lr=0.06`, chunk `16,384`, `max_steps=80`, rel-loss `tol=1e-4`, grad-clip $5$; horseshoe refresh every 20 steps ($[10^{-4}, 10]$); $\nu \ge 2.5$ (init $\log\nu=1.5$), scale/tail clamps $\pm 4$/$\pm 1.5$; `slogdet` floor $10^{-6}$; Vuong $3\sigma$ smooth scale $(z^2 - 9)/(z^2 + 9)$; max cyclic share $0.5$ |
| Optional pseudotime drift | Affine-normalized $[0, 1]$ pseudotime; $n_{\text{win}} = \max(4, \min(\operatorname{round}(\sqrt{N_v}), N_v//4))$; GCV $R^2$ weighting $0.5 R^2_{\text{ode}} / (R^2_{\text{ode}} + R^2_{\text{glob}})$ | Requires $N_v \ge 8$ finite cells with $\operatorname{std} > 10^{-8}$; dimensionless `dt_w` floor $1/(10\,n_{\text{win}})$ |
| Perturbation & epistasis | Strictly monotone $\tanh(\rho)/\rho$ TF–TF contraction; 3-SE positive-part out-of-sample James–Stein $\gamma_{\text{epi}}$ over active $\operatorname{Sym}^2(\tanh(Z_{\mathcal{T}}))$ subspace | Steady-state `tol=1e-5` (max 50 steps); TF subspace $d_{\text{tf}} \le 32$, Gavish–Donoho $R^* \le 20$; `512`-cell evenly spaced cloud |
| Chunking & Mirror e-BH | Exact full-$N$ chunked Grams (`chunk_size = 8,192`); independent split-half CATE-RR Mirror e-values + Weighted e-BH | Minimum $N \ge 4$ ($\ge 4$ cells/half; emits `UserWarning` when skipped) |

---

## Benchmark Summary (`v1.3.0`)

- **Impact of Unified Single-Path Simplification (`v1.2.0 -> v1.3.0`):** Replacing ad-hoc local-to-global blending, 5-constant pseudotime fusion, and discontinuous cyclic/epistasis gates with one coherent full-$N$ mathematical law **improved** real CRISPR screen discovery (`Norman` `11.19 -> 11.38`, `Replogle` `3.50 / 2.57`), real Norman perturbation shifts (`single_r 0.120 -> 0.124`, `double_r 0.200 -> 0.206`, `non-additive 0.101 -> 0.102`), balanced negative-feedback recovery (`1.77 -> 1.95`, `Dir = 1.00`), non-null CATE-RR FDP across 6 of 8 multi-seed regimes, GPU speed at 50k (`11.3 s -> 6.0 s`, `25.3×` faster than `GRNBoost2`), and peak GPU memory (`2.34 GB -> 0.84 GB` flat through 1M cells), while honestly **lowering** synthetic/curated BEELINE trajectory scores (`BEELINE Syn +pt 4.72 -> 3.28`, `BEELINE Cur 1.85 -> 1.58`, `dyn-BFC 2.80 -> 2.40`, `stress_epistasis epi_r 0.294 -> 0.148`). All tables and figures below report exact `v1.3.0` measurements from the frozen release code.
- **Baseline provenance & Perturb-seq protocol:** `GRNBoost2` is the real installed `arboreto` library (16-worker Dask); `CellOracleRidge`, `PIDC`, `SCODE`, `SINCERITIES`, `PartialCorr`, `Pearson`, and `Lasso` (`LassoLarsIC` on DEV, universal theoretical $\alpha$ on held-out) are clean in-house reference implementations evaluated on identical inputs and TF sets. All three real CRISPR screens (`Norman 2019`, `Adamson 2016`, held-out `Replogle 2022 RPE1`) fit **strictly on unperturbed control cells** (raw integer UMI counts; HVGs from controls only).

### Development Suite (21 Benchmarks — Mean Directed EPR / AUPRC Ratio)

| Method | Stress (4) | BEELINE Syn (5) | BEELINE Cur (6) | BEELINE Real (4) | Perturb-seq DEV (2) | DirAcc (all / 15-traj) |
|---|---:|---:|---:|---:|---:|---:|
| `Pearson` | 2.97 / 3.24 | 3.16 / 2.56 | 1.58 / 1.60 | 1.00 / 0.97 | 7.46 / 4.18 | 0.502 / 0.501 |
| `PartialCorr` | 4.19 / 4.37 | 3.15 / 3.31 | 1.42 / 1.80 | 1.04 / 1.02 | 5.27 / 2.75 | 0.533 / 0.515 |
| `CellOracleRidge` | 3.81 / 4.31 | **3.45** / 3.40 | 1.48 / 1.69 | 1.05 / 1.02 | 7.72 / 4.94 | 0.535 / 0.508 |
| `Lasso` | 3.80 / 4.33 | 3.33 / **3.50** | 1.56 / 1.76 | 1.05 / 1.01 | 6.02 / 2.89 | **0.550** / 0.524 |
| `PIDC` | 3.46 / 3.45 | 3.18 / 2.62 | **1.83 / 1.96** | 1.08 / 1.02 | 2.92 / 1.87 | 0.524 / 0.486 |
| `GRNBoost2` *(arboreto)* | 2.98 / 3.09 | 2.84 / 2.75 | 1.61 / 1.77 | 0.96 / 0.98 | 2.10 / 1.23 | 0.499 / 0.499 |
| `SCODE` *(+pt)* | — | 1.35 / 1.64 | 1.14 / 1.19 | 0.91 / 0.99 | — | — / 0.494 |
| `SINCERITIES` *(+pt)* | — | 1.65 / 2.34 | 1.04 / 1.13 | **1.27 / 1.13** | — | — / **0.583** |
| **`nomos` (obs-only)** | **4.62 / 4.84** | 3.20 / 2.74 | 1.55 / 1.61 | 1.12 / 1.04 | **9.74 / 6.26** | 0.532 / 0.400 |
| **`nomos` (+pseudotime)** | — | 3.28 / 2.83 | 1.58 / 1.60 | 1.03 / 1.02 | — | — / 0.451 |

- **Real CRISPR Screens (`Norman 2019` DEV, `Adamson 2016` DEV, `Replogle 2022 RPE1` Held-Out):** `nomos v1.3.0` ranks **first on all three real CRISPR screens on both EPR and AUPRC ratio** (initial blind v1.0.0 `Replogle RPE1` was `3.23 / 2.32` vs `CellOracleRidge` `3.25 / 2.32`, rising to `3.50 / 2.57` on v1.3.0), outperforming `GRNBoost2` by **2.7×–5.1×** and `PIDC` by **1.9×–3.4×**:
  - `Norman 2019` (K562 CRISPRa, 11,835 controls, 1,110 genes, 62 TFs, 1,189 DE edges): `nomos` **11.38 / 6.87** (`Dir = 0.83`, `Sign = 0.627`) vs `CellOracleRidge` 9.39 / 5.87, `Pearson` 7.44 / 3.91 (`Sign = 0.711`), `PIDC` 3.36 / 1.95, `GRNBoost2` 2.63 / 1.32 (**4.3× EPR**).
  - `Adamson 2016` (K562 UPR CRISPRi, 7,293 controls, 1,105 genes, 58 regulators, 1,652 DE edges): `nomos` **8.09 / 5.65** (`Sign = 0.550`) vs `Pearson` 7.48 / 4.45 (`Sign = 0.558`), `CellOracleRidge` 6.05 / 4.01, `PIDC` 2.49 / 1.78, `GRNBoost2` 1.57 / 1.13 (**5.1× EPR**).
  - `Replogle 2022 RPE1` (**Held-Out**, 11,485 controls, 1,060 genes, 43 regulators, 3,002 DE edges): `nomos` **3.50 / 2.57** (`Dir = 0.67`; blind v1.0.0 was `3.23 / 2.32`) vs `CellOracleRidge` 3.25 / 2.32 (`Dir = 0.14`), `Pearson` 3.20 / 2.30, `Lasso` 2.62 / 1.76, `PIDC` 1.83 / 1.54, `GRNBoost2` 1.29 / 0.97 (**2.7× EPR**).
- **In-Silico Perturbation & Double-TF Epistasis:** On the synthetic AND/OR epistasis benchmark (`stress_epistasis_and_or`), `nomos` leads non-additive double-TF epistasis Pearson $r = \mathbf{+0.148}$ (`single_r = +0.601`, `double_r = +0.686`) vs `CellOracleRidge` ($+0.114$), `Lasso` ($+0.109$), `PIDC` ($-0.026$), and `GRNBoost2` ($-0.041$). On real `Norman 2019` shifts predicted strictly from unperturbed control cells, `nomos` ranks **first across all three metrics**: **`single_r = +0.124`**, **`double_r = +0.206`**, and **`non-additive r = +0.102`** (vs `GRNBoost2` `0.092 / 0.151 / 0.077`, `CellOracleRidge` `0.087 / 0.155 / 0.090`, `Lasso` `0.077 / 0.151 / 0.094`).
- **Balanced Negative-Feedback Cycle (`stress_neg_feedback`):** `nomos v1.3.0` achieves **`DirAcc = 1.00`** (100% causal directionality), `Sign = 0.914`, and **`EPR = 1.95 / AUPRCr = 1.90`** vs `GRNBoost2` (`Dir = 0.40, EPR = 1.40`) and `Pearson` (`Dir = 0.50, EPR = 1.21`).

### Held-Out Benchmark Suite (9 Public Benchmarks — All 10 Methods)

The nine held-out benchmarks (`dyn-BFC`, `mCAD` at 0/50/70% dropout, `hHep`, `mHSC-GM`, `mESC-ChIP`, `mESC-LOF/GOF`, and `Replogle 2022 RPE1`) were kept untouched during initial development and first scored blind on v1.0.0 (`nomos` obs-only: `dyn-BFC 2.80/2.93`, `mCAD 0.87/0.85`, `Real 1.13/1.09`, `Replogle RPE1 3.23/2.32`, `DirAcc 0.422`; `+pseudotime`: `dyn-BFC 2.80/2.76`, `mCAD 0.91/0.99`, `Real 1.07/1.05`, `DirAcc 0.510`). The table below reports exact v1.3.0 scores. *(A fourth held-out screen, `Dixit 2016`, yielded only 1 active regulator with $\ge 5$ DE edges under the standardized filter and was excluded from summary averages.)*

| Method | Held-Out Syn (`dyn-BFC`) | Held-Out Cur (`mCAD` 0/50/70%) | Held-Out Real (4 sets) | Held-Out Perturb (`Replogle RPE1`) | DirAcc (mean) |
|---|---:|---:|---:|---:|---:|
| `Pearson` | 2.00 / 1.59 | 0.83 / 0.82 | 1.11 / 1.06 | 3.20 / 2.30 | 0.498 |
| `PartialCorr` | **2.40** / 2.27 | 0.83 / 0.85 | 0.96 / 0.99 | 1.34 / 1.16 | 0.501 |
| `CellOracleRidge` | **2.40** / 2.26 | 0.83 / 0.90 | 1.07 / 1.05 | 3.25 / 2.32 | 0.442 |
| `Lasso` | **2.40** / 2.14 | 0.79 / 0.92 | 1.07 / 1.04 | 2.62 / 1.76 | 0.510 |
| `PIDC` | **2.40** / 1.97 | 0.87 / 0.84 | 1.13 / 1.06 | 1.83 / 1.54 | **0.522** |
| `GRNBoost2` *(arboreto)* | 2.00 / 1.84 | 0.87 / 0.87 | 1.04 / 1.00 | 1.29 / 0.97 | 0.407 |
| `SCODE` *(+pt)* | 1.20 / 1.67 | 0.83 / 0.81 | **1.22 / 1.16** | — | 0.380 |
| `SINCERITIES` *(+pt)* | 0.40 / 0.90 | **0.91 / 1.02** | 1.07 / 1.04 | — | 0.476 |
| **`nomos` (obs-only)** | **2.40** / 2.14 | 0.83 / 0.79 | 1.09 / 1.06 | **3.50 / 2.57** | 0.479 |
| **`nomos` (+pseudotime)** | **2.40 / 2.39** | 0.87 / 0.81 | 1.08 / 1.06 | — | 0.461 |

---

## Matched-Input Million-Cell Scaling & Empirical CATE-RR Mirror e-BH Audit

![Scaling and Calibration](figures/fig2_nomos_scaling_calibration.png)

Warmed wall-clock runtimes where **every method runs on the exact same structured rank-6 sparse CSR count matrix** ($G = 2{,}000$ genes, $T = 150$ TFs, $K_{\text{conf}} = 27$ active at every scale, including full-$N$ CATE-RR Mirror e-BH; CPU runs set `OMP_NUM_THREADS=4` explicitly; leaving `OMP_NUM_THREADS` unset on a 32-core machine incurs heavy BLAS/MKL contention):

| Cells ($N$) | `nomos` (H100 GPU) | Peak VRAM | `nomos` (4 CPU threads) | `GRNBoost2` (16c) | `PIDC` (GPU) | `CellOracleRidge` |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | **2.76 s** | 0.77 GB | 18.88 s *(1.8× faster)* | 33.44 s *(12.1× slower)* | 0.99 s | 0.29 s |
| 50,000 | **6.02 s** | 0.84 GB | 74.12 s *(2.1× faster)* | 152.19 s *(25.3× slower)* | 3.03 s | 0.90 s |
| 250,000 | **28.61 s** | 0.84 GB | — | — | — | — |
| **1,000,000** | **152.82 s (2.5 min)** | **0.84 GB** | — | — | — | — |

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

# Directed regulons with exact full-N CATE-RR split-half q-values and Mirror e-values
regulons_df = result.regulons(fdr=0.05)

# Cell-state-specific regulatory Jacobian & per-cell TF activity
state0_grn = result.cell_state_regulons(state=0)
activity_df = model.cell_activity(adata, layer="counts")

# Smooth contractive single- or double-TF perturbation simulation
delta_single = model.simulate_perturbation({"KLF1": 2.0})
delta_double = model.simulate_perturbation({"CEBPE": 1.5, "KLF1": 1.5})
```

---

## Honest Limitations & Tradeoffs

1. **CATE-RR Mirror e-BH Scope (Zero Calls on Independent/Shuffled Nulls; Multi-Seed Non-Null & Dense-Factor FDP):** With exact full-$N$ Schur-complement **CATE-RR** (Huber-warm-started Cauchy IRLS, zero OLS fallback) inside the split-sample Mirror halves, `nomos v1.3.0` produces **`0` false calls across all five independent and shuffled null suites** (Gaussian `0/1,485`, Poisson-NB depth `0/1,485`, 3-dominant-gene NB `0/490`, 5/5 all-shuffled and 5/5 TF-only-shuffled real `Norman 2019` controls `0/68,758` with `R_epi = 0` vs `986` real calls). Across our 45-run multi-seed non-null audit (`100%` recall on all `N=30k–40k` runs), empirical FDP at nominal $\alpha = 0.05$ is **`0.026–0.057`** (6-seed mean `0.043`, `0` TF–TF FPs) on skewed Gamma unconfounded networks at `N=32,768` and **`0.030–0.061`** (6-seed mean `0.044`, `0` TF–TF FPs) at `N=40,000`; **`0.041–0.112`** (12-seed mean `0.076`: `0.080` weak / `0.072` strong) on continuous networks with 3 hidden factors at `N=30,000`; and **`0.043–0.072`** (mean `0.058`) on unconfounded shallow counts, **`0.085–0.149`** (mean `0.116`) with weak hidden factors, and **`0.135–0.217`** (mean `0.165`) with strong hidden factors at `N=30,000`. However, high-depth nonlinear Poisson counts (`deep_counts`, 3-seed mean `0.224`, range `0.174–0.274` at `N=30,000`), dense 80% hidden confounding (`stress_confounded_master`, 4,000 cells: `FDP = 0.408`, `recall = 0.481`), and pure nonlinear latent-factor count matrices with zero direct edges (the rank-6 log-Poisson scaling matrix calls `431 / 520 / 1,162 / 4,924` edges from 10k to 1M cells) remain above nominal `0.05`; supplying exogenous donor/batch labels via `split_key=` further reduces cross-environment confounding.
2. **Observational Identifiability & Directionality Limits:** When an unmeasured cofactor is strictly collinear with a single observed TF, observational scRNA-seq alone cannot separate $t \to g$ from $t \leftarrow Z \to g$ without perturbations or motif/chromatin priors (`prior=`). Purely observational directionality on real tissue ChIP-seq / dense cyclic circuits remains near chance (`DEV 15-traj DirAcc = 0.400` obs-only vs `0.451` with pseudotime; `held-out DirAcc = 0.479` obs-only vs `0.461` with pseudotime). Additionally, when the fitted cyclic TF–TF matrix is near zero, the Vuong likelihood-difference variance shrinks and $\lambda_{\text{cyc}}$ can vary between `0` and `~0.18` under single-cell subsampling (shifting TF–TF directionality by a few points while leaving screen EPR within `~1%`).
3. **Homeostatic Negative-Feedback Perturbations:** On `Adamson 2016` (UPR ER-chaperone CRISPRi knockdowns such as `HSPA5`/`SEC61B`), acute chaperone loss triggers compensatory UPR stress induction opposite in sign to basal co-expression; `nomos` leads target-set discovery (`EPR = 8.09, AUPRCr = 5.65`) while signed rollout correlation stays near zero ($r = +0.021$), as for all observational baselines (`CellOracleRidge -0.003`, `Lasso -0.008`, `GRNBoost2 +0.020`).
4. **Densely Cyclic Small Circuits (`mCAD`) & Synthetic Nonlinear Trajectories:** On tiny 5-gene 70%-dense reciprocal circuits (`mCAD`), single-snapshot methods sit near random (`0.79–0.87`), with `nomos (+pseudotime)` reaching `0.87 / 0.81`. Removing heuristic local-to-global blending and 5-constant pseudotime fusion yields one coherent full-$N$ global estimator, trading lower scores on synthetic nonlinear trajectories (`BEELINE Syn 3.20 / 3.28 +pt`, `BEELINE Cur 1.55 / 1.58 +pt`) for continuous, cliff-free behavior across regimes.
5. **CPU Thread Configuration:** On GPU, `nomos v1.3.0` runs `50,000 × 2,000` in `6.02 s` and `1,000,000 × 2,000` in `2.5 min` at `0.84 GB` VRAM. On CPU, set `OMP_NUM_THREADS` explicitly (e.g., `4–16`: `OMP_NUM_THREADS=4` runs 10k in `18.9 s` and 50k in `74.1 s`, and `16` threads runs 10k in `12.3 s`; left unset on a 32-core host, the same 10k fit took `348 s` due to MKL thread contention).

---

## License

MIT License — see [LICENSE](LICENSE).
