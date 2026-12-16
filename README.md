# nomos

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/nomos/blob/main/paper/NOMOS.pdf)

**Zero-tuning causal gene regulatory network (GRN) inference, context-aware regulons, and nonlinear in-silico perturbation at million-cell scale.**

https://github.com/user-attachments/assets/660e1f7b-fced-461d-8e43-ec10849a3294

*nomos — Which gene would you follow? (4:50 explainer; [full 1080p60 master MP4](https://github.com/openevidence/nomos/releases/download/v1.3.0/NOMOS_explainer_1080p60.mp4)).*

`nomos` is a GPU- and CPU-native Python library for reconstructing directed transcription factor (TF) $\to$ target regulatory networks from single-cell transcriptomics with **zero dataset-specific tuning knobs**. Rather than relying on correlational tree regressions (`GRNBoost2` / `GENIE3`) or un-deconfounded cluster-wise linear regressions (`CellOracle`), `nomos` runs **one unified chunked-Gram estimator at every sample size $N$** (from small datasets through 1,000,000+ cells), combining smooth count-to-continuous exposure normalization with unit-variance Gaussian copulas, exact full-$N$ correlation-Gram multi-TF Participation-Ratio Lava spectral whitening, converged Empirical-Bayes Sparse Bayesian Learning, branch-resolved manifold-local Fokker–Planck trajectory velocity, unconditional stabilized Vuong cyclic directionality, exact full-$N$ Schur-complement **CATE-RR** (Huber-warm-started Cauchy IRLS) split-sample Mirror e-BH statistics, and strictly monotone contractive combinatorial perturbation rollouts with Functional-ANOVA $\operatorname{Sym}^2$ epistasis.

![Benchmark Overview](figures/fig1_nomos_benchmark_plate.png)

---

## Core Mathematical Architecture (`v1.4.0`)

1. **Smooth Continuous Count-to-Continuous Canonical State ($\kappa \in [0, 1]$):**
   Computes a $C^1$-smooth lattice count-ness weight $\kappa = \max(0, \mathbb{E}[\min(x, 1)^2 \cos(2\pi x)])^2 \in [0, 1]$ over positive entries ($\kappa = 0$ if any entry $< 0$; $\kappa = 1$ identically on nonnegative integer UMI counts; zero discontinuity at `0.5`).
   - Count-space terms use a strictly disjoint non-TF exposure pool (leave-gene-out for pool genes), deterministic variance-rank odd/even split reliability with smooth positive-part shrinkage and exact **Spearman–Brown (1910) full-pool reliability** $\rho_{\text{lib}} = 2 r_{\text{sb}} / (1 + r_{\text{sb}})$, continuous positive-part exposure elasticity $j_g = \operatorname{clip}(1 - 9/t_g^2, 0, 1)$, variance-stabilized log-rates, and Analytic Pearson Residuals (Lause et al., 2021) with silent/zero-variance genes masked to exact $0$.
   - Continuous terms use a single unified mid-rank Blom normal-score Gaussian copula mapper (`8,192` evenly spaced empirical knots) **re-standardized to exact unit variance** per active gene (preventing tied-zero variance heterogeneity on sparse `log1p`-normalized matrices from inflating Marchenko–Pastur confounder rank), blended continuously with count terms: $Z_{\text{canon}} = \kappa Z_{\text{count}} + (1 - \kappa) Z_{\text{copula}}$, $Z_{\text{pert\_in}} = \kappa Z_{\text{PR}} + (1 - \kappa) Z_{\text{canon}}$, $Z_{\text{pert\_out}} = \kappa Z_{\text{CP}} + (1 - \kappa) Z_{\text{canon}}$.
2. **Single-Path Full-$N$ Correlation-Gram Multi-TF Participation-Ratio Lava & Converged SBL-ARD:**
   Accumulates exact full-$N$ $(G \times G)$ centered Gram matrices in bounded-memory chunks (`chunk_size = 8,192`), standardizes to the exact unit-variance correlation Gram (strictly homoskedastic Marchenko–Pastur bulk), and applies Gavish–Donoho (2014) soft Lava whitening over active non-TF genes modulated by each spike's dimensionless **multi-TF Participation Ratio** $\psi_j = 1 - 1 / T_{\text{eff}}(j) \in [0, 1)$ where $T_{\text{eff}}(j) = (\sum_t c_{t, j}^2)^2 / \sum_t c_{t, j}^4$: single-TF master regulons ($T_{\text{eff}} \approx 1 \implies \psi \approx 0$) are protected from erasure while shared multi-TF confounders ($T_{\text{eff}} \gg 1 \implies \psi \to 1$) are fully whitened. Fits one coherent global GRN via vectorized batched leave-self-out GCV Ridge + converged Tipping SBL-ARD (`rel_diff < 1e-3`, up to 8 iterations). Cell-state-specific regulons (`cell_state_regulons(state)`) are fit separately over k-means manifold centroids on full-$N$ PCA coordinates with Kish-ESS bandwidths.
3. **Stabilized Vuong Cyclic Directionality & Branch-Resolved Manifold-Local Trajectory Velocity:**
   - **Cyclic Directionality:** Fits a full-$T$ block-triangular Cyclic Non-Gaussian Equilibrium Flow (`slogdet(I_T - W_TT^T)` + skewed heavy-tailed sinh-arcsinh Student-$t$ innovations) unconditionally on pre-copula TF states using exact full-data chunked gradients. Evaluates out-of-sample stabilized Vuong (1989) likelihood ratios (variance floor $10^{-4}$ preventing degenerate $0/0$ flips when $W_{\text{cyc}} \approx 0$) against both the reversed graph $W_{\text{cyc}}^\top$ and the Gaussian covariance baseline, forming a smooth scale-faithful weight $\lambda_{\text{cyc}} = 0.5 \cdot \exp(-\max(0, -\log|\det|)) \cdot w_{\text{Vuong}} \cdot \text{asym}(W_{\text{cyc}})$ without amplifying near-zero $W_{\text{cyc}}$.
   - **Optional Trajectory Drift & Soft Priors:** When `pseudotime` is supplied, normalizes finite pseudotime to dimensionless $[0, 1]$ (exact affine invariance) and computes exact **branch-resolved manifold-local Fokker–Planck velocities** $\hat{v}_i = \sum_{j \in \mathcal{N}_k(i)} (t_j - t_i)(Z_j - Z_i) / \sum_{j \in \mathcal{N}_k(i)} (t_j - t_i)^2$ over each cell's $k = \max(15, \operatorname{round}(\sqrt{N_v}))$ nearest manifold neighbors (chunked in blocks of 512 cells), fit via SBL-ARD and fused by exact GCV predictive-$R^2$ weighting $\alpha_{\text{ode}, g} = R^2_{\text{ode}, g} / (R^2_{\text{ode}, g} + R^2_{\text{glob}, g})$. Optional `prior` matrices enter strictly as mean-1 normalized multiplicative weights and weighted e-BH multipliers.
4. **Exact Full-$N$ Schur-Complement `CATE-RR` Split-Half Mirror e-BH:**
   From exact full-$N/2$ unit-variance correlation split-half Gram matrices $C^{(1)}, C^{(2)}$, fits GCV Ridge $\Gamma^{(h)}$, computes the exact Schur complement $R_\perp^{(h)\top} R_\perp^{(h)} = C_{\mathcal{N}\mathcal{N}}^{(h)} - C_{\mathcal{N}\mathcal{T}}^{(h)} (C_{\mathcal{T}\mathcal{T}}^{(h)})^+ C_{\mathcal{T}\mathcal{N}}^{(h)}$ over active non-TF genes, estimates $\hat{\Omega}^{(h)}$ via **Huber-warm-started Cauchy IRLS** (5 convex Huber initialization steps followed by smooth redescending strictly positive Cauchy weights $w(u) = 1 / (1 + (u/2.385)^2) \in (0, 1]$, zero OLS fallback, explicit convergence `tol = 1e-4`), and applies exact full-$N/2$ TF–TF Gram deconfounding before Ren & Barber (2024) Mirror e-values and Wang & Ramdas (2022) Weighted e-BH.
5. **Smooth Contractive Perturbation Rollout & Functional-ANOVA $\operatorname{Sym}^2$ Epistasis (`simulate_perturbation`):**
   Uses exact full-$N$ centered `Z_pert_in -> Z_pert_out` elasticities coupled to a **strictly monotone $C^\infty$ spectral contraction** on the recurrent TF–TF block ONLY ($A_{\mathcal{T}\mathcal{T}} \leftarrow A_{\mathcal{T}\mathcal{T}} \cdot \tanh(\rho)/\rho$, leaving non-TF targets unattenuated with zero downward jump) iterated to steady-state convergence (`max |Δ| < 1e-5`), plus a chunked 2-fold CV **Functional-ANOVA $\operatorname{Sym}^2$ epistasis head** over active genes and the active `tanh(Z_tf)` subspace (orthogonalized against linear and odd-saturation terms $[Z_{\mathcal{T}}, \tanh(Z_{\mathcal{T}})]$ with zero $T = 32 \to 33$ cliff and exact silent-gene invariance (symmetric even self-curvature $z_i^2$ can still project onto $\operatorname{Sym}^2$)) scaled by exact 3-SE positive-part out-of-sample James–Stein shrinkage $\gamma_{\text{epi}} = \operatorname{clip}((\hat{S}_{\text{cv}} - 3\,\text{SE}_{\text{cv}}) / \|\hat{R}^{\text{cv}}\|_F^2, 0, 1)$.

---

## Transparent Constant & Design-Choice Audit

`nomos v1.4.0` requires **zero user tuning knobs** and maintains zero discontinuous regime cutoffs, zero non-monotone spectral jumps, zero subsampling estimator swaps, and zero OLS fallback patches. All remaining fixed numerical tolerances and structural bounds are listed openly below:

| Component | Data-Driven Rule | Fixed Numerical Tolerances / Bounds |
|---|---|---|
| Shot-noise & exposure ($\kappa, \rho_{\text{lib}}, j_g$) | $C^1$ lattice $\kappa = \max(0, \mathbb{E}[\min(x,1)^2\cos(2\pi x)])^2$; odd/even rank split + Spearman–Brown $\rho_{\text{lib}} = 2r_{\text{sb}}/(1+r_{\text{sb}})$; $j_g = \operatorname{clip}(1 - 9/t_g^2, 0, 1)$; full-$N$ NB dispersion $\theta_g^{-1}$ | Strictly relative active-gene floor $10^{-8}\cdot\sigma_{\max}$ ($\sigma_{\max} > 0$); Blom $0.375/0.25$ & $[10^{-6}, 1-10^{-6}]$ clip (standardized by fixed reference-knot moments; `1e-30` scale floor); `8,192`-row copula reference; `16,384`-row median reference; `1e4` CP10k scale; exposure floor $10^{-4}$; $\theta_g^{-1} \in [10^{-4}, 20]$; PR clip $\pm\sqrt{N}$ |
| Correlation-Gram IPR-Lava & CATE-RR | Gavish–Donoho (2014) cubic $\omega(\beta)\operatorname{median}(\sigma)$; multi-TF Participation Ratio $\psi_j = 1 - 1/T_{\text{eff}}(j)$; textbook 95%-efficiency Huber ($1.345$, 5 warm-start steps) + smooth Cauchy ($2.385$) IRLS | Active non-TF min $|\mathcal{N}| \ge 3$, $N > T + 2$; eigenvalue/MAD/jitter floors $10^{-12}/10^{-6}/10^{-5}$; shrink cap $0.999$; IRLS `tol=1e-4`, `max_iter=50` |
| GCV Ridge & Converged SBL-ARD | Batched leave-self-out GCV over singular spectrum; adjusted $R^2$ signal weight $\pi_g^2$ | 24-point log grid $[10^{-2.5}, 10^3]\cdot\text{med}(s^2)$; GCV gap floor $10^{-3}$; $\sigma^2$ floor $10^{-6}$; always-on ARD precision floor $10^{-4}$, `tol=1e-3`, `max_iter=8` |
| Cell-state regulons (`state_weights`) | Full-$N$ Gavish–Donoho PCA ($d^* \le 16$); k-means centroids (5 Lloyd steps); auto-expanding Kish-ESS bisection (16 steps) | $N_{\text{eff,min}} = \max(4T, 60)$, $M^* = \max(1, \min(N // N_{\text{eff,min}}, 12))$; stored strictly in `state_weights` (never blended into global `W`) |
| Cyclic flow core | Unconditional full-$T$ sinh-arcsinh Student-$t$ flow (exact full-data chunked gradients); stabilized out-of-sample Vuong (1989) ratio $\times \exp(-\max(0, -\log|\det|)) \times \text{asym}$ | Adam `lr=0.06`, chunk `16,384`, `max_steps=80`, rel-loss `tol=1e-4`, grad-clip $5$; horseshoe refresh every 20 steps ($[10^{-4}, 10]$); $\nu \ge 2.5$ (init $\log\nu=1.5$), scale/tail clamps $\pm 4$/$\pm 1.5$; `slogdet` floor $10^{-6}$; Vuong variance floor $10^{-4}$, $3\sigma$ smooth scale $(z^2 - 9)/(z^2 + 9)$; max cyclic share $0.5$ |
| Optional pseudotime velocity | Affine-normalized $[0, 1]$ pseudotime; manifold-local $k = \max(15, \min(\operatorname{round}(\sqrt{N_v}), N_v-1))$ linear velocity $\hat{v}_i$; exact GCV $R^2$ weight $R^2_{\text{ode}} / (R^2_{\text{ode}} + R^2_{\text{glob}})$ | Requires $N_v \ge 16$ finite cells with $\operatorname{std} > 10^{-8}$; chunk size `512`; `dt_var` floor $10^{-4}$ |
| Perturbation & epistasis | Strictly monotone $\tanh(\rho)/\rho$ TF–TF contraction; 3-SE positive-part out-of-sample James–Stein $\gamma_{\text{epi}}$ over Functional-ANOVA $\operatorname{Sym}^2$ active TF subspace | Steady-state `tol=1e-5` (max 50 steps); TF subspace $d_{\text{tf}} \le 32$, Gavish–Donoho $R^* \le 20$, additive ridge $10^{-4}\cdot N$; `512`-cell evenly spaced cloud |
| Chunking & Mirror e-BH | Exact full-$N$ chunked Grams (`chunk_size = 8,192`); independent split-half CATE-RR Mirror e-values + Weighted e-BH | Minimum $N \ge 4$ ($\ge 4$ cells/half; emits `UserWarning` when skipped) |

---

## Benchmark Summary (`v1.4.0`)

- **Key Advances (`v1.3.0 -> v1.4.0`):** Re-standardizing the Gaussian copula to exact unit variance and introducing multi-TF Participation-Ratio `IPR-Lava` eliminated sparse `log1p` Marchenko–Pastur rank inflation (`K_conf`: `92 -> 5` on `Norman log1p`, `103 -> 8` on `Adamson log1p`, beating Spearman by `+15–17 pp` pooled AUROC on `log1p`-normalized Perturb-seq (`Norman` `0.829` vs `0.663`, `Adamson` `0.837` vs `0.688`)), boosted held-out **`Replogle 2022 RPE1` to an all-time record `3.69 / 2.72`** (`+0.44` EPR and `+0.40` AUPRCr over `CellOracleRidge`), and lifted **`mESC_LOFGOF`** to `1.37 / 1.25`. Branch-resolved manifold-local Fokker–Planck velocity reclaimed **`#1` on `BEELINE Syn (+pt)` (`3.55` EPR)** and jumped **15-trajectory `DirAcc (+pt)` by `+9.3 pp` (`0.451 -> 0.544`, `#2` overall)**, while Functional-ANOVA $\operatorname{Sym}^2$ lifted synthetic epistasis from `+0.148 -> +0.188` (`single_r +0.603`, `double_r +0.686`) and GPU 1M-cell runtime dropped to **`72.8 s` (`1.2 min`, `30.2×` faster than `GRNBoost2` at 50k)** at `0.84–0.88 GB` VRAM.
- **Baseline provenance & Perturb-seq protocol:** `GRNBoost2` is the real installed `arboreto` library (16-worker Dask); `CellOracleRidge`, `PIDC`, `SCODE`, `SINCERITIES`, `PartialCorr`, `Pearson`, and `Lasso` (`LassoLarsIC` on DEV, universal theoretical $\alpha$ on held-out) are clean in-house reference implementations evaluated on identical inputs and TF sets. All three real CRISPR screens (`Norman 2019`, `Adamson 2016`, held-out `Replogle 2022 RPE1`) fit **strictly on unperturbed control cells** (raw integer UMI counts; HVGs from controls only).

### Development Suite (21 Benchmarks — Mean Directed EPR / AUPRC Ratio)

| Method | Stress (4) | BEELINE Syn (5) | BEELINE Cur (6) | BEELINE Real (4) | Perturb-seq DEV (2) | DirAcc (all / 15-traj) |
|---|---:|---:|---:|---:|---:|---:|
| `Pearson` | 2.97 / 3.24 | 3.16 / 2.56 | 1.58 / 1.60 | 1.00 / 0.97 | 7.46 / 4.18 | 0.502 / 0.501 |
| `PartialCorr` | 4.19 / 4.37 | 3.15 / 3.31 | 1.42 / 1.80 | 1.04 / 1.02 | 5.27 / 2.75 | 0.533 / 0.515 |
| `CellOracleRidge` | 3.81 / 4.31 | 3.45 / 3.40 | 1.48 / 1.69 | 1.05 / 1.02 | 7.72 / 4.94 | 0.535 / 0.508 |
| `Lasso` | 3.80 / 4.33 | 3.33 / **3.50** | 1.56 / 1.76 | 1.05 / 1.01 | 6.02 / 2.89 | **0.550** / 0.524 |
| `PIDC` | 3.46 / 3.45 | 3.18 / 2.62 | **1.83 / 1.96** | 1.08 / 1.02 | 2.92 / 1.87 | 0.524 / 0.486 |
| `GRNBoost2` *(arboreto)* | 2.98 / 3.09 | 2.84 / 2.75 | 1.61 / 1.77 | 0.96 / 0.98 | 2.10 / 1.23 | 0.499 / 0.499 |
| `SCODE` *(+pt)* | — | 1.35 / 1.64 | 1.14 / 1.19 | 0.91 / 0.99 | — | — / 0.494 |
| `SINCERITIES` *(+pt)* | — | 1.65 / 2.34 | 1.04 / 1.13 | **1.27 / 1.13** | — | — / **0.583** |
| **`nomos` (obs-only)** | **4.61 / 4.82** | 3.20 / 2.75 | 1.53 / 1.61 | 1.14 / 1.04 | **9.55 / 6.11** | 0.532 / 0.404 |
| **`nomos` (+pseudotime)** | — | **3.55** / 2.91 | 1.53 / 1.58 | 1.04 / 1.02 | — | — / 0.544 |

- **Real CRISPR Screens (`Norman 2019` DEV, `Adamson 2016` DEV, `Replogle 2022 RPE1` Held-Out):** `nomos v1.4.0` ranks **first on all three real CRISPR screens on both EPR and AUPRC ratio** (initial blind v1.0.0 `Replogle RPE1` was `3.23 / 2.32` vs `CellOracleRidge` `3.25 / 2.32`, rising to `3.69 / 2.72` on v1.4.0), outperforming `GRNBoost2` by **2.9×–5.2×** and `PIDC` by **2.0×–3.3×**:
  - `Norman 2019` (K562 CRISPRa, 11,835 controls, 1,110 genes, 62 TFs, 1,189 DE edges): `nomos` **10.99 / 6.77** (`Dir = 0.83`, `Sign = 0.633`) vs `CellOracleRidge` 9.39 / 5.87, `Pearson` 7.44 / 3.91 (`Sign = 0.711`), `PIDC` 3.36 / 1.95, `GRNBoost2` 2.63 / 1.32 (**4.2× EPR**).
  - `Adamson 2016` (K562 UPR CRISPRi, 7,293 controls, 1,105 genes, 58 regulators, 1,652 DE edges): `nomos` **8.12 / 5.46** (`Sign = 0.547`) vs `Pearson` 7.48 / 4.45 (`Sign = 0.558`), `CellOracleRidge` 6.05 / 4.01, `PIDC` 2.49 / 1.78, `GRNBoost2` 1.57 / 1.13 (**5.2× EPR**).
  - `Replogle 2022 RPE1` (**Held-Out**, 11,485 controls, 1,060 genes, 43 regulators, 3,002 DE edges): `nomos` **3.69 / 2.72** (`Dir = 0.67`; blind v1.0.0 was `3.23 / 2.32`) vs `CellOracleRidge` 3.25 / 2.32 (`Dir = 0.14`), `Pearson` 3.20 / 2.30, `Lasso` 2.62 / 1.76, `PIDC` 1.83 / 1.54, `GRNBoost2` 1.29 / 0.97 (**2.9× EPR**).
- **In-Silico Perturbation & Double-TF Epistasis:** On the synthetic AND/OR epistasis benchmark (`stress_epistasis_and_or`), `nomos` leads non-additive double-TF epistasis Pearson $r = \mathbf{+0.188}$ (`single_r = +0.603`, `double_r = +0.686`) vs `CellOracleRidge` ($+0.114$), `Lasso` ($+0.109$), `PIDC` ($-0.026$), and `GRNBoost2` ($-0.041$). On real `Norman 2019` shifts predicted strictly from unperturbed control cells, `nomos` ranks **first across all three metrics**: **`single_r = +0.115`**, **`double_r = +0.188`**, and **`non-additive r = +0.099`** (vs `GRNBoost2` `0.092 / 0.151 / 0.077`, `CellOracleRidge` `0.087 / 0.155 / 0.090`, `Lasso` `0.077 / 0.151 / 0.094`).
- **Balanced Negative-Feedback Cycle (`stress_neg_feedback`):** `nomos v1.4.0` achieves **`DirAcc = 1.00`** (100% causal directionality), `Sign = 0.886`, and **`EPR = 1.86 / AUPRCr = 1.85`** vs `GRNBoost2` (`Dir = 0.40, EPR = 1.40`) and `Pearson` (`Dir = 0.50, EPR = 1.21`).

### Held-Out Benchmark Suite (9 Public Benchmarks — All 10 Methods)

The nine held-out benchmarks (`dyn-BFC`, `mCAD` at 0/50/70% dropout, `hHep`, `mHSC-GM`, `mESC-ChIP`, `mESC-LOF/GOF`, and `Replogle 2022 RPE1`) were kept untouched during initial development and first scored blind on v1.0.0 (`nomos` obs-only: `dyn-BFC 2.80/2.93`, `mCAD 0.87/0.85`, `Real 1.13/1.09`, `Replogle RPE1 3.23/2.32`, `DirAcc 0.422`; `+pseudotime`: `dyn-BFC 2.80/2.76`, `mCAD 0.91/0.99`, `Real 1.07/1.05`, `DirAcc 0.510`). The table below reports exact v1.4.0 scores. *(A fourth held-out screen, `Dixit 2016`, yielded only 1 active regulator with $\ge 5$ DE edges under the standardized filter and was excluded from summary averages.)*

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
| **`nomos` (obs-only)** | **2.40** / 2.19 | 0.83 / 0.79 | 1.10 / 1.06 | **3.69 / 2.72** | 0.460 |
| **`nomos` (+pseudotime)** | **2.40 / 2.36** | 0.87 / 0.81 | 1.04 / 1.03 | — | 0.451 |

---

## Matched-Input Million-Cell Scaling & Empirical CATE-RR Mirror e-BH Audit

![Scaling and Calibration](figures/fig2_nomos_scaling_calibration.png)

Warmed wall-clock runtimes where **every method runs on the exact same structured rank-6 sparse CSR count matrix** ($G = 2{,}000$ genes, $T = 150$ TFs, $K_{\text{conf}} = 27$ active at every scale, including full-$N$ CATE-RR Mirror e-BH; CPU runs set `OMP_NUM_THREADS=4` explicitly to avoid 32-core BLAS/MKL thread contention):

| Cells ($N$) | `nomos` (H100 GPU) | Peak VRAM | `nomos` (4 CPU threads) | `GRNBoost2` (16c) | `PIDC` (GPU) | `CellOracleRidge` |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | **2.45 s** | 0.77 GB | 14.88 s *(2.2× faster)* | 33.44 s *(13.6× slower)* | 0.99 s | 0.29 s |
| 50,000 | **5.04 s** | 0.84 GB | 153.55 s *(~1.0×)* | 152.19 s *(30.2× slower)* | 3.03 s | 0.90 s |
| 250,000 | **18.44 s** | 0.88 GB | — | — | — | — |
| **1,000,000** | **72.81 s (1.2 min)** | **0.84 GB** | — | — | — | — |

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

1. **CATE-RR Mirror e-BH Scope (Zero Calls on Independent/Shuffled Nulls; Multi-Seed Non-Null & Dense-Factor FDP):** With exact full-$N$ Schur-complement **CATE-RR** (Huber-warm-started Cauchy IRLS, zero OLS fallback) inside the split-sample Mirror halves, `nomos v1.4.0` produces **`0` false calls across all five independent and shuffled null suites** (Gaussian `0/1,485`, Poisson-NB depth `0/1,485`, 3-dominant-gene NB `0/490`, 5/5 all-shuffled and 5/5 TF-only-shuffled real `Norman 2019` controls `0/68,758` with `R_epi = 0` vs `942` real calls). Across our 45-run multi-seed non-null audit (`100%` recall on all `N=30k–40k` runs), empirical FDP at nominal $\alpha = 0.05$ is **`0.024–0.057`** (6-seed mean `0.043`, `0` TF–TF FPs) on skewed Gamma unconfounded networks at `N=32,768` and **`0.028–0.057`** (6-seed mean `0.043`, `0` TF–TF FPs) at `N=40,000`; **`0.041–0.111`** (12-seed mean `0.076`: `0.079` weak / `0.073` strong) on continuous networks with 3 hidden factors at `N=30,000`; and **`0.041–0.078`** (mean `0.059`) on unconfounded shallow counts, **`0.085–0.149`** (mean `0.118`) with weak hidden factors, and **`0.140–0.216`** (mean `0.166`) with strong hidden factors at `N=30,000`. However, high-depth nonlinear Poisson counts (`deep_counts`, 3-seed mean `0.240`, range `0.179–0.302` at `N=30,000`; even with oracle true library sizes, nonlinear Poisson shot-noise attenuation leaves `FDP ≈ 0.076`), dense 80% hidden confounding (`stress_confounded_master`, 4,000 cells: `FDP = 0.429`, `recall = 0.494`), and pure nonlinear latent-factor count matrices with zero direct edges (the rank-6 log-Poisson scaling matrix calls `429 / 520 / 1,164 / 4,908` edges from 10k to 1M cells) remain above nominal `0.05`; supplying exogenous donor/batch labels via `split_key=` further reduces cross-environment confounding.
2. **Observational Identifiability & Directionality Limits:** When an unmeasured cofactor is strictly collinear with a single observed TF, observational scRNA-seq alone cannot separate $t \to g$ from $t \leftarrow Z \to g$ without perturbations or motif/chromatin priors (`prior=`). Purely observational directionality on real tissue ChIP-seq remains near chance (`DEV 15-traj DirAcc = 0.404` obs-only, rising to `0.544` with manifold-local pseudotime velocity; `held-out DirAcc = 0.460` obs-only / `0.451` +pt). When the cyclic flow stops at its 80-step Adam cap on weakly cyclic scRNA-seq (e.g. `Adamson`), tiny floating-point or 1-cell perturbations can move `lam_cyc` across `0.00–0.26` (`EPR 8.00–8.28`, `Dir 0.51–0.60`, consistently `#1`). Optional `pseudotime` assumes biologically valid cell ordering (permuted pseudotime can lower EPR) and incurs `O(N^2)` chunked manifold k-NN work (~`24.5 s / 2.2 GB` at 50k cells vs `5.0 s / 0.84 GB` without pseudotime).
3. **Homeostatic Negative-Feedback Perturbations:** On `Adamson 2016` (UPR ER-chaperone CRISPRi knockdowns such as `HSPA5`/`SEC61B`), acute chaperone loss triggers compensatory UPR stress induction opposite in sign to basal co-expression; `nomos` leads target-set discovery (`EPR = 8.12, AUPRCr = 5.46`) while signed rollout correlation stays near zero ($r = +0.031$), as for all observational baselines (`CellOracleRidge -0.003`, `Lasso -0.008`, `GRNBoost2 +0.020`).
4. **Densely Cyclic Small Circuits (`mCAD`) & Curated Boolean Models:** On tiny 5-gene 70%-dense reciprocal circuits (`mCAD`), single-snapshot methods sit near random (`0.79–0.87`), with `nomos (+pseudotime)` reaching `0.87 / 0.81`. Keeping one coherent full-$N$ global structural estimator trades lower mean EPR on curated Boolean models (`BEELINE Cur 1.53` vs `PIDC 1.83`) for continuous, cliff-free behavior across regimes and leading performance on real CRISPR screens and simulated trajectories (`BEELINE Syn +pt 3.55`).
5. **CPU Thread Configuration:** On GPU, `nomos v1.4.0` runs `50,000 × 2,000` in `5.04 s` and `1,000,000 × 2,000` in `72.8 s (1.2 min)` at `0.84–0.88 GB` VRAM. On CPU, set `OMP_NUM_THREADS` explicitly (e.g., `4–16`: `OMP_NUM_THREADS=4` runs 10k in `14.9 s` and 50k in `153.5 s`; leaving `OMP_NUM_THREADS` unset on a 32-core host incurs heavy BLAS/MKL thread contention).

---

## License

MIT License — see [LICENSE](LICENSE).
