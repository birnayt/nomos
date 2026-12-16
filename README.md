# nomos

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/nomos/blob/main/paper/NOMOS.pdf)

**Causal gene regulatory network (GRN) inference, context-aware regulons, and nonlinear in-silico perturbation at million-cell scale.**

https://github.com/user-attachments/assets/660e1f7b-fced-461d-8e43-ec10849a3294

*nomos v1.0.1 — Which gene would you follow? (4:50 explainer; [full 1080p60 master MP4](https://github.com/openevidence/nomos/releases/download/v1.2.0/NOMOS_explainer_1080p60.mp4)).*


`nomos` is a GPU- and CPU-native Python library for reconstructing directed transcription factor (TF) $\to$ target regulatory networks from single-cell transcriptomics. Rather than relying on correlational tree regressions (`GRNBoost2` / `GENIE3`) or un-deconfounded cluster-wise linear regressions (`CellOracle`), `nomos` unifies collider-free Empirical-Bayes exposure normalization, non-TF Lava spectral deconfounding, data-driven multi-scale cell-state Jacobians with smooth James–Stein Sparse Bayesian Learning, self-stopping cyclic non-Gaussian directionality, Wang–Zhao–Hastie–Owen **CATE-RR** (Huber-initialized Tukey Biweight IRLS) split-sample Mirror e-BH statistics, and variance-stabilized PR$\to$CP10K combinatorial perturbation rollouts in one unified pipeline.

![Benchmark Overview](figures/fig1_nomos_benchmark_plate.png)

---

## Core Mathematical Architecture (`v1.2.0`)

1. **Collider-Free Count-to-Continuous Canonical State ($\kappa_{\text{shot}} \in [0, 1]$):**
   Estimates a dimensionless shot-noise indicator $\kappa_{\text{shot}}$ from the lattice characteristic function $\mathbb{E}[\cos(2\pi X_{\text{nz}})]^2$ and low-mean Fano floor ($\kappa_{\text{shot}} \approx 1$ on integer UMI counts; $0$ on continuous trajectories or log-normalized matrices).
   - For count inputs ($\kappa_{\text{shot}} > 0.5$), `nomos` avoids Berkson's compositional collider paradox without arbitrary gene-share cutoffs: (i) exogenous cell exposure is computed strictly from the **disjoint non-TF gene pool** (leave-gene-out for pool genes); (ii) shared sequencing-depth reliability $\rho_{\text{lib}} = \max(0, \operatorname{Corr}(\log(1+L_A), \log(1+L_B)))$ is estimated via a 50/50 split of the exposure pool and gated at $3/\sqrt{N}$; (iii) each gene's depth elasticity is shrunk by a 3-$\sigma$ James–Stein positive-part factor $j_g \in [0, 1]$; and (iv) counts map into both a collider-free variance-stabilized log-rate $\log(1 + X_{ig}\cdot s / (1 + j_g(\ell_{ig} - 1)))$ and collider-free **Analytic Pearson Residuals** (Lause et al., 2021) with silent/zero-variance genes masked to exact $0$.
   - For continuous inputs ($\kappa_{\text{shot}} \le 0.5$), applies the Blom / van der Waerden normal-score Gaussian copula (and a mid-rank quantile copula mapper on streaming chunks above `32,768` cells) with relative variance scaling invariant down to $10^{-12}$ magnitude.
2. **Non-TF Soft Lava Spectral Deconfounding & Data-Driven Multi-Scale Cell-State Jacobians:**
   Applies Gavish–Donoho (2014) Marchenko–Pastur soft Lava whitening strictly from the non-TF subspace (filtering silent/all-zero non-TF genes first; note structural `K_conf` counts all non-TF MP spikes, whereas CATE-RR projects out the TF span orthogonally inside Mirror FDR), fits **vectorized batched leave-self-out GCV Ridge** + smooth James–Stein Tipping SBL-ARD ($\pi_g^2$), and combines global and local landmark Jacobians using the **data-driven RMS signal weight** $w_{\text{loc}} = \frac{1}{2}\sqrt{\bar{\pi}}$ (eliminating v1.1's hardcoded `0.5/0.5` local blend) with dimensionless James–Stein $\pi_g^2$ sign stabilization between deconfounded and un-deconfounded collider-free slopes.
3. **Unified Sarle-Gated Cyclic Directionality, Optional Trajectory Flux & Soft Priors:**
   - **Cyclic Directionality:** On unimodal leptokurtic TF cores passing the exact Sarle bimodality boundary ($BC = (\gamma_1^2 + 1)/\kappa_4 \le 5/9$ and kurtosis $> 3.3$, removing v1.1's count-branch bypass), fits a block-triangular Cyclic Non-Gaussian Equilibrium Flow (`slogdet(I_T - W_TT^T)` + skewed heavy-tailed sinh-arcsinh Student-$t$ innovations) with convergence-based early stopping on up to the top 200 active TFs.
   - **Optional Trajectory Flux & Soft Priors:** When `pseudotime` is supplied, adds multi-window distributional weak-form flux and antisymmetric lead-lag currents; optional TF-motif/chromatin/ChIP `prior` matrices enter strictly as mean-1 normalized multiplicative weights and weighted e-BH multipliers.
4. **CATE-RR (Tukey Biweight IRLS) Split-Half Mirror e-BH:**
   Inside each independent cell split (or donor/batch split via `split_key`), fits an un-deconfounded GCV Ridge matrix $\Gamma^{(h)}$ (zero descendant conditioning), estimates isotropic orthogonal non-TF confounder loadings $\hat{\Lambda}_{\mathcal{N}}$ from $R_{\perp} = (I - Q_{\mathcal{T}}Q_{\mathcal{T}}^\top)Z_{\mathcal{N}}$, and removes dense confounder bias via **Wang–Zhao–Hastie–Owen (2017) CATE-RR** (Huber-initialized Tukey Biweight IRLS: $\hat{W}_{\mathcal{N}}^{(h)} = \Gamma_{\mathcal{N}}^{(h)} - \hat{\Omega}^{(h)}\hat{\Lambda}_{\mathcal{N}}^\top$, and collider-free $H_{\text{exact}} = Z_{\mathcal{T}}\hat{\Omega}^{(h)} + H_{\perp}$ for TF–TF). Because sparse true targets are downweighted as outliers by Tukey's Biweight while dense confounders are estimated across the bulk of non-TF genes, $\hat{\Omega} \approx 0$ on unconfounded networks (including skewed Gamma+copula data) and dense confounder bias is strongly reduced on confounded networks, feeding Ren & Barber (2024) Mirror e-values and Wang & Ramdas (2022) Weighted e-BH (valid for data-independent priors).
5. **Variance-Stabilized PR$\to$CP10K In-Silico Perturbation (`simulate_perturbation`):**
   Regresses collider-free **Analytic Pearson Residuals** of TFs onto physical `log1p(CP10K)` expression targets (improving sparse pioneer-TF signal-to-noise in exact physical log-expression units; reduces identically to `Z_log -> Z_log` on continuous inputs), coupled to a centered, non-TF-validated, leak-free 2-fold CV Gavish–Donoho rank-$R^*$ bilinear epistasis head (`tanh(z) - mean(tanh(z))`).

---

## Transparent Constant & Design-Choice Audit

`nomos v1.2.0` eliminates two additional v1.1.0 heuristics — the hardcoded `0.5/0.5` global-local blend (replaced by $w_{\text{loc}} = \frac{1}{2}\sqrt{\bar{\pi}}$) and the `kappa > 0.5` cyclic-core bypass (unified under the exact Sarle $BC \le 5/9$ criterion) — on top of the seven heuristics eliminated in v1.1.0. Remaining practical design bounds and numerical safeguards are listed transparently below:

| Component | Data-Driven Invariant | Fixed Design Bounds / Numerical Constants |
|---|---|---|
| Shot-noise & exposure ($\kappa_{\text{shot}}, \rho_{\text{lib}}, j_g$) | Lattice/Fano $\kappa_{\text{shot}}$; 50/50 gene-split reliability $\rho_{\text{lib}}$; 3-$\sigma$ James–Stein elasticity $j_g$; NB dispersion $\theta_g^{-1}$ | $\kappa$ subsample `8,192` cells / `200k` nonzeros; $\kappa > 0.5$ switch; GPU-fit switch $N > 16{,}384$; relative active-gene floor $10^{-8}\cdot\sigma_{\max}$; Blom offsets $0.375/0.25$ & $[10^{-6}, 1-10^{-6}]$ clip; lattice floor $0.05$; low-mean window $(10^{-4}, 2.0)$; non-TF pool guard $|\mathcal{N}| \ge 20$ (min 4 for split); $\rho_{\text{lib}} \ge 3/\sqrt{N}$; $3\sigma$ $j_g$ gate; `1e4` CP10k scale; `16,384`-cell ref sample; $\theta_g^{-1} \in [10^{-4}, 20]$; PR clip $\pm\sqrt{N}$ |
| Lava, CATE-RR & ranks ($K^*, d^*, R^*$) | Gavish–Donoho (2014) cubic $\omega(\beta)\operatorname{median}(\sigma)$; textbook 95%-efficiency Huber ($1.345$) + Tukey Biweight ($4.685$) IRLS | Active non-TF guard $|\mathcal{N}| \ge \max(20, T/2)$, $N > T + 10$; SVD/MAD/jitter floor $10^{-6}$ ($10^{-5}$ for $H$); shrink cap $0.999$; $8$ Huber + $7$ Tukey IRLS steps (weight-sum guard $\max(K+2, 5)$); $d^* \in [2, 12]$; $R^* \le 20$ (top 64 TFs) |
| Ridge, smooth SBL-ARD & sign | Batched leave-self-out GCV over singular spectrum; smooth James–Stein $\pi_g^2$ & $\pi_g^2$ sign pooling | 24-point log grid $[10^{-2.5}, 10^3]\cdot\text{med}(s^2)$; GCV denom floor $0.05$; $R^2$ clamp $0.99$; ARD skip $\pi_g^2 \le 10^{-2}$; $\sigma^2$ dof cap $N_{\text{eff}}/2$ and floor $10^{-5}$; 2 ARD iterations |
| Local cell states ($M^*, h_m, w_{\text{loc}}$) | Kish ESS target via 10-step bisection; RMS local weight $w_{\text{loc}} = \frac{1}{2}\sqrt{\bar{\pi}}$ | $M^* \le 14$, $N_{\text{eff,min}} = \max((5 - 2\bar{\pi})T, 120 - 60\bar{\pi})$, target $\max(N_{\text{eff,min}}, N/(0.75 M^*))$; bisection bracket $[0.01, 0.95]$ quantiles |
| Cyclic flow core | Sarle bimodality boundary $BC \le 5/9$; Jarque–Bera $\chi^2_2$ ($p=10^{-4} \Rightarrow 18.42$) SNR; relative-loss early stopping | Kurtosis $> 3.3$; top-200 active TFs; Adam `lr=0.05`, batch 512, min 90 / max 300 steps, horseshoe refresh every 30 steps ($[10^{-4}, 10]$), EMA $0.85$, tol $5\times 10^{-4}$, grad-clip $5$; $\nu \ge 2.5$ (init $\log\nu=1.5$), scale/tail clamps $\pm 4$/$\pm 1.5$; `slogdet` floor $10^{-6}$ & gate $> -2.0$; SNR $> 0.2$; blend $0.30$ / $0.45$ |
| Optional pseudotime flux | Window count $\operatorname{round}(\sqrt{N}/2)$ | Requires $\ge \max(40, 2T)$ finite cells; clamped to $[6, 16]$ windows; `dt_w` floor $10^{-3}$; ODE/Granger weights $0.30\bar{\pi}$ / $0.30(1-\bar{\pi})+0.05$; lead-lag $1 + 0.35\tanh(2.5 C)$ |
| Perturbation & epistasis | Variance-stabilized PR$\to$CP10K elasticities; centered non-TF leak-free 2-fold CV $R^2$ gain | PR-CP10K conversion floor $0.25$; epistasis requires $N \ge 60$ ($\ge 10$ non-TF cols when available); both folds $R^2 > 10^{-3}$ & mean $> 2\times 10^{-3}$; `512`-cell rollout cloud; spectral cap $0.90 \to 0.85$; default `n_steps=5` |
| Streaming & Mirror e-BH | Independent split CATE-RR Mirror e-values + weighted e-BH at $\alpha$ | Requires $N \ge 40$ ($\ge 20$ cells/half); streaming threshold $N > 32{,}768$ (default chunk size $8{,}192$, 16,384-cell sketch, 4,096-knot mid-rank copula) |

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
| **`nomos` (obs-only)** | **4.58 / 4.90** | 3.60 / 3.42 | **1.85** / 1.95 | 1.13 / 1.05 | **9.66 / 6.34** | **0.626** / 0.532 |
| **`nomos` (+pseudotime)** | — | **4.72 / 5.10** | 1.73 / 1.76 | 1.14 / 1.05 | — | — / **0.645** |

- **Real CRISPR Screens (`Norman 2019` DEV, `Adamson 2016` DEV, `Replogle 2022 RPE1` Held-Out):** `nomos v1.2.0` ranks **first on all three real CRISPR screens on both EPR and AUPRC ratio** (note: on initial blind v1.0.0, `Replogle RPE1` was `3.23 / 2.32` vs `CellOracleRidge` `3.25 / 2.32`, rising to `3.50 / 2.59` on v1.2.0), outperforming `GRNBoost2` by **2.7×–5.2×** and `PIDC` by **1.9×–3.3×**:
  - `Norman 2019` (K562 CRISPRa, 11,835 controls, 1,110 genes, 62 TFs, 1,189 DE edges): `nomos` **11.19 / 7.02** (`Dir = 0.82`, `Sign = 0.683`) vs `CellOracleRidge` 9.39 / 5.87, `Pearson` 7.44 / 3.91 (`Sign = 0.711`), `PIDC` 3.36 / 1.95, `GRNBoost2` 2.63 / 1.32 (**4.3× EPR**).
  - `Adamson 2016` (K562 UPR CRISPRi, 7,293 controls, 1,105 genes, 58 regulators, 1,652 DE edges): `nomos` **8.14 / 5.65** (`Sign = 0.558`) vs `Pearson` 7.48 / 4.45 (`Sign = 0.558`), `CellOracleRidge` 6.05 / 4.01, `PIDC` 2.49 / 1.78, `GRNBoost2` 1.57 / 1.13 (**5.2× EPR**).
  - `Replogle 2022 RPE1` (**Held-Out**, 11,485 controls, 1,060 genes, 43 regulators, 3,002 DE edges): `nomos` **3.50 / 2.59** (`Dir = 0.70`; blind v1.0.0 was `3.23 / 2.32`) vs `CellOracleRidge` 3.25 / 2.32 (`Dir = 0.14`), `Pearson` 3.20 / 2.30, `Lasso` 2.62 / 1.76, `PIDC` 1.83 / 1.54, `GRNBoost2` 1.29 / 0.97 (**2.7× EPR**).
- **In-Silico Perturbation & Double-TF Epistasis:** On the synthetic AND/OR epistasis benchmark (`stress_epistasis_and_or`), `nomos` achieves non-additive double-TF epistasis Pearson $r = \mathbf{+0.294}$ (`single_r = +0.517`, `double_r = +0.596`) vs `CellOracleRidge` ($+0.114$), `Lasso` ($+0.109$), `PIDC` ($-0.026$), and `GRNBoost2` ($-0.041$). On real `Norman 2019` shifts predicted strictly from unperturbed control cells, the 2-fold CV epistasis gate remains off (`R_epi = 0`, matching shuffled controls) and `nomos`'s variance-stabilized PR$\to$CP10K cyclic rollout ranks **first across all three metrics**: **`single_r = +0.120`**, **`double_r = +0.200`**, and **`non-additive r = +0.101`** (vs `GRNBoost2` `0.092 / 0.151 / 0.077`, `CellOracleRidge` `0.087 / 0.155 / 0.090`, `Lasso` `0.077 / 0.151 / 0.094`).
- **Balanced Negative-Feedback Cycle (`stress_neg_feedback`):** `nomos v1.2.0` achieves **`DirAcc = 1.00`** (100% causal directionality) and `EPR = 1.77 / AUPRCr = 1.89` vs `GRNBoost2` (`Dir = 0.40, EPR = 1.40`) and `Pearson` (`Dir = 0.50, EPR = 1.21`).

### Held-Out Benchmark Suite (9 Public Benchmarks — All 10 Methods)

The nine held-out benchmarks (`dyn-BFC`, `mCAD` at 0/50/70% dropout, `hHep`, `mHSC-GM`, `mESC-ChIP`, `mESC-LOF/GOF`, and `Replogle 2022 RPE1`) were kept untouched during initial development and first scored blind on v1.0.0 (`nomos` obs-only: `dyn-BFC 2.80/2.93`, `mCAD 0.87/0.85`, `Real 1.13/1.09`, `Replogle RPE1 3.23/2.32`, `DirAcc 0.422`; `+pseudotime`: `dyn-BFC 2.80/2.76`, `mCAD 0.91/0.99`, `Real 1.07/1.05`, `DirAcc 0.510`). The table below reports v1.2.0 scores after canonicalization and CATE-RR integration. *(A fourth held-out screen, `Dixit 2016`, yielded only 1 active regulator with $\ge 5$ DE edges under the standardized filter and was excluded from summary averages.)*

| Method | Held-Out Syn (`dyn-BFC`) | Held-Out Cur (`mCAD` 0/50/70%) | Held-Out Real (4 sets) | Held-Out Perturb (`Replogle RPE1`) | DirAcc (mean) |
|---|---:|---:|---:|---:|---:|
| `Pearson` | 2.00 / 1.59 | 0.83 / 0.82 | 1.11 / 1.06 | 3.20 / 2.30 | 0.498 |
| `PartialCorr` | 2.40 / 2.27 | 0.83 / 0.85 | 0.96 / 0.99 | 1.34 / 1.16 | 0.501 |
| `CellOracleRidge` | 2.40 / 2.26 | 0.83 / 0.90 | 1.07 / 1.05 | 3.25 / 2.32 | 0.442 |
| `Lasso` | 2.40 / 2.14 | 0.79 / 0.92 | 1.07 / 1.04 | 2.62 / 1.76 | 0.510 |
| `PIDC` | 2.40 / 1.97 | 0.87 / 0.84 | 1.13 / 1.06 | 1.83 / 1.54 | 0.522 |
| `GRNBoost2` *(arboreto)* | 2.00 / 1.84 | 0.87 / 0.87 | 1.04 / 1.00 | 1.29 / 0.97 | 0.407 |
| `SCODE` *(+pt)* | 1.20 / 1.67 | 0.83 / 0.81 | **1.22 / 1.16** | — | 0.380 |
| `SINCERITIES` *(+pt)* | 0.40 / 0.90 | 0.91 / **1.02** | 1.07 / 1.04 | — | 0.476 |
| **`nomos` (obs-only)** | **2.80** / 2.90 | 0.87 / 0.86 | 1.09 / 1.07 | **3.50 / 2.59** | 0.476 |
| **`nomos` (+pseudotime)** | **2.80 / 3.12** | **0.95** / 0.98 | 1.07 / 1.04 | — | **0.532** |

---

## Matched-Input Million-Cell Scaling & Empirical CATE-RR Mirror e-BH Audit

![Scaling and Calibration](figures/fig2_nomos_scaling_calibration.png)

Warmed wall-clock runtimes where **every method runs on the exact same structured rank-6 sparse CSR count matrix** ($G = 2{,}000$ genes, $T = 150$ TFs, $K_{\text{conf}} = 27$ active at every scale, including CATE-RR Mirror e-BH):

| Cells ($N$) | `nomos` (H100 GPU) | Peak VRAM | `nomos` (32c CPU) | `GRNBoost2` (16c) | `PIDC` (GPU) | `CellOracleRidge` |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | **8.88 s** | 1.54 GB | 29.32 s | 33.44 s *(3.8× slower)* | 0.99 s | 0.29 s |
| 50,000 | **11.32 s** | 2.10 GB | 53.26 s | 152.19 s *(13.4× slower)* | 3.03 s | 0.90 s |
| 250,000 | **19.71 s** | 2.34 GB | — | — | — | — |
| **1,000,000** | **67.35 s (1.1 min)** | **2.09 GB** | — | — | — | — |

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

# Directed regulons with CATE-RR split-half q-values and Mirror e-values
regulons_df = result.regulons(fdr=0.05)

# Cell-state-specific regulatory Jacobian & per-cell TF activity
state0_grn = result.cell_state_regulons(state=0)
activity_df = model.cell_activity(adata, layer="counts")

# Variance-stabilized single- or double-TF perturbation simulation
delta_single = model.simulate_perturbation({"KLF1": 2.0})
delta_double = model.simulate_perturbation({"CEBPE": 1.5, "KLF1": 1.5})
```

---

## Honest Limitations & Tradeoffs

1. **CATE-RR Mirror e-BH Scope (Zero Calls on Nulls; Multi-Seed Non-Null FDP Provenance):** Replacing spectral shrinkage with Wang–Zhao–Hastie–Owen **CATE-RR** (Huber-initialized Tukey Biweight IRLS) inside the split-sample Mirror halves yields **`0` false calls across all five independent and shuffled null suites** (Gaussian `0/1,485`, Poisson-NB depth `0/1,485`, 3-dominant-gene NB `0/490`, 5/5 all-shuffled and 5/5 TF-only-shuffled real `Norman 2019` controls `0/68,758` with `R_epi = 0` vs `1,148` real calls). Across our verified multi-seed non-null audit, empirical FDP at nominal $\alpha = 0.05$ (`100%` recall on all `N=30k–40k` runs) is **`0.030–0.051`** (6-seed mean `0.043`, `0` TF–TF FPs) on skewed Gamma unconfounded networks at `N=32,768` and **`0.036–0.072`** (6-seed mean `0.050`, `0` TF–TF FPs) streaming at `N=40,000`; **`0.043–0.116`** (12-seed mean `0.077`, `0.081` weak / `0.073` strong) on continuous networks with 3 hidden factors at `N=30,000`; and **`0.043–0.072`** (mean `0.060`) on unconfounded shallow counts, **`0.087–0.146`** (mean `0.118`) with weak hidden factors, and **`0.130–0.228`** (mean `0.172`) with strong hidden factors at `N=30,000`. However, high-depth nonlinear Poisson counts (`deep_counts`, 3-seed mean `0.217`, range `0.168–0.267` at `N=30,000`) and dense 80% hidden confounding (`stress_confounded_master`: `FDP = 0.414`, `recall = 0.487`, down from `0.563` in v1.1.0) remain above nominal `0.05`; supplying exogenous donor/batch labels via `split_key=` further reduces cross-environment confounding.
2. **Observational Identifiability & Directionality Limits:** When an unmeasured cofactor is strictly collinear with a single observed TF, observational scRNA-seq alone cannot separate $t \to g$ from $t \leftarrow Z \to g$ without perturbations or motif/chromatin priors (`prior=`). Purely observational directionality on real tissue ChIP-seq / dense cyclic circuits stays near chance (`held-out DirAcc = 0.476` obs-only vs `0.532` with pseudotime).
3. **Homeostatic Negative-Feedback Perturbations:** On `Adamson 2016` (UPR ER-chaperone CRISPRi knockdowns such as `HSPA5`/`SEC61B`), acute chaperone loss triggers compensatory UPR stress induction opposite in sign to basal co-expression; `nomos` leads target-set discovery (`EPR = 8.14, AUPRCr = 5.65`) while signed rollout correlation stays near zero ($r = +0.020$), as for all observational baselines (`CellOracleRidge -0.003`, `Lasso -0.008`, `GRNBoost2 +0.020`).
4. **Densely Cyclic Small Circuits (`mCAD`) & Streaming Approximation:** On tiny 5-gene 70%-dense reciprocal circuits (`mCAD`), single-snapshot methods sit near random (`0.79–0.87`), with `nomos (+pseudotime)` reaching `0.95 / 0.98`. Above `32,768` cells, `nomos` streams in fixed-size blocks on GPU (`chunk_size = 8,192`, estimating structural Lava & per-half CATE-RR orthogonal loadings on a `16,384`-cell sketch, holding VRAM at `2.09–2.34 GB` through `1,000,000` cells); optional pseudotime flux runs on the in-memory path.
5. **Compute Tradeoff:** At 10k–50k cells, plain global ridge (`CellOracleRidge`, `0.3–0.9 s`) and pairwise `PIDC` (`1.0–3.0 s`) are faster than `nomos` (`8.9–11.3 s` GPU), because `nomos` fits multi-scale local cell-state Jacobians, batched leave-self-out GCV + smooth SBL-ARD, 2-fold CV epistasis, and split-half CATE-RR Mirror e-BH; `nomos` is `13.4×` faster than `GRNBoost2` on matched 50k inputs and finishes `1,000,000` cells in `67.4 s`.

---

## License

MIT License — see [LICENSE](LICENSE).
