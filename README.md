# nomos

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/nomos/blob/main/paper/NOMOS.pdf)

**Zero-tuning causal gene regulatory network (GRN) inference, context-aware regulons, and nonlinear in-silico perturbation at human-atlas scale.**

https://github.com/user-attachments/assets/660e1f7b-fced-461d-8e43-ec10849a3294

*nomos — Which gene would you follow? (4:50 explainer; [full 1080p60 master MP4](https://github.com/openevidence/nomos/releases/download/v1.3.0/NOMOS_explainer_1080p60.mp4)).*

`nomos` is a GPU- and CPU-native Python library for reconstructing directed transcription factor (TF) $\to$ target regulatory networks from single-cell transcriptomics with **zero dataset-specific tuning knobs**. Rather than relying on correlational tree regressions (`GRNBoost2` / `GENIE3`) or un-deconfounded cluster-wise linear regressions (`CellOracle`), `nomos` runs **one unified streaming estimator at every sample size $N$ and transcriptome width $G$**—from small benchmarks through **500,000+ cells $\times$ 35,000 full-transcriptome genes $\times$ 1,600 human TFs in `12.35 GB` GPU VRAM (`391.0 s`)**—combining smooth count-to-continuous exposure normalization with GPU-vectorized reference-moment Gaussian copulas, matrix-free adaptive randomized-subspace spectral whitening, exact closed-form Schur leave-self-out ridge (with in-regression `prior_mask` conditioning), exact within-group donor/batch Gram downdating, zero-diagonal local-linear streaming trajectory velocity with mRNA self-degradation, $T$-invariant contractive cyclic directionality, exact Frisch–Waugh–Lovell (FWL) **CATE-RR** split-half Mirror e-BH statistics, and Bayesian MAP mutilated-SEM interventional perturbation fusion.

---

## Key Capabilities & Mathematical Architecture

1. **Smooth Count-to-Continuous Canonical State (`src/nomos/_canonical.py`):**
   - Computes a $C^1$-smooth lattice count-ness weight $\kappa = \max\!\big(0, \mathbb{E}[\min(x, 1)^2 \cos(2\pi x)]\big)^2 \in [0, 1]$ over all $x > 0$ (chunked over sparse `X.data` in bounded RAM; `0.0` if any entry is negative), smoothly blending leave-gene-out Spearman–Brown exposure normalization with a GPU-vectorized, strictly row-independent Blom Gaussian copula fitted on up to 8,192 reference knots (with exact float64 standardization and rare-gene preservation).
   - Nonnegative fractional counts (e.g., EM-quantified or ambient-corrected matrices with $0 < \kappa < 1$) smoothly receive exposure normalization on both shares, and backed sparse `h5ad` and CSC sparse matrices are handled natively.
2. **Unified Exact-Trace Spectral Deconfounding & Exact Within-Group Donor/Batch Adjustment (`src/nomos/_solver.py`):**
   - Uses one universal Gavish–Donoho (2014) Theorem 1 exact-trace spectral threshold across every transcriptome width $G$: exact materialized correlation-Gram `eigh` for $G \le 2{,}048$, and **matrix-free 3-power-iteration randomized-subspace streaming** with automatic rank doubling (`128 -> 256 -> 512`, emitting a `UserWarning` if the 512 ceiling ever saturates) for $G > 2{,}048$ (zero $(G \times G)$ allocation, zero LAPACK `int32` `n >= 32,766` overflow, `corr = 0.99998` between unpadded and 2,049-gene padded `Norman` in `v2.0.0`).
   - Modulates each non-TF spike's shrinkage by its $T$-independent confounder fraction $\psi_j = 1 - r^2_j / T_{\text{eff}}(j) \in [0, 1]$, protecting true single-TF master regulons ($r^2_j \to 1, T_{\text{eff}} \to 1 \implies \psi_j \to 0$) while deconfounding shared latent factors even when $T = 1$.
   - Optional **`batch_key` / `donor_key`** removes donor/batch fixed effects via an exact closed-form rank-$D$ downdate of both full and split-half streaming Grams and uses cell-count-balanced group partitioning across Mirror e-BH, epistasis CV, and cyclic CV splits.
3. **Closed-Form Schur Leave-Self-Out Ridge, In-Regression `prior_mask` & Cell-State Regulons (`src/nomos/_solver.py`):**
   - Solves leave-self-out TF $\to$ TF GCV Ridge in exact closed form from a single $(T \times T)$ eigendecomposition ($O(24 T^2)$ instead of $T$ separate $(T-1)\times(T-1)$ eigendecompositions; `0.27 s` at $T = 1{,}600, G = 2{,}000$ including GPU eigendecomposition setup) with smooth $C^1$ 3-point log-$\alpha$ parabolic refinement. When `prior_mask` is supplied, candidate masking is enforced directly inside each per-gene ridge regression (grouped by unique mask pattern) rather than post-hoc.
   - Supports user-labeled cell-type regulons via **`groupby`** (`res.cell_state_regulons("T_cell")`) or converged Lloyd k-means landmarks (`model.assign_states(data)`), both using exact leave-self-out TF ridge so TF $\to$ TF edges are preserved inside every cell state.
4. **$T$-Invariant Contractive Cyclic Directionality & Streaming Sparse-Operator Trajectory Velocity (`src/nomos/_solver.py`):**
   - Smooth spectral contraction $W_{\text{eff}} = W_{\text{off}} \cdot (1 - 10^{-4}) \tanh(\sigma_{\max}) / \sigma_{\max}$ (evaluating exact $\sigma_{\max}$ via SVD in `no_grad` with a $10^{-4}$ IEEE-754 float32 rounding guard and routing gradients through 8-step deterministic non-uniform power iteration) certifies $\|W_{\text{eff}}\|_2 < 1$, $\rho(W_{\text{eff}}) < 1$, and $\det(I - W_{\text{eff}}^\top) > 0$ even on repeated singular values and float32 matrices. The 3-way out-of-sample Vuong test refits per-column SHASH-$t$ noise parameters on training residuals for both $W_{\text{cyc}}^\top$ and $W = 0$ before scoring held-out cells, and projects raw TF states onto confounder factors in their own centered units.
   - Optional `pseudotime` builds a strictly **zero-diagonal** centered leave-self-out local-linear velocity operator $L$ ($w_{ii} = 0$, $\sum_j w_{ij} = 0$, $\sum_j w_{ij}(t_j - t_i) = 1$, even under coordinate ties) and solves the linearized mRNA ODE $dZ_g/dt = -\gamma_g Z_g + Z_{\mathcal{T}} w_g$ ($\gamma_g \ge 0$) via a rank-1 Schur decay estimate (exact at fixed ridge weights), eliminating zero-lag instantaneous noise bias.
5. **Exact Clamped Steady-State Perturbation, Functional-ANOVA $\operatorname{Sym}^2$ Epistasis & Optional Interventional Fusion (`src/nomos/api.py`, `_solver.py`):**
   - Deconfounds the perturbation Jacobian $W_{\text{pert}}$ by projecting out the TF-orthogonal Schur-residual spikes $\hat{W}$ via exact FWL, uses a low-rank $(G \times T)$ propagator with monotone $C^\infty$ contraction $A_{\mathcal{T}\mathcal{T}} \leftarrow A_{\mathcal{T}\mathcal{T}} \cdot \tanh(\rho)/\rho$, and solves clamped steady-state knockdowns/activations exactly in one $(T \times T)$ linear solve (`n_steps=None`), optionally targeted to a specific cell state via `state=...`.
   - Adds a 2-fold CV 3-SE James–Stein **Functional-ANOVA $\operatorname{Sym}^2$ epistasis head** orthogonalized against $[Z_{\mathcal{T}}, \tanh(Z_{\mathcal{T}})]$ evaluated on the linearly propagated steady-state TF shifts (so indirect TF cascades participate in epistasis; note: symmetric even self-curvature $z_i^2$ can still project onto $\operatorname{Sym}^2$).
   - Optional **`perturbation_key` + `control_label`** supports single-TF and combinatorial `TF1+TF2` labels with Mantel–Haenszel within-batch stratification when `batch_key` is set, fusing matched-unit contrasts via an exact **Bayesian MAP mutilated-SEM (`do`-operator)** update $(X_w^\top X_w + I)(W - W_{\text{obs}}) = X_w^\top (Y_w - X_w W_{\text{obs}})$ with row downdates on intervened TFs and a smooth 3-SE efficacy gate $\alpha_{\text{eff}} = \operatorname{clip}(1 - 9/t_{\text{tf}}^2, 0, 1)$ (strictly zero whenever any targeted TF has $|t_{\text{tf}}| \le 3$).
6. **Exact FWL CATE-RR Mirror e-BH & Unit-Invariant Prior / Hard Candidate Masking (`src/nomos/_canonical.py`, `api.py`):**
   - Estimates $\Omega$ in unrotated space using a single shared (gene-independent) pooled-GCV ridge penalty $\alpha_0$ (memory-tiled Huber-warm-started Cauchy IRLS), then projects $H = X\Omega + W$ out of $(C_{\mathcal{T}\mathcal{T}}, C_{\mathcal{T}G}, \operatorname{diag}(C))$ via the exact FWL Schur complement before per-gene ridge + Mirror e-BH (`0` false calls across all synthetic and 10/10 shuffled real-count null suites).
   - Supports scale-invariant soft **`prior`** weights applied *before* thresholding ($\tilde{M} = w \cdot M$, preserving finite-sample compound e-value validity under symmetric independent null mirror signs and `selected == (qvalues <= alpha)` consistency with float64 `qvalues`) AND hard **`prior_mask`** boolean matrices/DataFrames (aligned by TF/gene name and enforced inside regression).

### Transparent Disclosure of Fixed Dimensionless Constants
`nomos` exposes **zero dataset-specific tuning knobs**. Fixed dimensionless constants and hardware bounds remain in code and are documented openly here:

| Component | Fixed Constant / Bound | Role |
|---|---|---|
| Shot-noise detector | $\min(x, 1)^2 \cos(2\pi x)$ over $x > 0$ | $C^1$-smooth lattice count-ness weight $\kappa \in [0, 1]$ (`1.0` on integers, `0.0` on signed or tiny floats). |
| Exposure & shrinkage boundaries | $3\sigma$ ($9/N$, $9/t^2$, $3\,\mathrm{SE}$, $z^2 = 9$); $10^4 / \text{med\_pool}$; $\theta^{-1} \in [10^{-4}, 20]$ | Smooth 3-SE null shrinkage; CP10K log scaling; overdispersion guard. |
| Reference / tiling bounds | `chunk_size=8192` (auto-capped to `32M/G`); `max_knots=8192`; `16,384` median ref; `512` baseline cloud; `G > 2,048` matrix-free (`r=128->256->512`, 3 power iters); `64M` cyclic GPU cap | Bounded RAM & GPU VRAM (`12.35 GB` at `500k × 35k × 1,600`). |
| Schur LOO GCV ridge & CATE-RR shared $\alpha_0$ | 24-pt log-grid $[10^{-2.5}, 10^3]\cdot\text{med}(s^2)$ + 3-pt parabolic refinement; gap $\ge 10^{-3}$; 20-pt shared-$\alpha_0$ log-grid $[10^{-3.5}, 10^{2.5}]\cdot\text{med}(s^2)$ | Scale-invariant GCV ridge (with in-regression `prior_mask`) and unrotated CATE-RR estimation. |
| CATE-RR IRLS | 5 Huber warm-start steps ($c=1.345$), up to 45 Cauchy steps ($c=2.385$), `tol=1e-4` | Strictly positive robust regression weights tiled to $\le 32\text{M}$ floats/block. |
| Cyclic flow & trajectory velocity | Exact SVD $\sigma_{\max}$ with $10^{-4}$ float32 margin + 8 power-iter gradient steps; `lr = 0.06 / sqrt(max(T_a/4, 1))`, up to 100 flow steps + 60 noise-refit steps (`lr=0.1`, `tol=1e-4`), max blend $0.5$, Vuong floor $10^{-4}$, RMS scale match; $k_{\text{nn}} = \min(\max(15, \operatorname{round}(\sqrt{N_v})), 128)$, `dt_var` $\ge 10^{-4}$, $\gamma_g$ denom floor $10^{-4} \|z_g\|^2$, RMS match | $T$-invariant contractive cyclic directionality and zero-diagonal local-linear ODE velocity fusion. |
| Interventional MAP fusion | Prior precision $I$ (centered at $W_{\text{obs}}$ in standardized units); minimum $5$ cells per perturbation | Exact Bayesian MAP mutilated-SEM posterior update (`do`-operator). |
| Cell-state & epistasis subspaces | $d_{\text{man}} \le 32$; $M_{\text{states}} \le \min(16, 64\text{M}/(TG))$, min ESS $\max(4T, 250)$, Lloyd `tol=1e-4` (up to 50 steps); $d_{\text{tf}} \le 32$, $R_{\text{epi}} \le 20$, additive ridge $10^{-4} N$ | Bounded-memory state landmarks and null-calibrated $\operatorname{Sym}^2$ epistasis. |
| Perturbation propagator | $A_{\mathcal{T}\mathcal{T}} \leftarrow A_{\mathcal{T}\mathcal{T}} \cdot \tanh(\rho)/\rho$ | Monotone $C^\infty$ spectral contraction; exact clamped $(T \times T)$ steady-state solve when `n_steps=None`. |

---

## Benchmarks & Verified Performance (`v2.1.0`, Frozen Source `b882c6cef49bffa1`)

Every `v2.1.0` `nomos` accuracy, perturbation, single-seed FDR, null-calibration, and `500k × 35k × 1,600` scaling number below is generated directly from a single frozen-code run of `nomos v2.1.0` (0 tuning changes across all 30 datasets; `code_sha256_16 = b882c6cef49bffa1`, first 16 hex chars of SHA-256 over plain byte concatenation of sorted `src/nomos/*.py`). Sections explicitly tagged `v2.0.0` (incumbent baselines, the `log1p(CP10K)` robustness check, the three non-`35k` flagship scaling rows, the matched `10k–1M` scaling table, and the 45-run multi-seed FDP block) are carried over unchanged from the `v2.0.0` release run.

![nomos benchmark comparison plate](figures/fig1_nomos_benchmark_plate.png)

*(Summary plates show the `v2.0.0` baseline comparison; all updated `v2.1.0` metrics are reported in the text and tables below.)*

### 1. Real CRISPR Perturb-seq Screens — `#1` Across All Three Screens & All Real Perturbation Shifts

Evaluated strictly on unperturbed control cells against experimentally measured Perturb-seq DE targets (`Norman 2019` K562 CRISPRa, `Adamson 2016` K562 UPR CRISPRi, and held-out `Replogle 2022` RPE1 essential-gene CRISPRi):

- **`nomos` ranks `#1` on BOTH EPR and AUPRC ratio across all 3 real CRISPR screens**, outperforming `GRNBoost2` by **2.8×–5.2×** and `PIDC` by **2.0×–3.3×** in EPR:
  - `Norman 2019` (11,835 controls, 1,110 genes, 62 regulators, 1,189 DE edges): `nomos` **`10.80 / 6.97`** (`Dir = 0.85`, `Sign = 0.633`, up from `0.81` Dir in `v2.0.0`) vs `CellOracleRidge` 9.39 / 5.87, `Pearson` 7.44 / 3.91, `PartialCorr` 5.88 / 2.90, `PIDC` 3.36 / 1.95, `GRNBoost2` 2.63 / 1.32.
  - `Adamson 2016` (7,293 controls, 1,105 genes, 58 regulators, 1,652 DE edges): `nomos` **`8.21 / 5.70`** (`Dir = 0.60`, `Sign = 0.551`) vs `Pearson` 7.48 / 4.45, `CellOracleRidge` 6.05 / 4.01, `PIDC` 2.49 / 1.78, `GRNBoost2` 1.57 / 1.13.
  - **Held-Out `Replogle 2022 RPE1`** (11,485 controls, 1,060 genes, 43 regulators, 3,002 DE edges): `nomos` **`3.52 / 2.60`** (`Dir = 0.68`) vs `CellOracleRidge` 3.25 / 2.32, `Lasso` 2.62 / 1.76, `PIDC` 1.83 / 1.54, `PartialCorr` 1.34 / 1.16, `GRNBoost2` 1.29 / 0.97.
- **`log1p(CP10K)` continuous input robustness (`v2.0.0` carry-over):** On `log1p(CP10K)`-normalized `Norman` and `Adamson`, `nomos` beats plain Spearman by **`+17.8 pp`** (`0.8416` vs `0.6632`, `K_conf = 5`) and **`+15.0 pp`** (`0.8381` vs `0.6880`, `K_conf = 8`) pooled AUROC.
- **In-Silico Single, Double & Non-Additive Epistatic Perturbation Prediction — `#1` on All Real `Norman` Shifts & Synthetic Epistasis:**
  - Real `Norman 2019` observational-only (controls $\to$ 62 single + 74 double CRISPRa perturbations in the evaluation split; same split previously described as 31/123): `nomos` leads all 3 real shift correlations (**`single_r = +0.139`**, **`double_r = +0.218`**, **`non-additive epistasis_r = +0.104`**; up from `+0.116 / +0.190 / +0.099` in `v2.0.0`) vs `CellOracleRidge` (`+0.087 / +0.155 / +0.090`), `Lasso` (`+0.077 / +0.151 / +0.094`), and `PartialCorr` (`+0.060 / +0.119 / +0.067`).
  - Real `Norman 2019` with `perturbation_key` + `batch_key="gemgroup"` (11,835 controls + 34,369 single-TF cells across 62 singles $\to$ held-out 74 doubles): **`single_r = +0.796`**, **`double_r = +0.802`**, **`epistasis_r = +0.239`** (vs `+0.752 / +0.772 / +0.240` in `v2.0.0`).
  - Analytical `stress_epistasis_and_or`: `nomos` leads non-additive epistasis (**`epistasis_r = +0.267`**, up `+41%` from `+0.189` in `v2.0.0`, vs `CellOracleRidge +0.114` and `Lasso +0.109`), with rollouts `single_r = +0.582`, `double_r = +0.678` (`PartialCorr` leads linear single/double on this synthetic system at `+0.811 / +0.826`).

### 2. Full 21-Dataset Development & 9-Dataset Held-Out Benchmark Summary

| Method | Stress (4) EPR / AUPRCr | BEELINE Syn (5) EPR / AUPRCr | BEELINE Cur (6) EPR / AUPRCr | BEELINE Real (4) EPR / AUPRCr | Perturb-seq DEV (2) EPR / AUPRCr | DEV 15-Traj DirAcc | Held-Out `dyn-BFC` EPR / AUPRCr | Held-Out `Replogle` EPR / AUPRCr |
|---|---|---|---|---|---|---|---|---|
| **`nomos (obs-only)`** | **4.55** / **4.83** | 3.16 / 3.18 | 1.52 / 1.70 | 1.14 / 1.04 | **9.51** / **6.33** | 0.430 | 2.40 / 2.52 | **3.52** / **2.60** |
| **`nomos (+pt)`** | — | **3.59** / **3.92** | 1.54 / 1.59 | 1.02 / 1.00 | — | **0.601** | **3.60** / **3.07** | — |
| `CellOracleRidge` | 3.81 / 4.31 | 3.45 / 3.40 | 1.48 / 1.69 | 1.05 / 1.02 | 7.72 / 4.94 | 0.508 | 2.40 / 2.26 | 3.25 / 2.32 |
| `Lasso` | 3.80 / 4.33 | 3.33 / 3.50 | 1.56 / 1.76 | 1.05 / 1.01 | 6.02 / 2.89 | 0.524 | 2.40 / 2.14 | 2.62 / 1.76 |
| `PartialCorr` | 4.19 / 4.37 | 3.15 / 3.31 | 1.42 / 1.80 | 1.04 / 1.02 | 5.27 / 2.75 | 0.515 | 2.40 / 2.27 | 1.34 / 1.16 |
| `PIDC` | 3.46 / 3.45 | 3.18 / 2.62 | **1.83** / **1.96** | 1.08 / 1.02 | 2.92 / 1.87 | 0.486 | 2.40 / 1.97 | 1.83 / 1.54 |
| `GRNBoost2` | 2.98 / 3.09 | 2.84 / 2.75 | 1.61 / 1.77 | 0.96 / 0.98 | 2.10 / 1.23 | 0.499 | 2.00 / 1.84 | 1.29 / 0.97 |
| `SINCERITIES` | — | 1.65 / 2.34 | 1.04 / 1.13 | **1.27** / **1.13** | — | 0.583 | 0.40 / 0.90 | — |
| `SCODE` | — | 1.35 / 1.64 | 1.14 / 1.19 | 0.91 / 0.99 | — | 0.494 | 1.20 / 1.67 | — |

- On `stress_neg_feedback`, `nomos` achieves **`Dir = 1.000`** (`Sign = 0.914`, `EPR = 1.68 / AUPRCr = 1.77`).
- On `BEELINE` real held-out `mESC_LOFGOF`, `nomos` reaches `1.35 / 1.24`.

---

## Atlas-Scale Performance, Flagship Transcriptome Proofs & Null Calibration

![nomos scaling and calibration plate](figures/fig2_nomos_scaling_calibration.png)

### 1. Flagship Human-Atlas Scale Proofs (Live Measured on 1× H100 GPU, `OMP_NUM_THREADS=4`)

`v2.0.0` eliminates the $O(G^2)$ VRAM wall, the LAPACK `syevd` `n >= 32,766` `int32` wall, the $O(T^4)$ leave-self-out ridge bottleneck, the Python copula loop, and the `pseudotime` $O(N^2)$ / dense $(N \times G)$ OOM wall:

| Production Regime | Baseline | Measured Wall Time | Peak GPU VRAM | Peak Host RSS |
|---|---|---|---|---|
| **500k cells × 20,000 genes × 1,600 TFs** (CSR counts, `488M` nnz, `compute_fdr=True`, `v2.0.0`) | `~47 GB` VRAM (OOM on 16–40 GB GPUs) | **399.4 s (6.7 min)** | **4.92 GB** (`9.5×` lower) | **11.77 GB** |
| **500k cells × 35,000 genes × 1,600 TFs** (full transcriptome, `686M` nnz, `compute_fdr=True`, `v2.1.0`) | `439.7 s` / `8.46 GB` (`v2.0.0`) | **391.0 s (6.5 min)** | **12.35 GB** (fits 16 GB GPU) | **17.58 GB** |
| **500k cells × 20,000 genes × 1,600 TFs** (`log1p` continuous, `488M` nnz, `v2.0.0`) | `~5–11 h` (Python per-gene copula loop) | **663.0 s (11.1 min)** (`> 30×` faster) | **2.65 GB** | **11.44 GB** |
| **200k cells × 20,000 genes × 500 TFs** (`pseudotime` enabled, `195M` nnz, `v2.0.0`) | `> 116 GB` OOM above `~100k` cells | **495.6 s (8.3 min)** | **2.00 GB** | **21.99 GB** |

### 2. Matched `G = 2,000 × T = 150` Scaling (`10k` to `1,000,000` Cells, `v2.0.0` Carry-Over)

| Cells ($N$) | `nomos` GPU Wall Time | `nomos` GPU Peak VRAM | `nomos` CPU (`OMP_NUM_THREADS=4`) | `GRNBoost2` (16-core CPU) | `PIDC` (GPU) |
|---|---|---|---|---|---|
| 10,000 | **8.6 s** | **0.98 GB** | 34.4 s | 33.4 s | 0.99 s |
| 50,000 | **24.1 s** (`6.3×` faster than `GRNBoost2`) | **0.98 GB** | 170.3 s | 152.2 s | 3.03 s |
| 250,000 | **68.9 s** | **0.98 GB** | — | — | — |
| **1,000,000** | **145.6 s (2.4 min)** | **0.98 GB** | — | — | — |

### 3. Null & Multi-Seed Non-Null CATE-RR Calibration (45 Multi-Seed Runs at $\alpha = 0.05$)

- **Exact `0` false calls on all 5 pure & real-count null suites:** `pure_gaussian_null` (`0 / 1,485`), `poisson_nb_lib_null` (`0 / 1,485`), `dominant_gene_nb_null` (`0 / 490`), `Norman 2019` all-gene shuffle (`0 / 68,758` and `R_epi = 0` on 5/5 seeds), and `Norman 2019` TF-only shuffle (`0 / 68,758` and `R_epi = 0` on 5/5 seeds; vs `462` real calls on unshuffled `Norman` with `PPV = 0.297`, up from `0.212` on `951` calls in `v2.0.0`).
- **Multi-seed non-null CATE-RR FDP (`alpha = 0.05`, 100% recall across all 45 runs, `v2.0.0` carry-over):**
  - `skewed_gamma_unconf` (`32k / 40k`, 6 seeds each): mean FDP **`0.042 / 0.043`** (range `0.026–0.060`, **`0` TF–TF FPs**).
  - `cont_hidden_30k` (weak / strong hidden factors, 6 seeds each): mean FDP **`0.077 / 0.073`** (strong range `0.038–0.116`).
  - `shallow_counts_30k` (unconfounded / weak / strong hidden, 6 seeds each): mean FDP **`0.059 / 0.120 / 0.166`**.
  - `deep_counts_unconf_30k` (3 seeds): mean FDP **`0.232`** (range `0.185–0.264`).
  - Single-seed `v2.1.0` spot-check (`seed=100`, 100% recall on all 3): `skewed_gamma_unconf_32k` FDP **`0.0506`** (`0` TF–TF FPs), `cont_strong_hidden_30k` FDP **`0.0506`** (down from `0.0625`), `shallow_strong_hidden_30k` FDP **`0.1211`** (down from `0.1412`, `0` TF–TF FPs).
  - `stress_confounded_master` (dense 80% hidden confounding, 4k cells): FDP **`0.472`** (`v2.1.0`, recall `0.422`; `v2.0.0` `0.432`).

---

## Installation & Quickstart

```bash
pip install nomos-grn
```

```python
import anndata as ad
import nomos

adata = ad.read_h5ad("my_atlas.h5ad")  # raw counts, log1p, fractional counts, or backed='r'
model = nomos.Nomos(device="auto")      # auto-selects CUDA GPU or CPU

# Fit global GRN + donor/batch adjustment + cell-type regulons + chromatin prior mask + Mirror e-BH
res = model.fit(
    adata,
    tf_names=my_tf_list,                # list of TF gene names (or integer indices)
    batch_key="donor_id",               # exact within-donor rank-D Gram downdate + donor-grouped CV splits
    groupby="cell_type",                # cell-type-specific regulons (TF->TF edges preserved)
    prior=chromatin_scores_df,          # optional DataFrame/ndarray soft prior (scale-invariant)
    prior_mask=chromatin_mask_df,       # optional DataFrame/ndarray hard candidate edge mask
    pseudotime="dpt_pseudotime",        # optional streaming sparse-operator trajectory velocity
    perturbation_key="guide_target",    # optional CRISPRi/CRISPRa interventional contrast fusion
    control_label="non-targeting",
    compute_fdr=True,
    fdr_alpha=0.05,
)

# Vectorized FDR-controlled regulon table
edges = res.regulons(fdr=0.05, top_k=2000)

# Cell-type-specific Jacobian and GPU-accelerated per-cell TF activity scores
tcell_grn = res.cell_state_regulons("T_cell")
activities = model.cell_activity(adata)

# Exact clamped steady-state single or combinatorial in-silico perturbation (with Sym^2 epistasis)
shift = model.simulate_perturbation({"CEBPE": 2.0, "KLF1": 2.0})
tcell_ko = model.simulate_perturbation({"GATA3": -2.0}, state="T_cell")
```

---

## Honest Limitations & Scope

1. **Dense nonlinear confounding & high-depth nonlinear count FDP:** In `v2.0.0` multi-seed runs, CATE-RR controls empirical FDP near `0.05` on unconfounded skewed continuous data (`0.042`) and continuous hidden-factor networks (`0.073–0.077`), and `v2.1.0` returns `0` false calls on all pure/shuffled nulls (with single-seed `v2.1.0` FDP `0.0506` on `cont_strong_hidden_30k` and `0.1211` on `shallow_strong_hidden_30k`). Under dense 80% nonlinear confounding (`stress_confounded_master`: FDP `0.472`) or deep nonlinear Poisson counts (`deep_counts_30k`: `v2.0.0` FDP `0.232`, where nonlinear `log1p` shot-noise attenuation introduces residual factor leakage), empirical FDP exceeds `0.05`. In `v2.0.0`, the synthetic `10k–1M` scaling matrix (a pure 6-factor matrix with no planted TF $\to$ gene edges) still yielded `434–4,871` residual selections without `batch_key` as $N$ grew. Passing `batch_key` / `donor_key` eliminates measured donor/batch confounding exactly.
2. **Curated Boolean networks & real-tissue observational benchmarks:** On strongly nonlinear low-dimensional Boolean ODEs (`BEELINE Cur`: `1.52` vs `PIDC 1.83`) and observational real tissue (`BEELINE Real`: `1.14` vs `SINCERITIES 1.27`), linear/weak-form estimators trail mutual-information or temporal-rank incumbents.
3. **Optional `pseudotime` assumptions:** Trajectory velocity assumes supplied `pseudotime` aligns with developmental progression; misordered pseudotime degrades accuracy. At `N × G > 64M` floats, `Pass 4b` spills one temporary `float32` `memmap` (`4·N·G` bytes) under `$TMPDIR` and removes it immediately on exit.
4. **Input conventions & CPU threads:** `nomos` uses the smooth lattice detector $\kappa$ (any negative entry yields $\kappa = 0.0$). On multi-core CPU-only servers, set `OMP_NUM_THREADS` explicitly (e.g., `OMP_NUM_THREADS=4` to `16`) to avoid OpenMP/MKL oversubscription.
5. **No default `tf_names=None` above $G = 4{,}096$:** All-vs-all regression with $T = G > 4{,}096$ is $O(G^3)$ per TF solve; pass an explicit `tf_names` list on transcriptome-wide panels.
6. **Uninformative `prior` weights in Mirror e-BH:** Because `prior` multiplies mirror statistics prior to thresholding ($\tilde{M} = w \cdot M$), FDR control is preserved under symmetric independent null signs, but uninformative or heavy-tailed prior weights can inflate the negative null tail and substantially reduce discovery power. Use `prior` only when the prior carries genuine biological signal.

## Citation & License

Licensed under the MIT License (`Copyright (c) 2026 Alexander Tarashansky, OpenEvidence`). See `CITATION.cff` for citation metadata.
