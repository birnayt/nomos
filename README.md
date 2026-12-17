# nomos

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/nomos/blob/main/paper/NOMOS.pdf)

**Zero-tuning causal gene regulatory network (GRN) inference, context-aware regulons, and nonlinear in-silico perturbation at human-atlas scale.**

https://github.com/user-attachments/assets/660e1f7b-fced-461d-8e43-ec10849a3294

*nomos — Which gene would you follow? (4:50 explainer; [full 1080p60 master MP4](https://github.com/openevidence/nomos/releases/download/v1.3.0/NOMOS_explainer_1080p60.mp4)).*

`nomos` is a GPU- and CPU-native Python library for reconstructing directed transcription factor (TF) $\to$ target regulatory networks from single-cell transcriptomics with **zero dataset-specific tuning knobs**. Rather than relying on correlational tree regressions (`GRNBoost2` / `GENIE3`) or un-deconfounded cluster-wise linear regressions (`CellOracle`), `nomos` runs **one unified streaming estimator at every sample size $N$ and transcriptome width $G$**—from small benchmarks through **500,000+ cells $\times$ 35,000 full-transcriptome genes $\times$ 1,600 human TFs in `8.46 GB` GPU VRAM**—combining smooth count-to-continuous exposure normalization with GPU-vectorized reference-moment Gaussian copulas, matrix-free adaptive randomized-subspace spectral whitening, exact closed-form Schur leave-self-out ridge, Cholesky SPD Empirical-Bayes iteratively reweighted ridge, exact within-group donor/batch Gram downdating, streaming sparse-operator trajectory velocity, $T$-invariant contractive cyclic directionality, tiled **CATE-RR** split-half Mirror e-BH statistics, and exact clamped steady-state combinatorial perturbation simulation.

---

## Key Capabilities & Mathematical Architecture

1. **Smooth Count-to-Continuous Canonical State (`src/nomos/_canonical.py`):**
   - Computes a $C^1$-smooth lattice count-ness weight $\kappa = \max\!\big(0, \mathbb{E}[\min(x, 1)^2 \cos(2\pi x)]\big)^2 \in [0, 1]$ over all $x > 0$ (chunked over sparse `X.data` in bounded RAM; `0.0` if any entry is negative), smoothly blending leave-gene-out Spearman–Brown exposure normalization with a GPU-vectorized, strictly row-independent Blom Gaussian copula fitted on up to 8,192 reference knots (with exact float64 standardization and rare-gene preservation).
   - Nonnegative fractional counts (e.g., EM-quantified or ambient-corrected matrices with $0 < \kappa < 1$) smoothly receive exposure normalization on both shares, and backed sparse `h5ad` and CSC sparse matrices are handled natively.
2. **Unified Exact-Trace Spectral Deconfounding & Exact Within-Group Donor/Batch Adjustment (`src/nomos/_solver.py`):**
   - Uses one universal Gavish–Donoho (2014) Theorem 1 exact-trace spectral threshold across every transcriptome width $G$: exact materialized correlation-Gram `eigh` for $G \le 2{,}048$, and **matrix-free 3-power-iteration randomized-subspace streaming** with automatic rank doubling (`128 -> 256 -> 512`, emitting a `UserWarning` if the 512 ceiling ever saturates) for $G > 2{,}048$ (zero $(G \times G)$ allocation, zero LAPACK `int32` `n >= 32,766` overflow, `corr = 0.99998` between unpadded and 2,049-gene padded `Norman`).
   - Modulates each non-TF spike's shrinkage by its $T$-independent confounder fraction $\psi_j = 1 - r^2_j / T_{\text{eff}}(j) \in [0, 1]$, protecting true single-TF master regulons ($r^2_j \to 1, T_{\text{eff}} \to 1 \implies \psi_j \to 0$) while deconfounding shared latent factors even when $T = 1$.
   - Optional **`batch_key` / `donor_key`** removes donor/batch fixed effects via an exact closed-form rank-$D$ downdate of both full and split-half streaming Grams and uses cell-count-balanced group partitioning across Mirror e-BH, epistasis CV, and cyclic CV splits.
3. **Closed-Form Schur Leave-Self-Out Ridge, Cholesky Reweighted Ridge & Cell-State Regulons (`src/nomos/_solver.py`):**
   - Solves leave-self-out TF $\to$ TF GCV Ridge in exact closed form from a single $(T \times T)$ eigendecomposition ($O(24 T^2)$ instead of $T$ separate $(T-1)\times(T-1)$ eigendecompositions; `0.10 s` at $T = 1{,}600, G = 20{,}000$) with smooth $C^1$ 3-point log-$\alpha$ parabolic refinement, followed by strictly SPD **Cholesky Empirical-Bayes iteratively reweighted ridge** (halving FLOPs vs LU and eliminating multi-thread CPU LU hangs).
   - Supports user-labeled cell-type regulons via **`groupby`** (`res.cell_state_regulons("T_cell")`) or converged Lloyd k-means landmarks (`model.assign_states(data)`), both using exact leave-self-out TF ridge so TF $\to$ TF edges are preserved inside every cell state.
4. **$T$-Invariant Contractive Cyclic Directionality & Streaming Sparse-Operator Trajectory Velocity (`src/nomos/_solver.py`):**
   - Smooth spectral contraction $W_{\text{eff}} = W_{\text{off}} \cdot \tanh(\sigma_{\max}) / \sigma_{\max}$ guarantees $\rho(W_{\text{eff}}) < 1$ and $\det(I - W_{\text{eff}}^\top) > 0$ everywhere with $T$-invariant step size $0.06 / \sqrt{\max(T_a / 4, 1)}$, intensive per-TF stability, and a 3-way out-of-sample Vuong test requiring $W_{\text{cyc}}$ to simultaneously beat its reversed graph $W_{\text{cyc}}^\top$, the zero-edge independent non-Gaussian null $W = 0$, and the exact Gaussian covariance.
   - Optional `pseudotime` builds a sparse $k$-NN manifold-local Fokker–Planck velocity operator $L$ (GPU `cdist` for $N \le 32{,}768$; parallel `cKDTree` above) and streams $X^\top (L Z) = (L^\top X)^\top Z$ with single-pass `memmap` variance accumulation, scaling to `200,000 × 20,000` trajectories in `2.00 GB` GPU VRAM.
5. **Exact Clamped Steady-State Perturbation, Functional-ANOVA $\operatorname{Sym}^2$ Epistasis & Optional Interventional Fusion (`src/nomos/api.py`, `_solver.py`):**
   - Uses a low-rank $(G \times T)$ propagator with monotone $C^\infty$ contraction $A_{\mathcal{T}\mathcal{T}} \leftarrow A_{\mathcal{T}\mathcal{T}} \cdot \tanh(\rho)/\rho$ and solves clamped steady-state knockdowns/activations exactly in one $(T \times T)$ linear solve (`n_steps=None`), optionally targeted to a specific cell state via `state=...`.
   - Adds a 2-fold CV 3-SE James–Stein **Functional-ANOVA $\operatorname{Sym}^2$ epistasis head** orthogonalized against $[Z_{\mathcal{T}}, \tanh(Z_{\mathcal{T}})]$ over active genes and TFs (note: symmetric even self-curvature $z_i^2$ can still project onto $\operatorname{Sym}^2$).
   - Optional **`perturbation_key` + `control_label`** fits the observational backbone cleanly on control cells and fuses continuous 3-SE empirical-Bayes shrunk interventional contrasts $\alpha_{\text{eff}} \cdot \frac{\Delta z_{\text{tf}}}{\Delta z_{\text{tf}}^2 + 9\operatorname{se}_{\text{tf}}^2} \Delta z \cdot \text{js}$ (strictly zero whenever on-target guide efficacy $|t_{\text{tf}}| \le 3$).
6. **Tiled CATE-RR Mirror e-BH & Unit-Invariant Prior / Hard Candidate Masking (`src/nomos/_canonical.py`, `api.py`):**
   - Memory-tiled Huber-warm-started Cauchy IRLS CATE-RR + Mirror e-BH (`0` false calls across all 5 synthetic and shuffled real-count null suites).
   - Supports scale-invariant soft **`prior`** weights (median-normalized over positive support so `prior * 100` gives identical weights) AND hard **`prior_mask`** boolean matrices/DataFrames (aligned by TF/gene name, e.g., from chromatin accessibility / motif scans).

### Transparent Disclosure of Fixed Dimensionless Constants
`nomos` exposes **zero dataset-specific tuning knobs**. Fixed dimensionless constants and hardware bounds remain in code and are documented openly here:

| Component | Fixed Constant / Bound | Role |
|---|---|---|
| Shot-noise detector | $\min(x, 1)^2 \cos(2\pi x)$ over $x > 0$ | $C^1$-smooth lattice count-ness weight $\kappa \in [0, 1]$ (`1.0` on integers, `0.0` on signed or tiny floats). |
| Exposure & shrinkage boundaries | $3\sigma$ ($9/N$, $9/t^2$, $3\,\mathrm{SE}$, $z^2 = 9$); $10^4 / \text{med\_pool}$; $\theta^{-1} \in [10^{-4}, 20]$ | Smooth 3-SE null shrinkage; CP10K log scaling; overdispersion guard. |
| Reference / tiling bounds | `chunk_size=8192` (auto-capped to `32M/G`); `max_knots=8192`; `16,384` median ref; `512` baseline cloud; `G > 2,048` matrix-free (`r=128->256->512`, 3 power iters); `64M` cyclic GPU cap | Bounded RAM & GPU VRAM (`8.46 GB` at `500k × 35k × 1,600`). |
| Ridge & Cholesky reweighted ridge | 24-pt log-grid $[10^{-2.5}, 10^3]\cdot\text{med}(s^2)$ + 3-pt parabolic refinement; gap $\ge 10^{-3}$; `max_iter=8`, `tol=1e-3`, `floor_var` $= \sigma^2 T_{\text{act}} / n$, $\pi^2$ blend, diag floor $10^{-4}$ | Scale-invariant GCV ridge and SPD Cholesky sparse reweighting. |
| CATE-RR IRLS | 5 Huber warm-start steps ($c=1.345$), up to 45 Cauchy steps ($c=2.385$), `tol=1e-4` | Strictly positive robust regression weights tiled to $\le 32\text{M}$ floats/block. |
| Cyclic flow & trajectory velocity | `lr = 0.06 / sqrt(max(T_a/4, 1))`, up to 100 steps (`tol=1e-4`), max blend $0.5$, Vuong floor $10^{-4}$, RMS scale match; $k_{\text{nn}} = \min(\max(15, \operatorname{round}(\sqrt{N_v})), 128)$, `dt_var` $\ge 10^{-4}$, RMS match | $T$-invariant contractive cyclic directionality and sparse-operator velocity fusion. |
| Cell-state & epistasis subspaces | $d_{\text{man}} \le 32$; $M_{\text{states}} \le \min(16, 64\text{M}/(TG))$, min ESS $\max(4T, 250)$, Lloyd `tol=1e-4` (up to 50 steps); $d_{\text{tf}} \le 32$, $R_{\text{epi}} \le 20$, additive ridge $10^{-4} N$ | Bounded-memory state landmarks and null-calibrated $\operatorname{Sym}^2$ epistasis. |
| Perturbation propagator | $A_{\mathcal{T}\mathcal{T}} \leftarrow A_{\mathcal{T}\mathcal{T}} \cdot \tanh(\rho)/\rho$ | Monotone $C^\infty$ spectral contraction; exact clamped $(T \times T)$ steady-state solve when `n_steps=None`. |

---

## Benchmarks & Verified Performance (`v2.0.0`, Frozen Source `fbb205721e4a3fa8`)

Every number in the tables and figures below is generated directly from a single frozen-code run of `nomos v2.0.0` (0 tuning changes across all 30 datasets; `code_sha256_16 = fbb205721e4a3fa8`).

![nomos benchmark comparison plate](figures/fig1_nomos_benchmark_plate.png)

### 1. Real CRISPR Perturb-seq Screens — `#1` Across All Three Screens & All Real Perturbation Shifts

Evaluated strictly on unperturbed control cells against experimentally measured Perturb-seq DE targets (`Norman 2019` K562 CRISPRa, `Adamson 2016` K562 UPR CRISPRi, and held-out `Replogle 2022` RPE1 essential-gene CRISPRi):

- **`nomos` ranks `#1` on BOTH EPR and AUPRC ratio across all 3 real CRISPR screens**, outperforming `GRNBoost2` by **2.8×–5.2×** and `PIDC` by **2.0×–3.3×** in EPR:
  - `Norman 2019` (11,835 controls, 1,110 genes, 62 regulators, 1,189 DE edges): `nomos` **`11.14 / 7.04`** (`Dir = 0.81`, `Sign = 0.632`) vs `CellOracleRidge` 9.39 / 5.87, `Pearson` 7.44 / 3.91, `PartialCorr` 5.88 / 2.90, `PIDC` 3.36 / 1.95, `GRNBoost2` 2.63 / 1.32.
  - `Adamson 2016` (7,293 controls, 1,105 genes, 58 regulators, 1,652 DE edges): `nomos` **`8.12 / 5.66`** (`Dir = 0.60`, `Sign = 0.550`) vs `Pearson` 7.48 / 4.45, `CellOracleRidge` 6.05 / 4.01, `PIDC` 2.49 / 1.78, `GRNBoost2` 1.57 / 1.13.
  - **Held-Out `Replogle 2022 RPE1`** (11,485 controls, 1,060 genes, 43 regulators, 3,002 DE edges): `nomos` **`3.61 / 2.66`** (`Dir = 0.66`) vs `CellOracleRidge` 3.25 / 2.32, `Lasso` 2.62 / 1.76, `PIDC` 1.83 / 1.54, `PartialCorr` 1.34 / 1.16, `GRNBoost2` 1.29 / 0.97.
- **`log1p(CP10K)` continuous input robustness:** On `log1p(CP10K)`-normalized `Norman` and `Adamson`, `nomos` beats plain Spearman by **`+17.8 pp`** (`0.8416` vs `0.6632`, `K_conf = 5`) and **`+15.0 pp`** (`0.8381` vs `0.6880`, `K_conf = 8`) pooled AUROC.
- **In-Silico Single, Double & Non-Additive Epistatic Perturbation Prediction — `#1` on All Real `Norman` Shifts & Synthetic Epistasis:**
  - Real `Norman 2019` (31 single + 123 double CRISPRa perturbations): `nomos` leads all 3 real shift correlations (`single_r = +0.116`, `double_r = +0.190`, `non-additive epistasis_r = +0.099`) vs `CellOracleRidge` (`+0.087 / +0.155 / +0.090`), `Lasso` (`+0.077 / +0.151 / +0.094`), and `PartialCorr` (`+0.060 / +0.119 / +0.067`).
  - Analytical `stress_epistasis_and_or`: `nomos` leads non-additive epistasis (`epistasis_r = +0.189` vs `CellOracleRidge +0.114` and `Lasso +0.109`), with linear rollouts `single_r = +0.603`, `double_r = +0.686` (`PartialCorr` leads linear single/double on this synthetic system at `+0.811 / +0.826`).

### 2. Full 21-Dataset Development & 9-Dataset Held-Out Benchmark Summary

| Method | Stress (4) EPR / AUPRCr | BEELINE Syn (5) EPR / AUPRCr | BEELINE Cur (6) EPR / AUPRCr | BEELINE Real (4) EPR / AUPRCr | Perturb-seq DEV (2) EPR / AUPRCr | DEV 15-Traj DirAcc | Held-Out `dyn-BFC` EPR / AUPRCr | Held-Out `Replogle` EPR / AUPRCr |
|---|---|---|---|---|---|---|---|---|
| **`nomos (obs-only)`** | **4.60** / **4.86** | 3.16 / 2.72 | 1.48 / 1.65 | 1.13 / 1.04 | **9.63** / **6.35** | 0.404 | 2.00 / 2.30 | **3.61** / **2.66** |
| **`nomos (+pt)`** | — | 3.05 / 3.01 | 1.50 / 1.55 | 1.05 / 1.02 | — | 0.526 | **2.40** / **2.35** | — |
| `CellOracleRidge` | 3.81 / 4.31 | **3.45** / 3.40 | 1.48 / 1.69 | 1.05 / 1.02 | 7.72 / 4.94 | 0.508 | **2.40** / 2.26 | 3.25 / 2.32 |
| `Lasso` | 3.80 / 4.33 | 3.33 / **3.50** | 1.56 / 1.76 | 1.05 / 1.01 | 6.02 / 2.89 | 0.524 | **2.40** / 2.14 | 2.62 / 1.76 |
| `PartialCorr` | 4.19 / 4.37 | 3.15 / 3.31 | 1.42 / 1.80 | 1.04 / 1.02 | 5.27 / 2.75 | 0.515 | **2.40** / 2.27 | 1.34 / 1.16 |
| `PIDC` | 3.46 / 3.45 | 3.18 / 2.62 | **1.83** / **1.96** | 1.08 / 1.02 | 2.92 / 1.87 | 0.486 | **2.40** / 1.97 | 1.83 / 1.54 |
| `GRNBoost2` | 2.98 / 3.09 | 2.84 / 2.75 | 1.61 / 1.77 | 0.96 / 0.98 | 2.10 / 1.23 | 0.499 | 2.00 / 1.84 | 1.29 / 0.97 |
| `SINCERITIES` | — | 1.65 / 2.34 | 1.04 / 1.13 | **1.27** / **1.13** | — | **0.583** | 0.40 / 0.90 | — |
| `SCODE` | — | 1.35 / 1.64 | 1.14 / 1.19 | 0.91 / 0.99 | — | 0.494 | 1.20 / 1.67 | — |

- On `stress_neg_feedback`, `nomos` achieves **`Dir = 1.000`** (`Sign = 0.914`, `EPR = 1.77 / AUPRCr = 1.79`).
- On `BEELINE` real held-out `mESC_LOFGOF`, `nomos` reaches `1.38 / 1.25`.

---

## Atlas-Scale Performance, Flagship Transcriptome Proofs & Null Calibration

![nomos scaling and calibration plate](figures/fig2_nomos_scaling_calibration.png)

### 1. Flagship Human-Atlas Scale Proofs (Live Measured on 1× H100 GPU, `OMP_NUM_THREADS=4`)

`v2.0.0` eliminates the $O(G^2)$ VRAM wall, the LAPACK `syevd` `n >= 32,766` `int32` wall, the $O(T^4)$ leave-self-out ridge bottleneck, the Python copula loop, and the `pseudotime` $O(N^2)$ / dense $(N \times G)$ OOM wall:

| Production Regime | `v1.4.1` (Before) | `v2.0.0` Measured Wall Time | `v2.0.0` Peak GPU VRAM | `v2.0.0` Peak Host RSS |
|---|---|---|---|---|
| **500k cells × 20,000 genes × 1,600 TFs** (CSR counts, `488M` nnz, `compute_fdr=True`) | `~47 GB` VRAM (OOM on 16–40 GB GPUs) | **399.4 s (6.7 min)** | **4.92 GB** (`9.5×` lower) | **11.77 GB** |
| **500k cells × 35,000 genes × 1,600 TFs** (full transcriptome, `686M` nnz, `compute_fdr=True`) | `~143 GB` VRAM OOM + `int32` `syevd` wall | **439.7 s (7.3 min)** | **8.46 GB** (`17×` lower; fits 12 GB GPU!) | **14.94 GB** |
| **500k cells × 20,000 genes × 1,600 TFs** (`log1p` continuous, `488M` nnz) | `~5–11 h` (Python per-gene copula loop) | **663.0 s (11.1 min)** (`> 30×` faster) | **2.65 GB** | **11.44 GB** |
| **200k cells × 20,000 genes × 500 TFs** (`pseudotime` enabled, `195M` nnz) | `> 116 GB` OOM above `~100k` cells | **495.6 s (8.3 min)** | **2.00 GB** | **21.99 GB** |

### 2. Matched `G = 2,000 × T = 150` Scaling (`10k` to `1,000,000` Cells)

| Cells ($N$) | `nomos` GPU Wall Time | `nomos` GPU Peak VRAM | `nomos` CPU (`OMP_NUM_THREADS=4`) | `GRNBoost2` (16-core CPU) | `PIDC` (GPU) |
|---|---|---|---|---|---|
| 10,000 | **8.6 s** | **0.98 GB** | 34.4 s | 33.4 s | 0.99 s |
| 50,000 | **24.1 s** (`6.3×` faster than `GRNBoost2`) | **0.98 GB** | 170.3 s | 152.2 s | 3.03 s |
| 250,000 | **68.9 s** | **0.98 GB** | — | — | — |
| **1,000,000** | **145.6 s (2.4 min)** | **0.98 GB** | — | — | — |

### 3. Null & Multi-Seed Non-Null CATE-RR Calibration (45 Multi-Seed Runs at $\alpha = 0.05$)

- **Exact `0` false calls on all 5 pure & real-count null suites:** `pure_gaussian_null` (`0 / 1,485`), `poisson_nb_lib_null` (`0 / 1,485`), `dominant_gene_nb_null` (`0 / 490`), `Norman 2019` all-gene shuffle (`0 / 68,758` and `R_epi = 0` on 5/5 seeds), and `Norman 2019` TF-only shuffle (`0 / 68,758` and `R_epi = 0` on 5/5 seeds; vs `951` real calls on unshuffled `Norman`).
- **Multi-seed non-null CATE-RR FDP (`alpha = 0.05`, 100% recall across all 45 runs):**
  - `skewed_gamma_unconf` (`32k / 40k`, 6 seeds each): mean FDP **`0.042 / 0.043`** (range `0.026–0.060`, **`0` TF–TF FPs**).
  - `cont_hidden_30k` (weak / strong hidden factors, 6 seeds each): mean FDP **`0.077 / 0.073`** (strong range `0.038–0.116`).
  - `shallow_counts_30k` (unconfounded / weak / strong hidden, 6 seeds each): mean FDP **`0.059 / 0.120 / 0.166`**.
  - `deep_counts_unconf_30k` (3 seeds): mean FDP **`0.232`** (range `0.185–0.264`).
  - `stress_confounded_master` (dense 80% hidden confounding, 4k cells): FDP **`0.432`** (down from `0.563` in v1.1), recall `0.487`.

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

1. **Dense nonlinear confounding & high-depth nonlinear count FDP:** CATE-RR controls empirical FDP near `0.05` on unconfounded skewed continuous data (`0.042`) and continuous hidden-factor networks (`0.073–0.077`), and returns `0` false calls on all pure/shuffled nulls. Under dense 80% nonlinear confounding (`stress_confounded_master`: FDP `0.432`) or deep nonlinear Poisson counts (`deep_counts_30k`: FDP `0.232`, where nonlinear `log1p` shot-noise attenuation introduces residual factor leakage), empirical FDP exceeds `0.05`. Likewise, the synthetic `10k–1M` scaling matrix is a pure 6-factor matrix with no planted TF $\to$ gene edges; without `batch_key`, dense latent factors still yield `434–4,871` residual selections as $N$ grows. Passing `batch_key` / `donor_key` eliminates measured donor/batch confounding exactly.
2. **Curated Boolean networks & real-tissue observational benchmarks:** On strongly nonlinear low-dimensional Boolean ODEs (`BEELINE Cur`: `1.48` vs `PIDC 1.83`) and observational real tissue (`BEELINE Real`: `1.13` vs `SINCERITIES 1.27`), linear/weak-form estimators trail mutual-information or temporal-rank incumbents.
3. **Optional `pseudotime` assumptions:** Trajectory velocity assumes supplied `pseudotime` aligns with developmental progression; misordered pseudotime degrades accuracy. At `N × G > 64M` floats, `Pass 4b` spills one temporary `float32` `memmap` (`4·N·G` bytes) under `$TMPDIR` and removes it immediately on exit.
4. **Input conventions & CPU threads:** `nomos` uses the smooth lattice detector $\kappa$ (any negative entry yields $\kappa = 0.0$). On multi-core CPU-only servers, set `OMP_NUM_THREADS` explicitly (e.g., `OMP_NUM_THREADS=4` to `16`) to avoid OpenMP/MKL oversubscription.
5. **No default `tf_names=None` above $G = 4{,}096$:** All-vs-all regression with $T = G > 4{,}096$ is $O(G^3)$ per TF solve; pass an explicit `tf_names` list on transcriptome-wide panels.

## Citation & License

Licensed under the MIT License (`Copyright (c) 2026 Alexander Tarashansky, OpenEvidence`). See `CITATION.cff` for citation metadata.
