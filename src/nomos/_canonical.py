"""
Canonicalization primitives for nomos v1.1.0.

Principled, collider-free data-driven transformations:
- Continuous count-vs-continuous shot-noise indicator kappa_shot in [0, 1]
- Collider-free Empirical-Bayes exposure normalization for count data:
  1. Disjoint non-TF exposure pool (eliminates TF -> library-size Berkson collider!)
  2. Random half-gene-split exposure reliability rho_lib in [0, 1] (0 on independent/shuffled genes!)
  3. Per-gene James-Stein positive-part exposure elasticity js_b (0 for depth-independent/shuffled TFs!)
  4. Variance-stabilized log-rate log1p(X * scale / (1 + js_b * (ell_g - 1))) with silent-gene masking
- Exact Blom / van der Waerden normal-score Gaussian copula (with mid-rank streaming mapper)
- Gavish-Donoho (2014) Marchenko-Pastur spectral whitening (Lava GLS)
- Dai et al. (2023) / Ren & Barber (2024) valid Mirror e-values + Wang & Ramdas (2022) Weighted e-BH
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import scipy.sparse as sp
import torch
from scipy import stats


def ensure_sliceable(X):
    """Convert COO or unsupported sparse formats to CSR for safe O(1) row slicing."""
    if sp.issparse(X) and not (sp.isspmatrix_csr(X) or sp.isspmatrix_csc(X)):
        return X.tocsr()
    return X


def _get_chunk_dense(X, start: int, end: int) -> np.ndarray:
    blk = X[start:end]
    if sp.issparse(blk):
        return blk.toarray().astype(np.float64, copy=False)
    return np.asarray(blk, dtype=np.float64)


def detect_shot_noise_kappa(X, sample_cells: int = 8192) -> float:
    """
    Dimensionless shot-noise indicator kappa_shot in [0, 1].
    Evaluates near 1.0 on integer UMI count matrices and 0.0 on continuous trajectories
    or log-transformed expression matrices.
    """
    X = ensure_sliceable(X)
    N, G = X.shape
    if N == 0 or G == 0:
        return 0.0
    if N > sample_cells:
        idx = np.linspace(0, N - 1, sample_cells, dtype=int)
        blk = X[idx]
        arr = blk.toarray().astype(np.float64) if sp.issparse(blk) else np.asarray(blk, dtype=np.float64)
    else:
        arr = X.toarray().astype(np.float64) if sp.issparse(X) else np.asarray(X, dtype=np.float64)

    if not np.all(np.isfinite(arr)):
        raise ValueError("Input expression matrix contains NaN or Inf values.")
    if np.min(arr) < -1e-6:
        return 0.0
    nz = arr[arr > 0]
    if nz.size == 0:
        return 0.0
    if nz.size > 200_000:
        stride = max(1, nz.size // 200_000)
        nz = nz[::stride]

    lat = float(np.mean(np.cos(2.0 * np.pi * nz)))
    lat_sq = max(0.0, lat) ** 2
    if lat_sq < 0.05:
        return 0.0

    means = arr.mean(axis=0)
    vars_ = arr.var(axis=0)
    low = (means > 1e-4) & (means < 2.0)
    if np.any(low):
        fano_med = float(np.median(vars_[low] / np.maximum(means[low], 1e-12)))
    else:
        pos = means > 1e-4
        fano_med = float(np.median(vars_[pos] / np.maximum(means[pos], 1e-12))) if np.any(pos) else 0.0
    return float(np.clip(lat_sq * min(1.0, max(0.0, fano_med)), 0.0, 1.0))


def gavish_donoho_omega(beta: float) -> float:
    """Gavish & Donoho (2014) cubic approximation omega(beta) for unknown-noise MP hard threshold."""
    b = float(np.clip(beta, 1e-6, 1.0))
    return 0.56 * (b ** 3) - 0.95 * (b ** 2) + 1.82 * b + 1.43


def gavish_donoho_rank(S: np.ndarray, m: int, n: int) -> tuple[int, float]:
    """Return (k_star, sigma_mp) from singular values S of an (m x n) matrix."""
    S = np.asarray(S, dtype=np.float64)
    if S.size == 0:
        return 0, 0.0
    beta = min(m, n) / max(m, n, 1)
    med_s = float(np.median(S))
    if med_s <= 1e-12:
        return 0, 0.0
    tau = gavish_donoho_omega(beta) * med_s
    k_star = int(np.sum(S > tau))
    return k_star, float(tau)


def copula_normal_score(X_np: np.ndarray, active_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Blom / van der Waerden normal-score Gaussian copula per gene; keeps inactive genes at 0.0."""
    N, G = X_np.shape
    out = np.zeros((N, G), dtype=np.float32)
    for g in range(G):
        if active_mask is not None and not active_mask[g]:
            continue
        col = X_np[:, g]
        if float(np.std(col)) <= 0.0:
            continue
        r = stats.rankdata(col, method="average")
        u = np.clip((r - 0.375) / (N + 0.25), 1e-6, 1.0 - 1e-6)
        out[:, g] = stats.norm.ppf(u)
    return out


class StreamingCopulaMapper:
    """Mid-rank empirical quantile normal-score mapper matching scipy.stats.rankdata(method='average')."""

    def __init__(self, max_knots: int = 4096):
        self.max_knots = max_knots
        self.q_x: Optional[np.ndarray] = None
        self.n_ref: int = 0
        self.active_mask: Optional[np.ndarray] = None

    def fit(self, X_ref: np.ndarray, active_mask: np.ndarray) -> "StreamingCopulaMapper":
        N, _ = X_ref.shape
        K = min(self.max_knots, N)
        idx = np.linspace(0, N - 1, K, dtype=int)
        self.q_x = np.sort(X_ref[idx].astype(np.float32), axis=0)
        self.n_ref = K
        self.active_mask = active_mask.copy()
        return self

    def transform(self, X_chunk: np.ndarray) -> np.ndarray:
        N, G = X_chunk.shape
        out = np.zeros((N, G), dtype=np.float32)
        K = float(self.n_ref)
        for g in range(G):
            if not self.active_mask[g]:
                continue
            qx = self.q_x[:, g]
            if qx[-1] <= qx[0]:
                continue
            col = X_chunk[:, g]
            lo = np.searchsorted(qx, col, side="left")
            hi = np.searchsorted(qx, col, side="right")
            mid_rank = 0.5 * (lo + hi) + 0.5
            u = np.clip((mid_rank - 0.375) / (K + 0.25), 1e-6, 1.0 - 1e-6)
            out[:, g] = stats.norm.ppf(u).astype(np.float32)
        return out


class StreamingCanonicalTransform:
    """
    Collider-free bounded-memory Empirical-Bayes count-to-continuous transformation.
    Eliminates both the hardcoded 2% bulk-gene cutoff and digamma/theta heuristics:
    - Computes exogenous cell exposure strictly from the disjoint non-TF gene pool (when >= 20
      non-TF genes exist) so regulator counts never induce a TF -> library-size Berkson collider.
    - Estimates shared sequencing-depth reliability rho_lib in [0, 1] via a 50/50 gene split
      (0.0 on independent/shuffled counts, ~0.75-0.95 on real scRNA-seq).
    - Estimates per-gene James-Stein positive-part exposure elasticity js_b in [0, 1]
      (0.0 for depth-independent/shuffled regulators -> zero spurious exposure injection!).
    - Produces ONE unified variance-stabilized log-rate representation for both GRN inference
      and perturbation elasticities, plus explicit silent/zero-variance gene masking.
    """

    def __init__(self, chunk_size: int = 16384, seed: int = 42):
        self.chunk_size = chunk_size
        self.seed = seed
        self.kappa_shot: float = 0.0
        self.rho_lib: float = 0.0
        self.scale_c: float = 1.0
        self.active_mask: Optional[np.ndarray] = None
        self.pool_mask: Optional[np.ndarray] = None
        self.med_log_lgo: Optional[np.ndarray] = None
        self.js_b: Optional[np.ndarray] = None
        self.mean_z: Optional[np.ndarray] = None
        self.std_z: Optional[np.ndarray] = None
        self.std_log: Optional[np.ndarray] = None
        self.copula_mapper: Optional[StreamingCopulaMapper] = None

    def fit(self, X, tf_indices: Optional[np.ndarray] = None) -> "StreamingCanonicalTransform":
        X = ensure_sliceable(X)
        N, G = X.shape
        self.kappa_shot = detect_shot_noise_kappa(X)

        # Pass 1: column sums, raw variances, and silent-gene detection
        col_sum = np.zeros(G, dtype=np.float64)
        col_sq = np.zeros(G, dtype=np.float64)
        for s in range(0, N, self.chunk_size):
            e = min(s + self.chunk_size, N)
            blk = _get_chunk_dense(X, s, e)
            if not np.all(np.isfinite(blk)):
                raise ValueError("Input expression matrix contains NaN or Inf values.")
            col_sum += blk.sum(axis=0)
            col_sq += (blk ** 2).sum(axis=0)

        raw_mean = col_sum / float(N)
        raw_var = np.maximum(col_sq / float(N) - raw_mean ** 2, 0.0)
        raw_std = np.sqrt(raw_var)
        global_scale = max(float(np.max(raw_std)), 1e-30)
        # Relative tolerance makes continuous inputs invariant down to 1e-12 scale!
        self.active_mask = raw_std > (1e-8 * global_scale)

        if self.kappa_shot > 0.5:
            self.active_mask &= col_sum > 0.0
            act_idx = np.where(self.active_mask)[0]
            non_tf_mask = np.ones(G, dtype=bool)
            if tf_indices is not None:
                non_tf_mask[np.asarray(tf_indices, dtype=int)] = False
            ntf_act = np.where(self.active_mask & non_tf_mask)[0]
            exp_pool = ntf_act if len(ntf_act) >= 20 else act_idx
            self.pool_mask = np.zeros(G, dtype=bool)
            self.pool_mask[exp_pool] = True

            # Gene-split shared depth reliability rho_lib strictly on exp_pool
            rng = np.random.default_rng(self.seed)
            self.rho_lib = 0.0
            libs_pool_all = np.empty(N, dtype=np.float64)
            if len(exp_pool) >= 4:
                pg = rng.permutation(exp_pool)
                half = len(pg) // 2
                gA, gB = pg[:half], pg[half : 2 * half]
                lA_all = np.empty(N, dtype=np.float64)
                lB_all = np.empty(N, dtype=np.float64)
                for s in range(0, N, self.chunk_size):
                    e = min(s + self.chunk_size, N)
                    blk = _get_chunk_dense(X, s, e)
                    libs_pool_all[s:e] = np.maximum(blk[:, exp_pool].sum(axis=1), 1.0)
                    lA_all[s:e] = np.log1p(blk[:, gA].sum(axis=1))
                    lB_all[s:e] = np.log1p(blk[:, gB].sum(axis=1))
                if float(np.std(lA_all)) > 1e-8 and float(np.std(lB_all)) > 1e-8:
                    self.rho_lib = float(np.clip(np.corrcoef(lA_all, lB_all)[0, 1], 0.0, 1.0))
            else:
                for s in range(0, N, self.chunk_size):
                    e = min(s + self.chunk_size, N)
                    blk = _get_chunk_dense(X, s, e)
                    libs_pool_all[s:e] = np.maximum(blk[:, exp_pool].sum(axis=1), 1.0) if len(exp_pool) > 0 else 1.0

            # Require 3-sigma evidence above 1/sqrt(N) null before enabling exposure scaling
            if self.rho_lib < 3.0 / math.sqrt(max(N, 1)):
                self.rho_lib = 0.0

            med_pool = max(float(np.median(libs_pool_all)), 1.0)
            self.scale_c = 1e4 / med_pool

            if self.rho_lib > 0.0:
                # Reference sample (up to 16,384 cells) for exact leave-gene-out median log-exposure
                n_ref = min(N, 16384)
                ref_idx = np.linspace(0, N - 1, n_ref, dtype=int)
                blk_ref = X[ref_idx]
                blk_ref = blk_ref.toarray().astype(np.float64) if sp.issparse(blk_ref) else np.asarray(blk_ref, dtype=np.float64)
                lp_ref = np.maximum(blk_ref[:, exp_pool].sum(axis=1, keepdims=True), 1.0)
                lgo_ref = np.maximum(lp_ref - blk_ref * self.pool_mask[None, :], 1.0)
                self.med_log_lgo = np.median(np.log(lgo_ref), axis=0)

                # Pass 2: streaming per-gene James-Stein positive-part exposure elasticity js_b
                sum_e = np.zeros(G, dtype=np.float64)
                sum_e2 = np.zeros(G, dtype=np.float64)
                sum_ye = np.zeros(G, dtype=np.float64)
                for s in range(0, N, self.chunk_size):
                    e = min(s + self.chunk_size, N)
                    blk = _get_chunk_dense(X, s, e)
                    lp = libs_pool_all[s:e, None]
                    lgo = np.maximum(lp - blk * self.pool_mask[None, :], 1.0)
                    ell_g = np.exp(self.rho_lib * (np.log(lgo) - self.med_log_lgo[None, :]))
                    sum_e += ell_g.sum(axis=0)
                    sum_e2 += (ell_g ** 2).sum(axis=0)
                    sum_ye += (blk * ell_g).sum(axis=0)
                ell_mu = sum_e / float(N)
                y_mu = raw_mean
                ell_var = np.maximum(sum_e2 - float(N) * (ell_mu ** 2), 0.0)
                cov_ye = sum_ye - float(N) * y_mu * ell_mu
                b_raw = np.where(ell_var > 1e-8, np.maximum(cov_ye / np.maximum(ell_var, 1e-8), 0.0), 0.0)
                # Exact OLS residual sum of squares: RSS = sum(y_c^2) - 2*b*cov + b^2*ell_var
                y_var_tot = np.maximum(col_sq - float(N) * (y_mu ** 2), 0.0)
                rss_e = np.maximum(y_var_tot - 2.0 * b_raw * cov_ye + (b_raw ** 2) * ell_var, 1e-12)
                se_b = np.sqrt((rss_e / max(N - 2, 1)) / np.maximum(ell_var, 1e-8))
                t_b = np.where((ell_var > 1e-8) & (se_b > 1e-12), b_raw / np.maximum(se_b, 1e-12), 0.0)
                # 3-sigma James-Stein positive-part shrinkage (0 for depth-independent/shuffled genes!)
                self.js_b = np.where(t_b > 3.0, np.clip(1.0 - 9.0 / np.maximum(t_b ** 2, 1e-12), 0.0, 1.0), 0.0)
            else:
                self.med_log_lgo = np.zeros(G, dtype=np.float64)
                self.js_b = np.zeros(G, dtype=np.float64)

            # Pass 3: exact mean & std of collider-free variance-stabilized log-rate
            sum_z = np.zeros(G, dtype=np.float64)
            sum_z2 = np.zeros(G, dtype=np.float64)
            for s in range(0, N, self.chunk_size):
                e = min(s + self.chunk_size, N)
                blk = _get_chunk_dense(X, s, e)
                if self.rho_lib > 0.0:
                    lp = libs_pool_all[s:e, None]
                    lgo = np.maximum(lp - blk * self.pool_mask[None, :], 1.0)
                    ell_g = np.exp(self.rho_lib * (np.log(lgo) - self.med_log_lgo[None, :]))
                    ell_eff = 1.0 + self.js_b[None, :] * (ell_g - 1.0)
                    x_log = np.log1p(blk * (self.scale_c / np.maximum(ell_eff, 1e-4)))
                else:
                    x_log = np.log1p(blk * self.scale_c)
                sum_z += x_log.sum(axis=0)
                sum_z2 += (x_log ** 2).sum(axis=0)

            self.mean_z = np.where(self.active_mask, sum_z / float(N), 0.0)
            std_raw = np.sqrt(np.maximum(sum_z2 / float(N) - self.mean_z ** 2, 0.0))
            self.active_mask &= std_raw > 1e-8
            self.std_z = np.where(self.active_mask, std_raw, 1.0)
            self.std_log = np.where(self.active_mask, std_raw, 0.0)
        else:
            self.mean_z = np.where(self.active_mask, raw_mean, 0.0)
            std_raw = np.sqrt(raw_var)
            self.active_mask &= std_raw > (1e-8 * global_scale)
            self.std_z = np.where(self.active_mask, std_raw, 1.0)
            self.std_log = np.where(self.active_mask, std_raw, 0.0)
        return self

    def transform_chunk(self, X, start: int, end: int, apply_copula: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Return (Z_canon [B, G], Z_log_std [B, G]) as float32; inactive columns are exact 0.0."""
        X = ensure_sliceable(X)
        blk = _get_chunk_dense(X, start, end)
        act = self.active_mask[None, :]
        if self.kappa_shot > 0.5:
            if self.rho_lib > 0.0:
                lp = np.maximum(blk[:, self.pool_mask].sum(axis=1, keepdims=True), 1.0)
                lgo = np.maximum(lp - blk * self.pool_mask[None, :], 1.0)
                ell_g = np.exp(self.rho_lib * (np.log(lgo) - self.med_log_lgo[None, :]))
                ell_eff = 1.0 + self.js_b[None, :] * (ell_g - 1.0)
                x_log = np.log1p(blk * (self.scale_c / np.maximum(ell_eff, 1e-4)))
            else:
                x_log = np.log1p(blk * self.scale_c)
            z_std = np.where(act, (x_log - self.mean_z[None, :]) / self.std_z[None, :], 0.0)
            z_log = z_std
        else:
            z_std = np.where(act, (blk - self.mean_z[None, :]) / self.std_z[None, :], 0.0)
            z_log = z_std

        z_std = z_std.astype(np.float32)
        if apply_copula and self.kappa_shot < 0.999 and self.copula_mapper is not None:
            z_cop = self.copula_mapper.transform(z_std)
            z_std = (self.kappa_shot * z_std + (1.0 - self.kappa_shot) * z_cop).astype(np.float32)
        return z_std, z_log.astype(np.float32)


def cate_lava_operator(
    Z_ntf: torch.Tensor,
    Z_tf: Optional[torch.Tensor] = None,
    fdr_mode: bool = False,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], float, int]:
    """
    Isotropic-Residual Orthogonal-Subspace CATE-Lava spectral whitening operator
    (Wang-Zhao-Hastie-Owen 2017 + Gavish-Donoho 2014):
    1. Projects Z_ntf orthogonal to Z_tf: R_perp = (I - Q_tf Q_tf^T) Z_ntf.
    2. Standardizes each column of R_perp to unit variance so MP bulk noise is isotropic
       even when TF targets have lower residual variance than untargeted genes.
    3. Estimates confounder rank K*, loadings V_k, and orthogonal excess SNR gate:
         orth_gate_j = clamp((S_r[j] / tau_r)^2 - 1, 0, 1)
       - Marginal MP-edge noise (S_r ~ 1.01*tau_r) gets orth_gate ~ 0.02 -> zero TF-TF colliders!
       - Genuine hidden confounders (S_r >= sqrt(2)*tau_r) get orth_gate = 1.0 -> full removal!
    Returns (U_conf, shrink, V_k_iso, tau_full, k_star) where V_k_iso maps Zntf_c -> H_full.
    """
    N, Gn = Z_ntf.shape
    Zntf_c = Z_ntf - Z_ntf.mean(0, keepdim=True)
    if Z_tf is not None and Z_tf.shape[1] > 0 and N > Z_tf.shape[1] + 10:
        Ztf_c = Z_tf - Z_tf.mean(0, keepdim=True)
        U_t, S_t, _ = torch.linalg.svd(Ztf_c, full_matrices=False)
        pos_t = S_t > (1e-6 * S_t[0].clamp(min=1e-8))
        Q_tf = U_t[:, pos_t]
        R_perp = Zntf_c - Q_tf @ (Q_tf.T @ Zntf_c)
        n_eff = max(N - Q_tf.shape[1], 1)
    else:
        R_perp = Zntf_c
        n_eff = N

    r_sd = R_perp.std(0, keepdim=True)
    inv_r_sd = torch.where(r_sd > 1e-6, 1.0 / torch.clamp(r_sd, min=1e-6), torch.zeros_like(r_sd))
    R_iso = R_perp * inv_r_sd

    _, S_r, Vh_r = torch.linalg.svd(R_iso, full_matrices=False)
    S_valid = S_r[: min(n_eff, Gn)]
    k_star, tau_r = gavish_donoho_rank(S_valid.detach().cpu().numpy(), n_eff, Gn)
    if k_star <= 0 or k_star >= min(n_eff, Gn) - 1:
        return None, None, None, 0.0, 0

    V_k = Vh_r[:k_star].T  # (Gn, k_star)
    V_k_iso = V_k * inv_r_sd.T  # maps raw Zntf_c directly into isotropic confounder space!
    H_full = Zntf_c @ V_k_iso
    U_conf, S_conf, _ = torch.linalg.svd(H_full, full_matrices=False)
    tau_full = float(tau_r) * math.sqrt(float(N) / float(n_eff))

    sr_ratios = S_r[:k_star] / max(float(tau_r), 1e-8)
    orth_gate = torch.clamp(sr_ratios ** 2 - 1.0, min=0.0, max=1.0)
    if fdr_mode:
        # Smooth orthogonal-evidence-weighted projection: ~0 on MP edge noise, 0.999 on genuine confounders!
        shrink = torch.clamp(orth_gate, min=0.0, max=0.999)
    else:
        ratio_c = torch.clamp(tau_full / torch.clamp(S_conf, min=1e-8), min=1e-3, max=1.0)
        shrink = torch.clamp(orth_gate * (1.0 - ratio_c), min=0.0, max=0.999)
    return U_conf, shrink, V_k_iso, tau_full, k_star


def lava_spectral_trim_operator(Z_ntf: torch.Tensor) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], int]:
    """Backward-compatible wrapper returning (U_conf, shrink, k_star) without TF orthogonalization."""
    U_k, shrink, _, _, k_star = cate_lava_operator(Z_ntf, Z_tf=None)
    return U_k, shrink, k_star


def apply_spectral_trim(M: torch.Tensor, U_k: Optional[torch.Tensor], shrink: Optional[torch.Tensor]) -> torch.Tensor:
    if U_k is None or shrink is None:
        return M
    return M - U_k @ (shrink[:, None] * (U_k.T @ M))


def mirror_fdr_ebh(
    W1: np.ndarray,
    W2: np.ndarray,
    tf_indices: np.ndarray,
    prior_weights: Optional[np.ndarray] = None,
    alpha: float = 0.05,
) -> dict:
    """
    Exact Dai et al. (2023) / Ren & Barber (2024) Mirror Statistics + valid Mirror e-values
    and exact Wang & Ramdas (2022) Weighted e-BH selection.
    """
    T, G = W1.shape
    M = np.sign(W1 * W2) * np.sqrt(np.abs(W1 * W2))
    self_mask = np.zeros((T, G), dtype=bool)
    for pos, g in enumerate(tf_indices):
        if 0 <= g < G:
            M[pos, g] = 0.0
            self_mask[pos, g] = True

    valid_mask = ~self_mask
    m_tot = int(valid_mask.sum())
    flat_M = M[valid_mask]

    pos_vals = np.sort(flat_M[flat_M > 0])
    neg_abs = np.sort(-flat_M[flat_M < 0])
    q_valid = np.ones_like(flat_M, dtype=np.float64)
    tau_alpha = float("inf")
    n_neg_at_tau = 0.0

    if pos_vals.size > 0:
        n_pos_ge = np.arange(pos_vals.size, 0, -1, dtype=np.float64)
        idx_neg = np.searchsorted(neg_abs, pos_vals, side="left")
        n_neg_ge = (neg_abs.size - idx_neg).astype(np.float64)
        fdp_at_pos = (1.0 + n_neg_ge) / np.maximum(n_pos_ge, 1.0)
        q_at_pos = np.clip(np.minimum.accumulate(fdp_at_pos), 0.0, 1.0)
        pos_mask = flat_M > 0
        pos_idx = np.clip(np.searchsorted(pos_vals, flat_M[pos_mask], side="left"), 0, pos_vals.size - 1)
        q_valid[pos_mask] = q_at_pos[pos_idx]

        ok = np.where(fdp_at_pos <= alpha)[0]
        if ok.size > 0:
            i_star = int(ok[0])
            tau_alpha = float(pos_vals[i_star])
            n_neg_at_tau = float(n_neg_ge[i_star])

    q_mat = np.ones((T, G), dtype=np.float64)
    q_mat[valid_mask] = q_valid

    e_valid = np.zeros_like(flat_M, dtype=np.float64)
    if np.isfinite(tau_alpha) and m_tot > 0:
        e_val_const = float(m_tot) / (1.0 + n_neg_at_tau)
        e_valid[flat_M >= tau_alpha] = e_val_const

    if prior_weights is not None:
        pw = np.maximum(np.asarray(prior_weights, dtype=np.float64), 0.0)
        pw_w = 1.0 + pw
        pw_valid = pw_w[valid_mask]
        pw_valid = pw_valid / max(float(np.mean(pw_valid)), 1e-12)
        e_weighted = e_valid * pw_valid
    else:
        e_weighted = e_valid

    sel_valid = np.zeros(m_tot, dtype=bool)
    if m_tot > 0 and np.any(e_weighted > 0):
        order = np.argsort(-e_weighted, kind="mergesort")
        e_sorted = e_weighted[order]
        ranks = np.arange(1, m_tot + 1, dtype=np.float64)
        thresh = float(m_tot) / (alpha * ranks)
        passing = np.where(e_sorted >= thresh)[0]
        if passing.size > 0:
            k_star = int(passing[-1]) + 1
            sel_valid[order[:k_star]] = True

    e_mat = np.zeros((T, G), dtype=np.float64)
    e_mat[valid_mask] = e_weighted
    sel_mat = np.zeros((T, G), dtype=bool)
    sel_mat[valid_mask] = sel_valid

    return {
        "mirror": M.astype(np.float32),
        "qvalues": q_mat.astype(np.float32),
        "evalues": e_mat.astype(np.float32),
        "selected": sel_mat,
    }
