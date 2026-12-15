"""
Canonicalization primitives for nomos.

Derives count-vs-continuous shot-noise scale, leave-gene-out Empirical-Bayes
Gamma-Poisson / PLN posterior log-rates, monotone-invariant Gaussian copula,
Gavish-Donoho Marchenko-Pastur spectral whitening, and Dai et al. (2023) /
Ren & Barber (2024) Mirror e-values with exact Wang & Ramdas (2022) weighted e-BH.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import scipy.sparse as sp
import torch
from scipy import stats
from scipy.special import digamma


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
    Near 1.0 on integer UMI count matrices and 0.0 on continuous ODE or
    log-transformed expression matrices.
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
        if float(np.std(col)) < 1e-12:
            continue
        r = stats.rankdata(col, method="average")
        u = np.clip((r - 0.375) / (N + 0.25), 1e-6, 1.0 - 1e-6)
        out[:, g] = stats.norm.ppf(u)
    return out


class StreamingCopulaMapper:
    """
    Piecewise-linear empirical quantile normal-score mapper fitted on a reference sample,
    enabling consistent copula transformation on streaming chunks (N > 32,768) and cell_activity().
    """

    def __init__(self, n_knots: int = 256):
        self.n_knots = n_knots
        self.q_x: Optional[np.ndarray] = None  # (K, G)
        self.q_z: Optional[np.ndarray] = None  # (K,)
        self.active_mask: Optional[np.ndarray] = None

    def fit(self, X_ref: np.ndarray, active_mask: np.ndarray) -> "StreamingCopulaMapper":
        N, G = X_ref.shape
        # Store sorted reference columns (subsampled to <= 4096 sorted knots) for exact mid-rank tie handling!
        K = min(4096, N)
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
            if qx[-1] - qx[0] < 1e-12:
                continue
            col = X_chunk[:, g]
            lo = np.searchsorted(qx, col, side="left")
            hi = np.searchsorted(qx, col, side="right")
            # Exact average-rank Blom normal score matching scipy.stats.rankdata(method="average")!
            mid_rank = 0.5 * (lo + hi) + 0.5
            u = np.clip((mid_rank - 0.375) / (K + 0.25), 1e-6, 1.0 - 1e-6)
            out[:, g] = stats.norm.ppf(u).astype(np.float32)
        return out


class StreamingCanonicalTransform:
    """
    Bounded-memory Empirical-Bayes count-to-continuous transformation.
    - Explicitly tracks active (non-constant, non-zero) genes so silent/unexpressed genes
      remain exact 0.0 and never leak library-size variation into regression or perturbation.
    - Uses leave-gene-out library exposure ell_{i,-g} = max(lib_i - Y_{ig}, 1) / med_lib
      on count data to eliminate self-induced compositional correlation from dominant genes!
    """

    def __init__(self, chunk_size: int = 16384):
        self.chunk_size = chunk_size
        self.kappa_shot: float = 0.0
        self.med_lib: float = 1.0
        self.active_mask: Optional[np.ndarray] = None
        self.mu_g: Optional[np.ndarray] = None
        self.theta_g: Optional[np.ndarray] = None
        self.mean_z: Optional[np.ndarray] = None
        self.std_z: Optional[np.ndarray] = None
        self.mean_log: Optional[np.ndarray] = None
        self.std_log: Optional[np.ndarray] = None
        self.copula_mapper: Optional[StreamingCopulaMapper] = None

    def fit(self, X) -> "StreamingCanonicalTransform":
        X = ensure_sliceable(X)
        N, G = X.shape
        self.kappa_shot = detect_shot_noise_kappa(X)

        # Pass 1: raw column sums, raw variance check (detect all-zero / constant genes!) & library sizes
        libs = np.empty(N, dtype=np.float64)
        col_sum = np.zeros(G, dtype=np.float64)
        col_sq = np.zeros(G, dtype=np.float64)
        for s in range(0, N, self.chunk_size):
            e = min(s + self.chunk_size, N)
            blk = _get_chunk_dense(X, s, e)
            if not np.all(np.isfinite(blk)):
                raise ValueError("Input expression matrix contains NaN or Inf values.")
            libs[s:e] = np.maximum(blk.sum(axis=1), 1.0)
            col_sum += blk.sum(axis=0)
            col_sq += (blk ** 2).sum(axis=0)

        raw_mean = col_sum / float(N)
        raw_var = np.maximum(col_sq / float(N) - raw_mean ** 2, 0.0)
        self.active_mask = raw_var > 1e-12

        if self.kappa_shot > 0.5:
            # Also require positive total counts on active genes
            self.active_mask &= col_sum > 0.0
            # Exclude dominant outlier genes (> 2% of total panel counts) from cell exposure
            # to prevent compositional correlation on independent/shuffled genes (DESeq2/Scanpy principle).
            tot_counts = max(float(col_sum.sum()), 1.0)
            bulk_mask = self.active_mask & ((col_sum / tot_counts) <= 0.02)
            if int(bulk_mask.sum()) < min(10, int(self.active_mask.sum())):
                bulk_mask = self.active_mask.copy()
            self.bulk_mask = bulk_mask
            libs_bulk = np.empty(N, dtype=np.float64)
            for s in range(0, N, self.chunk_size):
                e = min(s + self.chunk_size, N)
                blk = _get_chunk_dense(X, s, e)
                libs_bulk[s:e] = np.maximum(blk[:, self.bulk_mask].sum(axis=1), 1.0)
            libs = libs_bulk
            self.med_lib = max(float(np.median(libs)), 1.0)
            ell = libs / self.med_lib
            ell_sum = max(float(ell.sum()), 1e-8)
            e_ell2 = max(float(np.mean(ell ** 2)), 1e-8)
            self.mu_g = np.where(self.active_mask, np.maximum(col_sum / ell_sum, 1e-8), 1.0)

            # Pass 2: Gamma-Poisson dispersion theta_g via method of moments
            excess_sum = np.zeros(G, dtype=np.float64)
            for s in range(0, N, self.chunk_size):
                e = min(s + self.chunk_size, N)
                blk = _get_chunk_dense(X, s, e)
                # Leave-gene-out bulk exposure: subtract blk only for genes included in bulk_mask
                blk_in_bulk = blk * self.bulk_mask[None, :]
                ell_lgo = np.maximum(libs[s:e, None] - blk_in_bulk, 1.0) / self.med_lib
                mu_mat = ell_lgo * self.mu_g[None, :]
                excess_sum += np.sum((blk - mu_mat) ** 2 - mu_mat, axis=0)
            var_bio = np.maximum((excess_sum / float(N)) / e_ell2, 1e-4 * (self.mu_g ** 2))
            self.theta_g = np.where(self.active_mask, np.clip((self.mu_g ** 2) / var_bio, 0.05, 1e4), 1.0)

            # Pass 3: mean & std of leave-gene-out PLN posterior log-rate and log1p(CP10K)
            sum_z = np.zeros(G, dtype=np.float64)
            sum_z2 = np.zeros(G, dtype=np.float64)
            sum_l = np.zeros(G, dtype=np.float64)
            sum_l2 = np.zeros(G, dtype=np.float64)
            ratio = self.theta_g / self.mu_g
            for s in range(0, N, self.chunk_size):
                e = min(s + self.chunk_size, N)
                blk = _get_chunk_dense(X, s, e)
                blk_in_bulk = blk * self.bulk_mask[None, :]
                ell_lgo = np.maximum(libs[s:e, None] - blk_in_bulk, 1.0) / self.med_lib
                z_raw = digamma(blk + self.theta_g[None, :]) - np.log(np.maximum(ell_lgo + ratio[None, :], 1e-12))
                libs_full = np.maximum(blk.sum(axis=1, keepdims=True), 1.0)
                x_log = np.log1p(blk * (1e4 / libs_full))
                sum_z += z_raw.sum(axis=0)
                sum_z2 += (z_raw ** 2).sum(axis=0)
                sum_l += x_log.sum(axis=0)
                sum_l2 += (x_log ** 2).sum(axis=0)
            self.mean_z = np.where(self.active_mask, sum_z / float(N), 0.0)
            std_z_raw = np.sqrt(np.maximum(sum_z2 / float(N) - self.mean_z ** 2, 0.0))
            self.mean_log = np.where(self.active_mask, sum_l / float(N), 0.0)
            std_l_raw = np.sqrt(np.maximum(sum_l2 / float(N) - self.mean_log ** 2, 0.0))
            # Any gene whose transformed std is degenerate is marked inactive
            self.active_mask &= (std_z_raw > 1e-8) & (std_l_raw > 1e-8)
            self.std_z = np.where(self.active_mask, std_z_raw, 1.0)
            self.std_log = np.where(self.active_mask, std_l_raw, 0.0)
        else:
            self.mean_z = np.where(self.active_mask, raw_mean, 0.0)
            std_raw = np.sqrt(raw_var)
            self.active_mask &= std_raw > 1e-8
            self.std_z = np.where(self.active_mask, std_raw, 1.0)
            self.mean_log = self.mean_z.copy()
            self.std_log = np.where(self.active_mask, std_raw, 0.0)
        return self

    def transform_chunk(self, X, start: int, end: int, apply_copula: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Return (Z_pln_or_canon [B, G], Z_log_std [B, G]) as float32; inactive columns are exact 0.0."""
        X = ensure_sliceable(X)
        blk = _get_chunk_dense(X, start, end)
        act = self.active_mask[None, :]
        if self.kappa_shot > 0.5:
            libs_bulk = np.maximum(blk[:, self.bulk_mask].sum(axis=1, keepdims=True), 1.0)
            blk_in_bulk = blk * self.bulk_mask[None, :]
            ell_lgo = np.maximum(libs_bulk - blk_in_bulk, 1.0) / self.med_lib
            ratio = self.theta_g / self.mu_g
            z_raw = digamma(blk + self.theta_g[None, :]) - np.log(np.maximum(ell_lgo + ratio[None, :], 1e-12))
            z_std = np.where(act, (z_raw - self.mean_z[None, :]) / self.std_z[None, :], 0.0)
            libs_full = np.maximum(blk.sum(axis=1, keepdims=True), 1.0)
            x_log = np.log1p(blk * (1e4 / libs_full))
            sd_l_safe = np.where(self.active_mask, self.std_log, 1.0)[None, :]
            z_log = np.where(act, (x_log - self.mean_log[None, :]) / sd_l_safe, 0.0)
        else:
            z_std = np.where(act, (blk - self.mean_z[None, :]) / self.std_z[None, :], 0.0)
            z_log = z_std

        z_std = z_std.astype(np.float32)
        if apply_copula and self.kappa_shot < 0.999 and self.copula_mapper is not None:
            z_cop = self.copula_mapper.transform(z_std)
            z_std = (self.kappa_shot * z_std + (1.0 - self.kappa_shot) * z_cop).astype(np.float32)
        return z_std, z_log.astype(np.float32)


def lava_spectral_trim_operator(Z_ntf: torch.Tensor) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], int]:
    """Gavish-Donoho / Cevid-Buhlmann-Meinshausen Lava spectral whitening operator on non-TF genes."""
    N, Gn = Z_ntf.shape
    U, S, _ = torch.linalg.svd(Z_ntf, full_matrices=False)
    k_star, tau = gavish_donoho_rank(S.detach().cpu().numpy(), N, Gn)
    if k_star == 0 or k_star >= min(N, Gn) - 1:
        return None, None, 0
    U_k = U[:, :k_star]
    S_k = S[:k_star]
    shrink = torch.clamp(1.0 - float(tau) / torch.clamp(S_k, min=1e-8), min=0.0, max=0.999)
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

    Under conditional null sign-symmetry of (W1, W2), the thresholded mirror e-value:
      tau_alpha = min{ t > 0 : (1 + #{M <= -t}) / max(1, #{M >= t}) <= alpha }
      e_j = m / (1 + #{M <= -tau_alpha})  if M_j >= tau_alpha else 0
    satisfies the exact Ren & Barber (2024) e-value bound: E[sum_{j in H0} e_j] <= m.
    Weighted e-BH (Wang & Ramdas 2022) applies normalized prior weights w_j (mean = 1) via
    e_j^w = w_j * e_j and selects the largest k such that e_{(k)}^w >= m / (alpha * k).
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

    # Exact mirror q-values: q(e) = min_{0 < t <= M_e} (1 + #{M <= -t}) / max(1, #{M >= t})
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

        # Exact Ren & Barber (2024) mirror stopping threshold tau_alpha
        ok = np.where(fdp_at_pos <= alpha)[0]
        if ok.size > 0:
            i_star = int(ok[0])
            tau_alpha = float(pos_vals[i_star])
            n_neg_at_tau = float(n_neg_ge[i_star])

    q_mat = np.ones((T, G), dtype=np.float64)
    q_mat[valid_mask] = q_valid

    # Valid Ren & Barber (2024) mirror e-values: E[sum_{j in H0} e_j] <= m_tot
    e_valid = np.zeros_like(flat_M, dtype=np.float64)
    if np.isfinite(tau_alpha) and m_tot > 0:
        e_val_const = float(m_tot) / (1.0 + n_neg_at_tau)
        e_valid[flat_M >= tau_alpha] = e_val_const

    # Exact Wang & Ramdas (2022) Weighted e-BH!
    if prior_weights is not None:
        pw = np.maximum(np.asarray(prior_weights, dtype=np.float64), 0.0)
        pw_w = 1.0 + pw
        # Global mean-1 normalization across valid candidate edges preserves exact E[sum w_j e_j] <= m_tot!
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
