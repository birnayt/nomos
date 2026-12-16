"""
Canonical data transformations, spectral operators, robust regression, and
valid Mirror e-BH inference for nomos v1.4.0.

All transformations are smooth and continuous across count and continuous regimes,
operate identically at any sample size N via bounded-memory chunked passes, and
contain zero hard regime cliffs or non-robust fallback rescues.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import scipy.sparse as sp
import torch
from scipy import stats


def ensure_sliceable(X):
    """Convert COO or unsupported sparse formats to CSR for safe row slicing."""
    if sp.issparse(X) and not (sp.isspmatrix_csr(X) or sp.isspmatrix_csc(X)):
        return X.tocsr()
    return X


def _get_chunk_dense(X, start: int, end: int, dtype=np.float64) -> np.ndarray:
    blk = X[start:end]
    if sp.issparse(blk):
        return blk.toarray().astype(dtype, copy=False)
    return np.asarray(blk, dtype=dtype)


def detect_shot_noise_kappa(X, chunk_size: int = 8192) -> float:
    """
    Smooth lattice count-ness weight kappa in [0, 1] computed across all entries:
      - Returns 0.0 if any entry is strictly negative (log/z-score domain).
      - Otherwise returns max(0, E[min(x, 1)^2 * cos(2*pi*x)])^2 over all x > 0.
    Evaluates to 1.0 identically on nonnegative integer counts, 0.0 on tiny scaled
    floats, and varies C^1-continuously with zero cliff at 0.5.
    """
    X = ensure_sliceable(X)
    N, G = X.shape
    if N == 0 or G == 0:
        return 0.0
    cos_sum = 0.0
    nz_count = 0
    if sp.issparse(X):
        d = X.data
        if d.size > 0:
            if not np.all(np.isfinite(d)):
                raise ValueError("Input expression matrix contains NaN or Inf values.")
            if float(np.min(d)) < 0.0:
                return 0.0
            nz = d[d > 0.0].astype(np.float64, copy=False)
            if nz.size > 0:
                amp = np.minimum(nz, 1.0)
                cos_sum = float(np.sum((amp * amp) * np.cos(2.0 * np.pi * nz)))
                nz_count = int(nz.size)
    else:
        for s in range(0, N, chunk_size):
            e = min(s + chunk_size, N)
            blk = _get_chunk_dense(X, s, e, dtype=np.float64)
            if not np.all(np.isfinite(blk)):
                raise ValueError("Input expression matrix contains NaN or Inf values.")
            if float(np.min(blk)) < 0.0:
                return 0.0
            nz = blk[blk > 0.0]
            if nz.size > 0:
                amp = np.minimum(nz, 1.0)
                cos_sum += float(np.sum((amp * amp) * np.cos(2.0 * np.pi * nz)))
                nz_count += int(nz.size)
    if nz_count == 0:
        return 0.0
    lat = max(0.0, cos_sum / float(nz_count))
    return float(min(1.0, lat * lat))

def gavish_donoho_omega(beta: float) -> float:
    """Gavish & Donoho (2014) cubic approximation omega(beta) for unknown-noise MP threshold."""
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


class UnifiedCopulaMapper:
    """
    Single unified mid-rank Blom normal-score Gaussian copula mapper used at EVERY sample size N.
    Fits up to `max_knots = 8192` evenly spaced standardized reference rows plus fixed per-gene
    reference Blom moments `(z_mean, z_sd)`, making `transform()` strictly row-independent and
    chunk-invariant.
    """

    def __init__(self, max_knots: int = 8192):
        self.max_knots = int(max_knots)
        self.q_x: Optional[np.ndarray] = None
        self.active: Optional[np.ndarray] = None
        self.z_mean: Optional[np.ndarray] = None
        self.z_sd: Optional[np.ndarray] = None

    def fit_from_matrix(
        self, X, active_mask: np.ndarray, mean_raw: np.ndarray, std_raw: np.ndarray
    ) -> "UnifiedCopulaMapper":
        X = ensure_sliceable(X)
        N, G = X.shape
        K = min(N, self.max_knots)
        idx = np.linspace(0, N - 1, K, dtype=int) if N > K else np.arange(N, dtype=int)
        sub = X[idx].toarray().astype(np.float64, copy=False) if sp.issparse(X) else np.asarray(X[idx], dtype=np.float64)
        sub = (sub - mean_raw[None, :]) / np.maximum(std_raw[None, :], 1e-30)
        sub[:, ~active_mask] = 0.0
        self.q_x = np.sort(sub.astype(np.float32), axis=0)
        self.active = active_mask.copy()
        self.z_mean = np.zeros(G, dtype=np.float64)
        self.z_sd = np.ones(G, dtype=np.float64)
        if K > 1:
            for g in range(G):
                if not self.active[g]:
                    continue
                ref = self.q_x[:, g]
                if ref[-1] - ref[0] <= 1e-12:
                    continue
                lo = np.searchsorted(ref, ref, side="left")
                hi = np.searchsorted(ref, ref, side="right")
                mid_rank = 0.5 * (lo + hi) + 0.5
                u = np.clip((mid_rank - 0.375) / (K + 0.25), 1e-6, 1.0 - 1e-6)
                z = stats.norm.ppf(u).astype(np.float64)
                zm = float(np.mean(z))
                zs = float(np.std(z - zm))
                self.z_mean[g] = zm
                self.z_sd[g] = zs if zs > 1e-8 else 0.0
        return self

    def transform(self, Z_raw: np.ndarray) -> np.ndarray:
        Z_raw = np.asarray(Z_raw, dtype=np.float32)
        N, G = Z_raw.shape
        out = np.zeros((N, G), dtype=np.float32)
        K = self.q_x.shape[0]
        if K <= 1:
            return out
        for g in range(G):
            if not self.active[g] or self.z_sd[g] <= 1e-8:
                continue
            ref = self.q_x[:, g]
            if ref[-1] - ref[0] <= 1e-12:
                continue
            col = Z_raw[:, g]
            lo = np.searchsorted(ref, col, side="left")
            hi = np.searchsorted(ref, col, side="right")
            mid_rank = 0.5 * (lo + hi) + 0.5
            u = np.clip((mid_rank - 0.375) / (K + 0.25), 1e-6, 1.0 - 1e-6)
            z = stats.norm.ppf(u).astype(np.float64)
            out[:, g] = ((z - self.z_mean[g]) / self.z_sd[g]).astype(np.float32)
        return out

class StreamingCanonicalTransform:
    """
    Smooth, continuous, single-code-path count-to-continuous transformation:
      Z_canon    = kappa * Z_count + (1 - kappa) * Z_copula
      Z_pert_in  = kappa * Z_PR    + (1 - kappa) * Z_canon
      Z_pert_out = kappa * Z_CP    + (1 - kappa) * Z_canon
    where kappa in [0, 1] is the smooth lattice count-ness weight.
    Operates identically across all sample sizes N via chunked passes.
    """

    def __init__(self, chunk_size: int = 8192, seed: int = 42):
        self.chunk_size = chunk_size
        self.seed = seed
        self.n_cells: int = 0
        self.kappa_shot: float = 0.0
        self.rho_lib: float = 0.0
        self.scale_c: float = 1.0
        self.active_mask: Optional[np.ndarray] = None
        self.pool_mask: Optional[np.ndarray] = None
        self.med_log_lgo: Optional[np.ndarray] = None
        self.js_b: Optional[np.ndarray] = None
        self.mu_pr: Optional[np.ndarray] = None
        self.inv_th_pr: Optional[np.ndarray] = None
        self.mean_raw: Optional[np.ndarray] = None
        self.std_raw: Optional[np.ndarray] = None
        self.mean_cnt: Optional[np.ndarray] = None
        self.std_cnt: Optional[np.ndarray] = None
        self.mean_pr: Optional[np.ndarray] = None
        self.std_pr: Optional[np.ndarray] = None
        self.mean_cp: Optional[np.ndarray] = None
        self.std_cp: Optional[np.ndarray] = None
        self.std_log: Optional[np.ndarray] = None
        self.copula_mapper: Optional[UnifiedCopulaMapper] = None

    def _chunk_ell_eff_np(self, blk: np.ndarray, lp: Optional[np.ndarray] = None) -> np.ndarray:
        if self.rho_lib <= 0.0:
            return np.ones_like(blk, dtype=np.float64)
        if lp is None:
            lp = np.maximum(blk[:, self.pool_mask].sum(axis=1, keepdims=True), 1.0)
        lgo = np.maximum(lp - blk * self.pool_mask[None, :], 1.0)
        ell_g = np.exp(self.rho_lib * (np.log(lgo) - self.med_log_lgo[None, :]))
        return 1.0 + self.js_b[None, :] * (ell_g - 1.0)

    def fit(self, X, tf_indices: Optional[np.ndarray] = None, device: Optional[torch.device] = None) -> "StreamingCanonicalTransform":
        X = ensure_sliceable(X)
        N, G = X.shape
        self.n_cells = N
        self.kappa_shot = detect_shot_noise_kappa(X, chunk_size=self.chunk_size)

        use_gpu = (device is not None and device.type == "cuda")
        if use_gpu:
            cs_t = torch.zeros(G, dtype=torch.float64, device=device)
            cq_t = torch.zeros(G, dtype=torch.float64, device=device)
            for s in range(0, N, self.chunk_size):
                e = min(s + self.chunk_size, N)
                bt = torch.from_numpy(_get_chunk_dense(X, s, e, dtype=np.float32)).to(device)
                cs_t += bt.double().sum(dim=0)
                cq_t += (bt.double() ** 2).sum(dim=0)
                del bt
            col_sum = cs_t.cpu().numpy()
            col_sq = cq_t.cpu().numpy()
        else:
            col_sum = np.zeros(G, dtype=np.float64)
            col_sq = np.zeros(G, dtype=np.float64)
            for s in range(0, N, self.chunk_size):
                e = min(s + self.chunk_size, N)
                blk = _get_chunk_dense(X, s, e, dtype=np.float64)
                col_sum += blk.sum(axis=0)
                col_sq += (blk ** 2).sum(axis=0)

        raw_mean = col_sum / float(N)
        raw_var = np.maximum(col_sq / float(N) - raw_mean ** 2, 0.0)
        raw_std = np.sqrt(raw_var)
        max_std = float(np.max(raw_std)) if raw_std.size > 0 else 0.0
        self.active_mask = (raw_std > (1e-8 * max_std)) if max_std > 0.0 else np.zeros(G, dtype=bool)
        self.mean_raw = np.where(self.active_mask, raw_mean, 0.0)
        self.std_raw = np.where(self.active_mask, raw_std, 1.0)

        # Fit continuous copula mapper whenever continuous weight (1 - kappa) > 0
        if self.kappa_shot < 1.0:
            self.copula_mapper = UnifiedCopulaMapper().fit_from_matrix(X, self.active_mask, self.mean_raw, self.std_raw)

        # Fit smooth count-space exposure & Pearson residual statistics whenever kappa > 0
        if self.kappa_shot > 0.0:
            self.active_mask &= col_sum > 0.0
            act_idx = np.where(self.active_mask)[0]
            non_tf_mask = np.ones(G, dtype=bool)
            if tf_indices is not None:
                non_tf_mask[np.asarray(tf_indices, dtype=int)] = False
            ntf_act = np.where(self.active_mask & non_tf_mask)[0]
            # Strictly disjoint non-TF exposure pool whenever non-TF active genes exist
            exp_pool = ntf_act if len(ntf_act) > 0 else act_idx
            self.pool_mask = np.zeros(G, dtype=bool)
            self.pool_mask[exp_pool] = True

            # Deterministic variance-rank odd/even split (seed-independent!) for smooth rho_lib
            self.rho_lib = 0.0
            libs_pool_all = np.empty(N, dtype=np.float64)
            if len(exp_pool) >= 2:
                order_pool = exp_pool[np.argsort(raw_var[exp_pool])]
                gA, gB = order_pool[0::2], order_pool[1::2]
                lA_all = np.empty(N, dtype=np.float64)
                lB_all = np.empty(N, dtype=np.float64)
                if sp.issparse(X):
                    m_pool = np.zeros(G, dtype=np.float64); m_pool[exp_pool] = 1.0
                    m_A = np.zeros(G, dtype=np.float64); m_A[gA] = 1.0
                    m_B = np.zeros(G, dtype=np.float64); m_B[gB] = 1.0
                    libs_pool_all[:] = np.maximum(np.asarray(X @ m_pool).ravel(), 1.0)
                    lA_all[:] = np.log1p(np.maximum(np.asarray(X @ m_A).ravel(), 0.0))
                    lB_all[:] = np.log1p(np.maximum(np.asarray(X @ m_B).ravel(), 0.0))
                else:
                    for s in range(0, N, self.chunk_size):
                        e = min(s + self.chunk_size, N)
                        blk = _get_chunk_dense(X, s, e, dtype=np.float64)
                        libs_pool_all[s:e] = np.maximum(blk[:, exp_pool].sum(axis=1), 1.0)
                        lA_all[s:e] = np.log1p(blk[:, gA].sum(axis=1))
                        lB_all[s:e] = np.log1p(blk[:, gB].sum(axis=1))
                if float(np.std(lA_all)) > 1e-8 and float(np.std(lB_all)) > 1e-8:
                    r_raw = float(np.corrcoef(lA_all, lB_all)[0, 1])
                    # Smooth continuous soft-threshold at 3*SE = 3/sqrt(N) (zero jump at threshold!)
                    # Smooth positive-part shrinkage + exact Spearman-Brown (1910) full-pool reliability 2*r / (1 + r)
                    r_sb = float(np.clip(max(0.0, r_raw * r_raw - 9.0 / max(N, 1)) / max(r_raw, 1e-8), 0.0, 1.0)) if r_raw > 0.0 else 0.0
                    self.rho_lib = float(np.clip((2.0 * r_sb) / (1.0 + r_sb), 0.0, 1.0))
            else:
                for s in range(0, N, self.chunk_size):
                    e = min(s + self.chunk_size, N)
                    blk = _get_chunk_dense(X, s, e, dtype=np.float64)
                    libs_pool_all[s:e] = np.maximum(blk[:, exp_pool].sum(axis=1), 1.0) if len(exp_pool) > 0 else 1.0

            med_pool = max(float(np.median(libs_pool_all)), 1.0)
            self.scale_c = 1e4 / med_pool

            if self.rho_lib > 0.0:
                n_ref = min(N, 16384)
                ref_idx = np.linspace(0, N - 1, n_ref, dtype=int)
                blk_ref = X[ref_idx]
                blk_ref = blk_ref.toarray().astype(np.float64) if sp.issparse(blk_ref) else np.asarray(blk_ref, dtype=np.float64)
                lp_ref = np.maximum(blk_ref[:, exp_pool].sum(axis=1, keepdims=True), 1.0)
                lgo_ref = np.maximum(lp_ref - blk_ref * self.pool_mask[None, :], 1.0)
                self.med_log_lgo = np.median(np.log(lgo_ref), axis=0)

                if use_gpu:
                    se_t = torch.zeros(G, dtype=torch.float64, device=device)
                    se2_t = torch.zeros(G, dtype=torch.float64, device=device)
                    sye_t = torch.zeros(G, dtype=torch.float64, device=device)
                    pm_t = torch.tensor(self.pool_mask, dtype=torch.float32, device=device)
                    ml_t = torch.tensor(self.med_log_lgo, dtype=torch.float32, device=device)
                    for s in range(0, N, self.chunk_size):
                        e = min(s + self.chunk_size, N)
                        bt = torch.from_numpy(_get_chunk_dense(X, s, e, dtype=np.float32)).to(device)
                        lpt = torch.from_numpy(libs_pool_all[s:e, None].astype(np.float32)).to(device)
                        lgo = torch.clamp(lpt - bt * pm_t[None, :], min=1.0)
                        eg64 = torch.exp(float(self.rho_lib) * (torch.log(lgo) - ml_t[None, :])).double()
                        se_t += eg64.sum(dim=0)
                        se2_t += (eg64 ** 2).sum(dim=0)
                        sye_t += (bt.double() * eg64).sum(dim=0)
                        del bt, lpt, lgo, eg64
                    sum_e, sum_e2, sum_ye = se_t.cpu().numpy(), se2_t.cpu().numpy(), sye_t.cpu().numpy()
                else:
                    sum_e = np.zeros(G, dtype=np.float64)
                    sum_e2 = np.zeros(G, dtype=np.float64)
                    sum_ye = np.zeros(G, dtype=np.float64)
                    for s in range(0, N, self.chunk_size):
                        e = min(s + self.chunk_size, N)
                        blk = _get_chunk_dense(X, s, e, dtype=np.float64)
                        lp = libs_pool_all[s:e, None]
                        lgo = np.maximum(lp - blk * self.pool_mask[None, :], 1.0)
                        ell_g = np.exp(self.rho_lib * (np.log(lgo) - self.med_log_lgo[None, :]))
                        sum_e += ell_g.sum(axis=0)
                        sum_e2 += (ell_g ** 2).sum(axis=0)
                        sum_ye += (blk * ell_g).sum(axis=0)

                ell_mu = sum_e / float(N)
                ell_var = np.maximum(sum_e2 - float(N) * (ell_mu ** 2), 0.0)
                cov_ye = sum_ye - float(N) * raw_mean * ell_mu
                b_raw = np.where(ell_var > 1e-8, np.maximum(cov_ye / np.maximum(ell_var, 1e-8), 0.0), 0.0)
                y_var_tot = np.maximum(col_sq - float(N) * (raw_mean ** 2), 0.0)
                rss_e = np.maximum(y_var_tot - 2.0 * b_raw * cov_ye + (b_raw ** 2) * ell_var, 1e-12)
                se_b = np.sqrt((rss_e / max(N - 2, 1)) / np.maximum(ell_var, 1e-8))
                t_b = np.where((ell_var > 1e-8) & (se_b > 1e-12), b_raw / np.maximum(se_b, 1e-12), 0.0)
                # Continuous empirical-Bayes positive-part shrinkage (smooth at t_b = 3)
                self.js_b = np.clip(1.0 - 9.0 / np.maximum(t_b ** 2, 1e-12), 0.0, 1.0)
            else:
                self.med_log_lgo = np.zeros(G, dtype=np.float64)
                self.js_b = np.zeros(G, dtype=np.float64)

            if use_gpu:
                sz_t = torch.zeros(G, dtype=torch.float64, device=device)
                sz2_t = torch.zeros(G, dtype=torch.float64, device=device)
                scp_t = torch.zeros(G, dtype=torch.float64, device=device)
                scp2_t = torch.zeros(G, dtype=torch.float64, device=device)
                syoe_t = torch.zeros(G, dtype=torch.float64, device=device)
                pm_t = torch.tensor(self.pool_mask, dtype=torch.float32, device=device)
                ml_t = torch.tensor(self.med_log_lgo, dtype=torch.float32, device=device)
                jb_t = torch.tensor(self.js_b, dtype=torch.float32, device=device)
                for s in range(0, N, self.chunk_size):
                    e = min(s + self.chunk_size, N)
                    bt = torch.from_numpy(_get_chunk_dense(X, s, e, dtype=np.float32)).to(device)
                    if self.rho_lib > 0.0:
                        lpt = torch.from_numpy(libs_pool_all[s:e, None].astype(np.float32)).to(device)
                        lgo = torch.clamp(lpt - bt * pm_t[None, :], min=1.0)
                        ee = torch.clamp(1.0 + jb_t[None, :] * (torch.exp(float(self.rho_lib) * (torch.log(lgo) - ml_t[None, :])) - 1.0), min=1e-4)
                        xl = torch.log1p(bt * (float(self.scale_c) / ee)).double()
                        syoe_t += (bt / ee).double().sum(dim=0)
                        del lpt, lgo, ee
                    else:
                        xl = torch.log1p(bt * float(self.scale_c)).double()
                        syoe_t += bt.double().sum(dim=0)
                    sz_t += xl.sum(dim=0)
                    sz2_t += (xl ** 2).sum(dim=0)
                    del xl
                    lf = torch.clamp(bt.sum(dim=1, keepdim=True), min=1.0)
                    xcp = torch.log1p(bt * (1e4 / lf)).double()
                    scp_t += xcp.sum(dim=0)
                    scp2_t += (xcp ** 2).sum(dim=0)
                    del bt, lf, xcp
                sum_z, sum_z2 = sz_t.cpu().numpy(), sz2_t.cpu().numpy()
                sum_cp, sum_cp2 = scp_t.cpu().numpy(), scp2_t.cpu().numpy()
                sum_y_over_e = syoe_t.cpu().numpy()
            else:
                sum_z = np.zeros(G, dtype=np.float64); sum_z2 = np.zeros(G, dtype=np.float64)
                sum_cp = np.zeros(G, dtype=np.float64); sum_cp2 = np.zeros(G, dtype=np.float64)
                sum_y_over_e = np.zeros(G, dtype=np.float64)
                for s in range(0, N, self.chunk_size):
                    e = min(s + self.chunk_size, N)
                    blk = _get_chunk_dense(X, s, e, dtype=np.float64)
                    ell_eff = self._chunk_ell_eff_np(blk, libs_pool_all[s:e, None])
                    x_log = np.log1p(blk * (self.scale_c / np.maximum(ell_eff, 1e-4)))
                    libs_full = np.maximum(blk.sum(axis=1, keepdims=True), 1.0)
                    x_cp = np.log1p(blk * (1e4 / libs_full))
                    sum_z += x_log.sum(axis=0); sum_z2 += (x_log ** 2).sum(axis=0)
                    sum_cp += x_cp.sum(axis=0); sum_cp2 += (x_cp ** 2).sum(axis=0)
                    sum_y_over_e += (blk / np.maximum(ell_eff, 1e-4)).sum(axis=0)

            self.mean_cnt = np.where(self.active_mask, sum_z / float(N), 0.0)
            std_cnt_raw = np.sqrt(np.maximum(sum_z2 / float(N) - self.mean_cnt ** 2, 0.0))
            self.mean_cp = np.where(self.active_mask, sum_cp / float(N), 0.0)
            std_cp_raw = np.sqrt(np.maximum(sum_cp2 / float(N) - self.mean_cp ** 2, 0.0))
            if self.kappa_shot >= 1.0:
                self.active_mask &= (std_cnt_raw > 1e-8) & (std_cp_raw > 1e-8)
            self.std_cnt = np.where(self.active_mask & (std_cnt_raw > 1e-8), std_cnt_raw, 1.0)
            self.std_cp = np.where(self.active_mask & (std_cp_raw > 1e-8), std_cp_raw, 0.0)

            self.mu_pr = np.where(self.active_mask, np.maximum(sum_y_over_e / float(N), 1e-8), 1.0)
            clip_v = math.sqrt(float(N))
            if use_gpu:
                ex_t = torch.zeros(G, dtype=torch.float64, device=device)
                m2_t = torch.zeros(G, dtype=torch.float64, device=device)
                mu_pr_t = torch.tensor(self.mu_pr, dtype=torch.float32, device=device)
                pm_t = torch.tensor(self.pool_mask, dtype=torch.float32, device=device)
                ml_t = torch.tensor(self.med_log_lgo, dtype=torch.float32, device=device)
                jb_t = torch.tensor(self.js_b, dtype=torch.float32, device=device)
                for s in range(0, N, self.chunk_size):
                    e = min(s + self.chunk_size, N)
                    bt = torch.from_numpy(_get_chunk_dense(X, s, e, dtype=np.float32)).to(device)
                    if self.rho_lib > 0.0:
                        lpt = torch.from_numpy(libs_pool_all[s:e, None].astype(np.float32)).to(device)
                        lgo = torch.clamp(lpt - bt * pm_t[None, :], min=1.0)
                        ee = 1.0 + jb_t[None, :] * (torch.exp(float(self.rho_lib) * (torch.log(lgo) - ml_t[None, :])) - 1.0)
                        mm = ee * mu_pr_t[None, :]
                        del lpt, lgo, ee
                    else:
                        mm = mu_pr_t[None, :].expand_as(bt)
                    diff_b = (bt - mm).double()
                    ex_t += (diff_b * diff_b - mm.double()).sum(dim=0)
                    m2_t += (mm.double() ** 2).sum(dim=0)
                    del bt, mm, diff_b
                self.inv_th_pr = np.clip(ex_t.cpu().numpy() / np.maximum(m2_t.cpu().numpy(), 1e-12), 1e-4, 20.0)
                ith_t = torch.tensor(self.inv_th_pr, dtype=torch.float32, device=device)
                act_gpu = torch.tensor(self.active_mask, dtype=torch.bool, device=device)
                ps_t = torch.zeros(G, dtype=torch.float64, device=device)
                pq_t = torch.zeros(G, dtype=torch.float64, device=device)
                for s in range(0, N, self.chunk_size):
                    e = min(s + self.chunk_size, N)
                    bt = torch.from_numpy(_get_chunk_dense(X, s, e, dtype=np.float32)).to(device)
                    if self.rho_lib > 0.0:
                        lpt = torch.from_numpy(libs_pool_all[s:e, None].astype(np.float32)).to(device)
                        lgo = torch.clamp(lpt - bt * pm_t[None, :], min=1.0)
                        ee = 1.0 + jb_t[None, :] * (torch.exp(float(self.rho_lib) * (torch.log(lgo) - ml_t[None, :])) - 1.0)
                        mm = ee * mu_pr_t[None, :]
                        del lpt, lgo, ee
                    else:
                        mm = mu_pr_t[None, :].expand_as(bt)
                    pr_b = torch.where(act_gpu[None, :], (bt - mm) / torch.sqrt(torch.clamp(mm + ith_t[None, :] * (mm ** 2), min=1e-12)), torch.zeros_like(bt))
                    pr_b = torch.clamp(pr_b, -clip_v, clip_v).double()
                    ps_t += pr_b.sum(dim=0)
                    pq_t += (pr_b ** 2).sum(dim=0)
                    del bt, mm, pr_b
                pr_sum, pr_sq = ps_t.cpu().numpy(), pq_t.cpu().numpy()
            else:
                ex_sum = np.zeros(G, dtype=np.float64)
                m2_sum = np.zeros(G, dtype=np.float64)
                for s in range(0, N, self.chunk_size):
                    e = min(s + self.chunk_size, N)
                    blk = _get_chunk_dense(X, s, e, dtype=np.float64)
                    ell_eff = self._chunk_ell_eff_np(blk, libs_pool_all[s:e, None])
                    mu_mat = ell_eff * self.mu_pr[None, :]
                    ex_sum += ((blk - mu_mat) ** 2 - mu_mat).sum(axis=0)
                    m2_sum += (mu_mat ** 2).sum(axis=0)
                self.inv_th_pr = np.clip(ex_sum / np.maximum(m2_sum, 1e-12), 1e-4, 20.0)
                pr_sum = np.zeros(G, dtype=np.float64)
                pr_sq = np.zeros(G, dtype=np.float64)
                for s in range(0, N, self.chunk_size):
                    e = min(s + self.chunk_size, N)
                    blk = _get_chunk_dense(X, s, e, dtype=np.float64)
                    ell_eff = self._chunk_ell_eff_np(blk, libs_pool_all[s:e, None])
                    mu_mat = ell_eff * self.mu_pr[None, :]
                    pr = np.where(self.active_mask[None, :], (blk - mu_mat) / np.sqrt(np.maximum(mu_mat + self.inv_th_pr[None, :] * (mu_mat ** 2), 1e-12)), 0.0)
                    pr = np.clip(pr, -clip_v, clip_v)
                    pr_sum += pr.sum(axis=0)
                    pr_sq += (pr ** 2).sum(axis=0)
            self.mean_pr = np.where(self.active_mask, pr_sum / float(N), 0.0)
            sd_pr = np.sqrt(np.maximum(pr_sq / float(N) - self.mean_pr ** 2, 0.0))
            self.std_pr = np.where(self.active_mask & (sd_pr > 1e-8), sd_pr, 1.0)
            # Smooth continuous std_log interpolating CP10K std (kappa=1) and raw std (kappa=0)
            self.std_log = np.where(
                self.active_mask,
                self.kappa_shot * self.std_cp + (1.0 - self.kappa_shot) * raw_std,
                0.0,
            )
        else:
            self.mean_cnt = self.mean_raw.copy()
            self.std_cnt = self.std_raw.copy()
            self.mean_cp = self.mean_raw.copy()
            self.std_cp = np.where(self.active_mask, raw_std, 0.0)
            self.std_log = self.std_cp.copy()
        return self

    def _ensure_torch_params(self, dev: torch.device):
        if getattr(self, "_t_dev", None) == dev:
            return
        self._t_dev = dev
        self._t_mean_raw = torch.tensor(self.mean_raw, dtype=torch.float32, device=dev)
        self._t_inv_std_raw = torch.tensor(np.where(self.active_mask, 1.0 / np.maximum(self.std_raw, 1e-30), 0.0), dtype=torch.float32, device=dev)
        if self.kappa_shot > 0.0:
            self._t_mean_cnt = torch.tensor(self.mean_cnt, dtype=torch.float32, device=dev)
            self._t_inv_std_cnt = torch.tensor(np.where(self.active_mask, 1.0 / np.maximum(self.std_cnt, 1e-12), 0.0), dtype=torch.float32, device=dev)
            self._t_mean_cp = torch.tensor(self.mean_cp, dtype=torch.float32, device=dev)
            self._t_inv_std_cp = torch.tensor(np.where(self.active_mask, 1.0 / np.maximum(self.std_cp, 1e-12), 0.0), dtype=torch.float32, device=dev)
            self._t_pool = torch.tensor(self.pool_mask, dtype=torch.float32, device=dev)
            self._t_med_lgo = torch.tensor(self.med_log_lgo, dtype=torch.float32, device=dev)
            self._t_js_b = torch.tensor(self.js_b, dtype=torch.float32, device=dev)
            self._t_mu_pr = torch.tensor(self.mu_pr, dtype=torch.float32, device=dev)
            self._t_inv_th = torch.tensor(self.inv_th_pr, dtype=torch.float32, device=dev)
            self._t_mean_pr = torch.tensor(self.mean_pr, dtype=torch.float32, device=dev)
            self._t_inv_std_pr = torch.tensor(np.where(self.active_mask, 1.0 / np.maximum(self.std_pr, 1e-12), 0.0), dtype=torch.float32, device=dev)

    def transform_chunk(
        self,
        X,
        start: int,
        end: int,
        apply_copula: bool = True,
        return_pert: bool = False,
    ):
        """
        Smooth continuous NumPy chunk transform:
          Z_canon    = kappa * Z_count + (1 - kappa) * Z_copula
          Z_pert_in  = kappa * Z_PR    + (1 - kappa) * Z_canon
          Z_pert_out = kappa * Z_CP    + (1 - kappa) * Z_canon
        """
        X = ensure_sliceable(X)
        blk = _get_chunk_dense(X, start, end, dtype=np.float64)
        act = self.active_mask[None, :]
        k = self.kappa_shot

        z_cnt = np.zeros_like(blk, dtype=np.float32)
        z_cp = None
        z_pr = None
        if k > 0.0:
            ell_eff = self._chunk_ell_eff_np(blk)
            x_log = np.log1p(blk * (self.scale_c / np.maximum(ell_eff, 1e-4)))
            z_cnt = np.where(act, (x_log - self.mean_cnt[None, :]) / self.std_cnt[None, :], 0.0).astype(np.float32)
            if return_pert:
                libs_full = np.maximum(blk.sum(axis=1, keepdims=True), 1.0)
                x_cp = np.log1p(blk * (1e4 / libs_full))
                sd_cp_s = np.maximum(self.std_cp, 1e-8)[None, :]
                z_cp = np.where(act, (x_cp - self.mean_cp[None, :]) / sd_cp_s, 0.0).astype(np.float32)
                mu_mat = ell_eff * self.mu_pr[None, :]
                pr = np.where(act, (blk - mu_mat) / np.sqrt(np.maximum(mu_mat + self.inv_th_pr[None, :] * (mu_mat ** 2), 1e-12)), 0.0)
                clip_v = math.sqrt(float(max(self.n_cells, 1)))
                pr = np.clip(pr, -clip_v, clip_v)
                z_pr = np.where(act, (pr - self.mean_pr[None, :]) / self.std_pr[None, :], 0.0).astype(np.float32)

        if k < 1.0:
            z_raw = np.where(act, (blk - self.mean_raw[None, :]) / self.std_raw[None, :], 0.0).astype(np.float32)
            z_cont = self.copula_mapper.transform(z_raw) if (apply_copula and self.copula_mapper is not None) else z_raw
            z_canon = (k * z_cnt + (1.0 - k) * z_cont).astype(np.float32) if k > 0.0 else z_cont
        else:
            z_canon = z_cnt

        if not return_pert:
            return z_canon, z_canon
        if k >= 1.0:
            return z_canon, z_pr, z_cp
        if k <= 0.0:
            return z_canon, z_canon, z_canon
        z_pin = (k * z_pr + (1.0 - k) * z_canon).astype(np.float32)
        z_pout = (k * z_cp + (1.0 - k) * z_canon).astype(np.float32)
        return z_canon, z_pin, z_pout

    def transform_chunk_torch(
        self,
        X,
        start: int,
        end: int,
        dev: torch.device,
        apply_copula: bool = True,
        return_pert: bool = False,
        tf_t: Optional[torch.Tensor] = None,
    ):
        """
        GPU-accelerated equivalent of transform_chunk computing the exact same continuous law.
        When kappa == 1.0 (pure integer counts), executes 100% on GPU with zero CPU copula work.
        """
        k = self.kappa_shot
        if k < 1.0:
            out = self.transform_chunk(X, start, end, apply_copula=apply_copula, return_pert=return_pert)
            if return_pert:
                zc, zpin, zpout = (torch.from_numpy(a).to(dev) for a in out)
                return zc, (zpin[:, tf_t] if tf_t is not None else zpin), zpout
            return torch.from_numpy(out[0]).to(dev)

        self._ensure_torch_params(dev)
        X = ensure_sliceable(X)
        blk = torch.from_numpy(_get_chunk_dense(X, start, end, dtype=np.float32)).to(dev)
        if self.rho_lib > 0.0:
            lp = torch.clamp((blk * self._t_pool[None, :]).sum(dim=1, keepdim=True), min=1.0)
            lgo = torch.clamp(lp - blk * self._t_pool[None, :], min=1.0)
            ell_eff = 1.0 + self._t_js_b[None, :] * (torch.exp(float(self.rho_lib) * (torch.log(lgo) - self._t_med_lgo[None, :])) - 1.0)
            del lp, lgo
            x_log = torch.log1p(blk * (float(self.scale_c) / torch.clamp(ell_eff, min=1e-4)))
        else:
            ell_eff = None
            x_log = torch.log1p(blk * float(self.scale_c))
        z_canon = (x_log - self._t_mean_cnt[None, :]) * self._t_inv_std_cnt[None, :]
        del x_log

        if not return_pert:
            del blk, ell_eff
            return z_canon

        libs_full = torch.clamp(blk.sum(dim=1, keepdim=True), min=1.0)
        z_cp = (torch.log1p(blk * (1e4 / libs_full)) - self._t_mean_cp[None, :]) * self._t_inv_std_cp[None, :]
        del libs_full
        clip_v = math.sqrt(float(max(self.n_cells, 1)))
        if tf_t is not None:
            blk_tf = blk[:, tf_t]
            mu_mat = (ell_eff[:, tf_t] * self._t_mu_pr[None, tf_t]) if (ell_eff is not None) else self._t_mu_pr[None, tf_t].expand_as(blk_tf)
            pr = (blk_tf - mu_mat) / torch.sqrt(torch.clamp(mu_mat + self._t_inv_th[None, tf_t] * (mu_mat ** 2), min=1e-12))
            z_pr = (torch.clamp(pr, -clip_v, clip_v) - self._t_mean_pr[None, tf_t]) * self._t_inv_std_pr[None, tf_t]
            del blk_tf
        else:
            mu_mat = (ell_eff * self._t_mu_pr[None, :]) if (ell_eff is not None) else self._t_mu_pr[None, :].expand_as(blk)
            pr = (blk - mu_mat) / torch.sqrt(torch.clamp(mu_mat + self._t_inv_th[None, :] * (mu_mat ** 2), min=1e-12))
            z_pr = (torch.clamp(pr, -clip_v, clip_v) - self._t_mean_pr[None, :]) * self._t_inv_std_pr[None, :]
        del blk, ell_eff, mu_mat, pr
        return z_canon, z_pr, z_cp


def huber_cauchy_irls_batched(V: torch.Tensor, Y: torch.Tensor, max_iter: int = 50, tol: float = 1e-4) -> torch.Tensor:
    """
    Batched Huber-warm-started Cauchy IRLS (Wang-Zhao-Hastie-Owen CATE-RR):
      - Iterations 0..4: convex Huber weights w(u) = min(1, 1.345 / |u|) for stable initialization.
      - Iterations 5..max_iter-1: smooth redescending Cauchy weights w(u) = 1 / (1 + (u / 2.385)^2).
    Weights remain strictly positive in (0, 1] everywhere (zero weight collapse, zero OLS fallback),
    stopping on parameter convergence (max |Delta Omega| < tol) after the Cauchy phase starts.
    """
    T, Gn = Y.shape
    K = V.shape[1]
    if K == 0:
        return torch.zeros((T, 0), dtype=Y.dtype, device=Y.device)
    eye_K = 1e-5 * torch.eye(K, device=Y.device, dtype=Y.dtype)
    Omega = torch.linalg.solve(V.T @ V + eye_K, (V.T @ Y.T)).T
    eye_b = eye_K.unsqueeze(0)
    V_exp = V.unsqueeze(0).expand(T, -1, -1)

    for it in range(max_iter):
        Omega_prev = Omega
        resid = Y - Omega @ V.T
        med = torch.median(resid, dim=1, keepdim=True).values
        mad = torch.median(torch.abs(resid - med), dim=1, keepdim=True).values * 1.4826
        scale = torch.clamp(mad, min=1e-6)
        if it < 5:
            u = torch.abs(resid) / (1.345 * scale)
            w = torch.where(u <= 1.0, torch.ones_like(u), 1.0 / torch.clamp(u, min=1e-6))
        else:
            u = resid / (2.385 * scale)
            w = 1.0 / (1.0 + u * u)
        Vw = V.unsqueeze(0) * w.unsqueeze(2)
        A = torch.bmm(Vw.transpose(1, 2), V_exp) + eye_b
        b = torch.bmm(Vw.transpose(1, 2), Y.unsqueeze(2))
        Omega = torch.linalg.solve(A, b).squeeze(2)
        if it >= 5 and float(torch.max(torch.abs(Omega - Omega_prev)).item()) < tol:
            break
    return Omega

def mirror_fdr_ebh(
    W1: np.ndarray,
    W2: np.ndarray,
    tf_indices: np.ndarray,
    prior_weights: Optional[np.ndarray] = None,
    alpha: float = 0.05,
) -> dict:
    """
    Dai et al. (2023) / Ren & Barber (2024) Mirror Statistics + valid Mirror e-values
    and Wang & Ramdas (2022) Weighted e-BH selection.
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
        e_valid[flat_M >= tau_alpha] = float(m_tot) / (1.0 + n_neg_at_tau)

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
            sel_valid[order[: int(passing[-1]) + 1]] = True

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
