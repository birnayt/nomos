"""
Core causal GRN inference and nonlinear perturbation solver for nomos v1.2.0.

Unified canonical architecture:
1. Collider-Free Canonical State:
   - Counts (kappa_shot > 0.5): disjoint non-TF exposure pool, gene-split reliability rho_lib,
     James-Stein exposure elasticity js_b -> collider-free log-rate + Analytic Pearson Residuals.
   - Continuous (kappa_shot <= 0.5): Blom / mid-rank normal-score Gaussian copula.
2. Non-TF-Anchored Soft Lava Spectral Whitening for structural GRN recovery.
3. Multi-Scale Cell-State Local Manifold Jacobians (batched leave-self-out GCV Ridge +
   smooth James-Stein Tipping SBL-ARD + data-driven local weight w_loc = 0.5 * math.sqrt(max(mean_pi, 0.0)) +
   James-Stein pi_g^2 sign stabilization).
4. Sarle (5/9) Bimodality-Gated Self-Stopping Cyclic Non-Gaussian Flow on up to top-200 active TFs.
5. Optional Multi-Window Distributional Weak-Form Trajectory Flux when pseudotime is supplied.
6. EIV-Deattenuated Analytic-Pearson -> log1p(CP10K) Cyclic Perturbation Rollout + Centered Non-TF
   Leak-Free 2-Fold CV Gavish-Donoho Rank-R* Bilinear Epistasis Head.
7. Exact Wang-Zhao-Hastie-Owen (2017) CATE-RR (Huber-initialized Tukey Biweight IRLS) Split-Half
   Mirror e-Values (Ren & Barber 2024) + Wang & Ramdas (2022) Weighted e-BH.
"""
from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from ._canonical import (
    StreamingCanonicalTransform,
    StreamingCopulaMapper,
    apply_spectral_trim,
    copula_normal_score,
    ensure_sliceable,
    gavish_donoho_rank,
    lava_spectral_trim_operator,
    mirror_fdr_ebh,
    tukey_irls_batched,
)


def _gcv_ridge_tf_batch(
    XtX_sym: torch.Tensor,
    XtY: torch.Tensor,
    Y_norm2: torch.Tensor,
    n_eff: float,
    tf_indices: np.ndarray,
    W: torch.Tensor,
    best_rss: torch.Tensor,
    best_alpha: torch.Tensor,
) -> None:
    """Batched vectorized leave-self-out GCV Ridge for all TF targets simultaneously."""
    T, G = XtY.shape
    dev = XtX_sym.device
    valid_pairs = [(pos_i, int(g_idx)) for pos_i, g_idx in enumerate(tf_indices) if 0 <= g_idx < G]
    if not valid_pairs:
        return
    if T <= 1:
        for pos_i, g_idx in valid_pairs:
            W[pos_i, g_idx] = 0.0
            best_rss[g_idx] = Y_norm2[g_idx]
        return

    log_grid = torch.logspace(-2.5, 3.0, 24, device=dev)
    all_idx = torch.arange(T, device=dev)
    chunk = 64

    for c0 in range(0, len(valid_pairs), chunk):
        sub_pairs = valid_pairs[c0 : c0 + chunk]
        B = len(sub_pairs)
        masks = torch.empty((B, T - 1), dtype=torch.long, device=dev)
        b_vec = torch.empty((B, T - 1), dtype=XtY.dtype, device=dev)
        y2_vec = torch.empty((B,), dtype=Y_norm2.dtype, device=dev)
        for bi, (pos_i, g_idx) in enumerate(sub_pairs):
            m = all_idx[all_idx != pos_i]
            masks[bi] = m
            b_vec[bi] = XtY[m, g_idx]
            y2_vec[bi] = Y_norm2[g_idx]

        A_batch = XtX_sym[masks.unsqueeze(2), masks.unsqueeze(1)]
        eigvals, V = torch.linalg.eigh(A_batch)
        s2 = torch.clamp(eigvals, min=0.0)
        VtXy = torch.bmm(V.transpose(1, 2), b_vec.unsqueeze(-1)).squeeze(-1)

        pos = s2 > 1e-8
        UtY2 = torch.where(pos, (VtXy ** 2) / torch.clamp(s2, min=1e-8), torch.zeros_like(VtXy))
        perp = torch.clamp(y2_vec - UtY2.sum(dim=1), min=0.0)

        s_med2 = torch.ones((B,), dtype=s2.dtype, device=dev)
        for bi in range(B):
            sp_i = s2[bi][pos[bi]]
            if sp_i.numel() > 0:
                s_med2[bi] = torch.median(sp_i)

        alphas = s_med2[:, None] * log_grid[None, :]
        s2_exp = s2[:, None, :]
        a_exp = alphas[:, :, None]
        shrink2 = (a_exp / (s2_exp + a_exp + 1e-12)) ** 2
        rss_all = perp[:, None] + (shrink2 * UtY2[:, None, :]).sum(dim=2)
        df_all = (s2_exp / (s2_exp + a_exp + 1e-12)).sum(dim=2)
        denom = torch.clamp(1.0 - df_all / max(n_eff, 2.0), min=0.05) ** 2
        gcv_all = rss_all / denom

        best_k = torch.argmin(gcv_all, dim=1)
        ar_b = torch.arange(B, device=dev)
        a_best = alphas[ar_b, best_k]
        rss_best = torch.clamp(rss_all[ar_b, best_k], min=0.0)

        w_batch = torch.bmm(V, (VtXy / (s2 + a_best[:, None] + 1e-12)).unsqueeze(-1)).squeeze(-1)
        for bi, (pos_i, g_idx) in enumerate(sub_pairs):
            W[masks[bi], g_idx] = w_batch[bi]
            W[pos_i, g_idx] = 0.0
            best_rss[g_idx] = rss_best[bi]
            best_alpha[g_idx] = a_best[bi]


def gcv_ridge_from_suffstats(
    XtX: torch.Tensor,
    XtY: torch.Tensor,
    Y_norm2: torch.Tensor,
    n_eff: float,
    tf_indices: Optional[np.ndarray] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact eigendecomposition GCV Ridge with batched leave-self-out TF selection."""
    T, G = XtY.shape
    dev = XtX.device
    XtX_sym = 0.5 * (XtX + XtX.T)
    eigvals, V = torch.linalg.eigh(XtX_sym)
    s2 = torch.clamp(eigvals, min=0.0)
    VtXtY = V.T @ XtY
    pos = s2 > 1e-8
    UtY2 = torch.zeros_like(VtXtY)
    if pos.any():
        UtY2[pos] = (VtXtY[pos] ** 2) / s2[pos, None]
    perp_norm2 = torch.clamp(Y_norm2 - UtY2.sum(dim=0), min=0.0)

    s_med2 = float(torch.median(s2[pos]).item()) if pos.any() else 1.0
    alphas = torch.logspace(-2.5, 3.0, 24, device=dev) * s_med2

    best_gcv = torch.full((G,), float("inf"), device=dev)
    best_alpha = torch.full((G,), s_med2, device=dev)
    best_rss = torch.zeros((G,), device=dev)

    for a in alphas:
        shrink2 = (a / (s2 + a)) ** 2
        rss = perp_norm2 + (shrink2[:, None] * UtY2).sum(dim=0)
        df_eff = (s2 / (s2 + a)).sum()
        denom = torch.clamp(1.0 - df_eff / max(n_eff, 2.0), min=0.05) ** 2
        gcv = rss / denom
        better = gcv < best_gcv
        best_gcv = torch.where(better, gcv, best_gcv)
        best_alpha = torch.where(better, a, best_alpha)
        best_rss = torch.where(better, rss, best_rss)

    W = V @ (VtXtY / (s2[:, None] + best_alpha[None, :] + 1e-12))

    if tf_indices is not None and len(tf_indices) > 0:
        _gcv_ridge_tf_batch(XtX_sym, XtY, Y_norm2, n_eff, tf_indices, W, best_rss, best_alpha)

    return W, best_rss, best_alpha


def james_stein_sbl_from_suffstats(
    XtX: torch.Tensor,
    XtY: torch.Tensor,
    Y_norm2: torch.Tensor,
    n_eff: float,
    tf_indices: np.ndarray,
    n_iter: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Smooth James-Stein Sparse Bayesian Learning (Tipping 2001 ARD):
      pi_g = max(0, (R^2_g - T/N_eff) / (R^2_g + T/N_eff)) in [0, 1)
    Applies continuous weight pi_g^2 (skipping negligible batched solves where pi_g^2 <= 1e-2).
    """
    W0, rss0, _ = gcv_ridge_from_suffstats(XtX, XtY, Y_norm2, n_eff, tf_indices=tf_indices)
    T, G = XtY.shape
    tss = torch.clamp(Y_norm2, min=1e-8)
    r2 = torch.clamp(1.0 - rss0 / tss, min=0.0, max=0.99)
    dof_ratio = float(T) / max(n_eff, 1.0)
    pi_js = torch.clamp((r2 - dof_ratio) / torch.clamp(r2 + dof_ratio, min=1e-8), min=0.0, max=1.0)

    active_g = torch.where((pi_js ** 2) > 1e-2)[0]
    if n_iter <= 0 or T <= 1 or active_g.numel() == 0:
        return W0, r2, pi_js

    XtX_sym = 0.5 * (XtX + XtX.T)
    sig2 = torch.clamp(rss0 / max(n_eff - min(T, n_eff * 0.5), 1.0), min=1e-5)
    tf_map = {int(t): pos for pos, t in enumerate(tf_indices)}

    W_act = W0[:, active_g].clone()
    XtY_act = XtY[:, active_g]
    sig2_act = sig2[active_g]
    Ga = active_g.numel()
    act_list = active_g.cpu().tolist()
    floor_var = (sig2_act[None, :] / max(n_eff, 1.0)) * float(T)

    chunk = max(16, min(256, int(16_000_000 // max(T * T, 1))))
    for _ in range(n_iter):
        prec = sig2_act[None, :] / (W_act ** 2 + floor_var)
        for col_i, g_orig in enumerate(act_list):
            if g_orig in tf_map:
                prec[tf_map[g_orig], col_i] = 1e9
        W_new = torch.empty_like(W_act)
        for c0 in range(0, Ga, chunk):
            c1 = min(c0 + chunk, Ga)
            A_b = XtX_sym.unsqueeze(0) + torch.diag_embed(prec[:, c0:c1].T)
            b_b = XtY_act[:, c0:c1].T.unsqueeze(-1)
            W_new[:, c0:c1] = torch.linalg.solve(A_b, b_b).squeeze(-1).T
        for col_i, g_orig in enumerate(act_list):
            if g_orig in tf_map:
                W_new[tf_map[g_orig], col_i] = 0.0
        W_act = W_new

    W_out = W0.clone()
    w_sbl = (pi_js[active_g] ** 2)[None, :]
    W_out[:, active_g] = (1.0 - w_sbl) * W0[:, active_g] + w_sbl * W_act
    return W_out, r2, pi_js


def _suffstats_from_tensors(
    X_tf: torch.Tensor,
    Y: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    N = X_tf.shape[0]
    if weights is not None:
        w = weights / torch.clamp(weights.sum(), min=1e-12)
        n_eff = float(1.0 / torch.clamp((w ** 2).sum(), min=1e-12).item())
        sw = torch.sqrt(w * n_eff)[:, None]
        Xw = (X_tf - (w[:, None] * X_tf).sum(0, keepdim=True)) * sw
        Yw = (Y - (w[:, None] * Y).sum(0, keepdim=True)) * sw
    else:
        n_eff = float(N)
        Xw = X_tf - X_tf.mean(0, keepdim=True)
        Yw = Y - Y.mean(0, keepdim=True)
    return Xw.T @ Xw, Xw.T @ Yw, (Yw ** 2).sum(dim=0), n_eff


def _cate_rr_deconfound_gamma(
    Gamma: torch.Tensor,
    Z_ref: torch.Tensor,
    tf_idx: np.ndarray,
    non_tf_idx: np.ndarray,
) -> torch.Tensor:
    """
    Exact Wang-Zhao-Hastie-Owen (2017) CATE-RR (Huber-initialized Tukey Biweight IRLS)
    applied to an un-deconfounded half-split regression matrix Gamma (T x G) using
    orthogonal non-TF residual loadings from Z_ref (Nh_ref x G):
      1. Project Z_ref_ntf orthogonal to Z_ref_tf -> isotropic R_iso -> MP loadings Lam_u (Gn x K*).
      2. Tukey Biweight IRLS of Gamma[:, ntf] on Lam_u -> exact dense confounder projection Omega (T x K*).
         - On unconfounded data (even with nonlinear/copula/EIV spikes in R_iso): 90-95% of Gamma is 0,
           so Tukey Biweight returns Omega = 0 -> ZERO regulator signal removed, ZERO TF-TF collider!
         - On confounded data: removes 100% of dense confounder bias from Gamma[:, ntf]!
      3. Constructs H_exact = Z_ref_tf @ Omega + H_perp_u (100% orthogonal to Z_ref_tf whenever Omega == 0!)
         to cleanly deconfound the T x T TF block without opening Berkson colliders!
    """
    dev = Gamma.device
    Nh, G = Z_ref.shape
    T = len(tf_idx)
    if len(non_tf_idx) < max(20, T // 2) or Nh <= T + 10:
        return Gamma

    tf_t = torch.tensor(tf_idx, dtype=torch.long, device=dev)
    ntf_t = torch.tensor(non_tf_idx, dtype=torch.long, device=dev)
    Zc = Z_ref - Z_ref.mean(0, keepdim=True)
    Ztf = Zc[:, tf_t]
    Zntf = Zc[:, ntf_t]

    # Standardize Ztf identically to Gamma's predictor scale
    ztf_sd = Ztf.std(0, keepdim=True)
    Ztf_u = torch.where(ztf_sd > 1e-6, Ztf / torch.clamp(ztf_sd, min=1e-6), torch.zeros_like(Ztf))

    U_t, S_t, _ = torch.linalg.svd(Ztf_u, full_matrices=False)
    pos_t = S_t > (1e-6 * S_t[0].clamp(min=1e-8))
    Q_tf = U_t[:, pos_t]
    R_perp = Zntf - Q_tf @ (Q_tf.T @ Zntf)
    r_sd = R_perp.std(0, keepdim=True)
    inv_r_sd = torch.where(r_sd > 1e-6, 1.0 / torch.clamp(r_sd, min=1e-6), torch.zeros_like(r_sd))
    R_iso = R_perp * inv_r_sd

    _, S_r, Vh_r = torch.linalg.svd(R_iso, full_matrices=False)
    n_eff = max(Nh - Q_tf.shape[1], 1)
    S_valid = S_r[: min(n_eff, len(non_tf_idx))]
    k_star, _ = gavish_donoho_rank(S_valid.detach().cpu().numpy(), n_eff, len(non_tf_idx))
    if k_star <= 0 or k_star >= min(n_eff, len(non_tf_idx)) - 1:
        return Gamma

    Lambda_hat = Vh_r[:k_star].T * r_sd.T  # (Gn, k_star)
    lam_norm = torch.clamp(torch.norm(Lambda_hat, dim=0, keepdim=True), min=1e-8)
    Lam_u = Lambda_hat / lam_norm  # (Gn, k_star)

    Gamma_ntf = Gamma[:, ntf_t]
    Omega = tukey_irls_batched(Lam_u, Gamma_ntf, n_huber=8, n_tukey=7)  # (T, k_star)

    W_out = Gamma.clone()
    W_out[:, ntf_t] = Gamma_ntf - Omega @ Lam_u.T

    # Exact collider-free TF -> TF deconfounding via H_exact = Ztf_u @ Omega + H_perp_u
    H_perp_u = (R_iso @ Vh_r[:k_star].T) * lam_norm
    H_exact = Ztf_u @ Omega + H_perp_u
    Uh, Sh, _ = torch.linalg.svd(H_exact, full_matrices=False)
    pos_h = Sh > (1e-5 * Sh[0].clamp(min=1e-8))
    if pos_h.any():
        Qh = Uh[:, pos_h]
        Ztf_clean = Ztf_u - Qh @ (Qh.T @ Ztf_u)
        Xtx_tt, Xty_tt, y2_tt, ne_tt = _suffstats_from_tensors(Ztf_clean, Ztf_clean)
        W_tt, _, _ = gcv_ridge_from_suffstats(Xtx_tt, Xty_tt, y2_tt, ne_tt, tf_indices=np.arange(T))
        W_out[:, tf_t] = W_tt
    return W_out


def _cyclic_nongaussian_core(Z_tf: torch.Tensor, dev: torch.device, seed: int = 42) -> tuple[np.ndarray, float]:
    """Block-Triangular Cyclic Non-Gaussian Equilibrium Flow with convergence-based early stopping."""
    N, T = Z_tf.shape
    if T < 2:
        return np.zeros((T, T), dtype=np.float32), 0.0

    if T > 200:
        var_t = Z_tf.var(dim=0)
        sub_idx = torch.topk(var_t, k=200).indices.sort().values
        W_sub, snr = _cyclic_nongaussian_core(Z_tf[:, sub_idx], dev, seed=seed)
        W_full = np.zeros((T, T), dtype=np.float32)
        si = sub_idx.cpu().numpy()
        W_full[np.ix_(si, si)] = W_sub
        return W_full, snr

    gen = torch.Generator(device=dev).manual_seed(seed)
    W_tt = torch.zeros((T, T), dtype=torch.float32, device=dev, requires_grad=True)
    b_t = torch.zeros(T, dtype=torch.float32, device=dev, requires_grad=True)
    log_scale = torch.zeros(T, dtype=torch.float32, device=dev, requires_grad=True)
    skew = torch.zeros(T, dtype=torch.float32, device=dev, requires_grad=True)
    log_tail = torch.zeros(T, dtype=torch.float32, device=dev, requires_grad=True)
    log_nu = torch.full((T,), 1.5, dtype=torch.float32, device=dev, requires_grad=True)

    eye_T = torch.eye(T, device=dev)
    off_mask = 1.0 - eye_T
    opt = torch.optim.Adam([W_tt, b_t, log_scale, skew, log_tail, log_nu], lr=0.05)
    col_tau2 = torch.ones(T, device=dev)
    edge_lam2 = torch.ones((T, T), device=dev)
    bs = min(N, 512)
    prev_ema = float("inf")
    ema_loss = 0.0

    for step in range(300):
        opt.zero_grad()
        Zb = Z_tf[torch.randint(0, N, (bs,), generator=gen, device=dev)] if N > bs else Z_tf
        W_eff = W_tt * off_mask
        eps = Zb - (Zb @ W_eff + b_t[None, :])

        sc = torch.exp(torch.clamp(log_scale, -4.0, 4.0))
        dl = torch.exp(torch.clamp(log_tail, -1.5, 1.5))
        nu = F.softplus(log_nu) + 2.5
        u = eps / sc
        arg = dl * torch.asinh(u) - skew
        y = torch.sinh(arg)
        log_c = torch.lgamma(0.5 * (nu + 1.0)) - torch.lgamma(0.5 * nu) - 0.5 * torch.log(math.pi * nu)
        log_pt = log_c - 0.5 * (nu + 1.0) * torch.log1p((y * y) / nu)
        abs_a = torch.abs(arg)
        log_cosh = abs_a + F.softplus(-2.0 * abs_a) - math.log(2.0)
        ll = (log_pt + torch.log(dl) + log_cosh - 0.5 * torch.log1p(u * u) - torch.log(sc)).sum(dim=1).mean()

        _, logabsdet = torch.linalg.slogdet(eye_T - W_eff.T)
        log_det = torch.clamp(logabsdet, min=math.log(1e-6))

        prec = 1.0 / torch.clamp(col_tau2[:, None] * edge_lam2, min=1e-5)
        reg = 0.5 * (prec * (W_eff ** 2)).sum() / float(N)

        loss = -(ll + log_det) + reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_([W_tt, b_t, log_scale, skew, log_tail, log_nu], 5.0)
        opt.step()

        lv = float(loss.item())
        ema_loss = lv if step == 0 else 0.85 * ema_loss + 0.15 * lv

        if (step + 1) % 30 == 0:
            with torch.no_grad():
                W2 = W_eff.detach() ** 2
                col_tau2 = torch.clamp(W2.mean(dim=1) + 1.0 / float(N), min=1e-4, max=10.0)
                edge_lam2 = torch.clamp((W2 / col_tau2[:, None]) + 1.0 / float(N), min=1e-4, max=10.0)
            if step >= 89 and abs(prev_ema - ema_loss) / max(abs(prev_ema), 1.0) < 5e-4:
                break
            prev_ema = ema_loss

    with torch.no_grad():
        W_cyc = (W_tt * off_mask).detach()
        eps_f = Z_tf - (Z_tf @ W_cyc + b_t[None, :].detach())
        eps_s = (eps_f - eps_f.mean(0, keepdim=True)) / torch.clamp(eps_f.std(0, keepdim=True), min=1e-6)
        skew2 = (eps_s ** 3).mean(0) ** 2
        ex_kurt = (eps_s ** 4).mean(0) - 3.0
        ng_stat = float(((N / 6.0) * (skew2 + 0.25 * torch.clamp(ex_kurt, min=0.0) ** 2)).median().item())
        _, lad_f = torch.linalg.slogdet(eye_T - W_cyc.T)
        snr = float(ng_stat / (ng_stat + 18.42)) if float(lad_f.item()) > -2.0 else 0.0
    return W_cyc.cpu().numpy().astype(np.float32), snr


def _fit_cv_epistasis_head(
    Z_log_tf: torch.Tensor,
    R1: torch.Tensor,
    W_pert: np.ndarray,
    tf_idx: np.ndarray,
    dev: torch.device,
    seed: int = 42,
) -> dict:
    """Centered, Non-TF-Validated, Leak-Free 2-Fold CV Gavish-Donoho Rank-R* Bilinear Epistasis Head."""
    N, T = Z_log_tf.shape
    G = R1.shape[1]
    out = {"R_epi": 0, "act_t": None, "iu": None, "ju": None, "mu_th": None, "mu_p": None, "proj": None, "C": None, "r2_val": 0.0}
    if T < 2 or N < 60:
        return out
    if T <= 64:
        act_t = torch.arange(T, device=dev)
    else:
        act_t = torch.topk(torch.tensor(np.linalg.norm(W_pert, axis=1), device=dev), k=64).indices
    Ta = len(act_t)
    iu, ju = torch.triu_indices(Ta, Ta, offset=1, device=dev)

    non_tf_idx = np.setdiff1d(np.arange(G), tf_idx)
    eval_cols = torch.tensor(non_tf_idx if len(non_tf_idx) >= 10 else np.arange(G), dtype=torch.long, device=dev)
    R1_eval = R1[:, eval_cols]

    rng = np.random.default_rng(seed + 17)
    perm = rng.permutation(N)
    folds = [
        (torch.tensor(perm[: N // 2], dtype=torch.long, device=dev), torch.tensor(perm[N // 2 :], dtype=torch.long, device=dev)),
        (torch.tensor(perm[N // 2 :], dtype=torch.long, device=dev), torch.tensor(perm[: N // 2], dtype=torch.long, device=dev)),
    ]

    r2_folds = []
    for tr_idx, va_idx in folds:
        th_tr = torch.tanh(Z_log_tf[tr_idx][:, act_t])
        mu_th = th_tr.mean(0, keepdim=True)
        sa_tr = th_tr - mu_th
        sa_va = torch.tanh(Z_log_tf[va_idx][:, act_t]) - mu_th

        P_tr_raw = sa_tr[:, iu] * sa_tr[:, ju]
        mu_p = P_tr_raw.mean(0, keepdim=True)
        P_tr = P_tr_raw - mu_p
        P_va = sa_va[:, iu] * sa_va[:, ju] - mu_p

        R_tr_mu = R1_eval[tr_idx].mean(0, keepdim=True)
        R_tr = R1_eval[tr_idx] - R_tr_mu
        R_va = R1_eval[va_idx] - R_tr_mu

        C_tr_cross = (P_tr.T @ R_tr) / float(len(tr_idx))
        U_tr, S_tr, _ = torch.linalg.svd(C_tr_cross, full_matrices=False)
        r_k, _ = gavish_donoho_rank(S_tr.detach().cpu().numpy(), P_tr.shape[1], R_tr.shape[1])
        r_k = min(r_k, 20)
        if r_k <= 0:
            r2_folds.append(0.0)
            continue
        Z_tr_int = P_tr @ U_tr[:, :r_k]
        Z_va_int = P_va @ U_tr[:, :r_k]
        XtX_tr, XtY_tr, Y2_tr, n_tr = _suffstats_from_tensors(Z_tr_int, R_tr)
        C_tr, _, _ = gcv_ridge_from_suffstats(XtX_tr, XtY_tr, Y2_tr, n_tr)
        pred_va = Z_va_int @ C_tr
        denom_va = max(float((R_va ** 2).sum().item()), 1e-8)
        r2_folds.append(float(1.0 - ((R_va - pred_va) ** 2).sum().item() / denom_va))

    mean_r2_cv = float(np.mean(r2_folds))
    min_r2_cv = float(np.min(r2_folds))
    if min_r2_cv <= 1e-3 or mean_r2_cv <= 2e-3:
        return out

    th_all = torch.tanh(Z_log_tf[:, act_t])
    mu_th_f = th_all.mean(0, keepdim=True)
    sa_all = th_all - mu_th_f
    P_raw = sa_all[:, iu] * sa_all[:, ju]
    mu_p_f = P_raw.mean(0, keepdim=True)
    P_all = P_raw - mu_p_f
    C_cross = (P_all.T @ R1) / float(N)
    U_c, S_c, _ = torch.linalg.svd(C_cross, full_matrices=False)
    R_star, _ = gavish_donoho_rank(S_c.detach().cpu().numpy(), P_all.shape[1], G)
    R_star = min(max(R_star, 1), 20)
    Z_int = P_all @ U_c[:, :R_star]
    XtX_f, XtY_f, Y2_f, n_f = _suffstats_from_tensors(Z_int, R1)
    C_full, _, _ = gcv_ridge_from_suffstats(XtX_f, XtY_f, Y2_f, n_f)
    out.update({
        "R_epi": R_star,
        "act_t": act_t.detach().cpu().numpy(),
        "iu": iu.detach().cpu().numpy(),
        "ju": ju.detach().cpu().numpy(),
        "mu_th": mu_th_f.detach().cpu().numpy().astype(np.float32),
        "mu_p": mu_p_f.detach().cpu().numpy().astype(np.float32),
        "proj": U_c[:, :R_star].detach().cpu().numpy().astype(np.float32),
        "C": C_full.detach().cpu().numpy().astype(np.float32),
        "r2_val": mean_r2_cv,
    })
    return out


def _mask_inactive_weights(W: np.ndarray, active_mask: np.ndarray, tf_idx: np.ndarray) -> np.ndarray:
    W = W.copy()
    tf_active = active_mask[tf_idx]
    W[~tf_active, :] = 0.0
    W[:, ~active_mask] = 0.0
    for pos, g in enumerate(tf_idx):
        if 0 <= g < W.shape[1]:
            W[pos, g] = 0.0
    return W


def _stabilize_sign_js(W_gls: torch.Tensor, W_untr: torch.Tensor, pi_g: torch.Tensor) -> torch.Tensor:
    """
    Dimensionless James-Stein pi_g^2 sign pooling between deconfounded W_gls and
    un-deconfounded collider-free W_untr (zero new constants!):
      - High-R^2 confounded/ODE targets (pi_g^2 ~ 0.9): preserves exact deconfounded W_gls sign!
      - Low-R^2 sparse single-cell targets (pi_g^2 ~ 0.04): prevents Lava sign-flipping!
    """
    wg_n = W_gls / torch.clamp(torch.sqrt((W_gls ** 2).mean(dim=0, keepdim=True)), min=1e-8)
    wu_n = W_untr / torch.clamp(torch.sqrt((W_untr ** 2).mean(dim=0, keepdim=True)), min=1e-8)
    p2 = (pi_g ** 2)[None, :]
    return torch.sign(p2 * wg_n + (1.0 - p2) * wu_n + 1e-12)


def _fit_streaming_large_n(
    X,
    tf_idx: np.ndarray,
    transform: StreamingCanonicalTransform,
    dev: torch.device,
    seed: int,
    compute_fdr: bool,
    fdr_alpha: float,
    prior_weights: Optional[np.ndarray],
    split_labels: Optional[np.ndarray],
    chunk_size: int = 8192,
) -> dict:
    """
    Bounded-memory streaming sufficient-statistics path for N > 32,768 cells:
    - Non-TF Lava GLS for structural GRN + data-driven local weight w_loc = 0.5 * math.sqrt(max(mean_pi, 0.0))
    - EIV-deattenuated PR -> CP10K perturbation elasticities
    - Exact streaming Wang-Zhao-Hastie-Owen CATE-RR (Tukey Biweight IRLS) Mirror e-BH
      using full-N un-deconfounded half-split Gamma_1, Gamma_2 and per-half orthogonal sketches!
    """
    N, G = X.shape
    T = len(tf_idx)
    kappa = transform.kappa_shot
    active_mask = transform.active_mask
    non_tf_mask = np.ones(G, dtype=bool)
    non_tf_mask[tf_idx] = False
    non_tf_idx = np.where(non_tf_mask & active_mask)[0]
    tf_t = torch.tensor(tf_idx, dtype=torch.long, device=dev)
    ntf_t = torch.tensor(non_tf_idx, dtype=torch.long, device=dev)
    tf_act_t = torch.tensor(active_mask[tf_idx], dtype=torch.bool, device=dev)

    rng = np.random.default_rng(seed)
    n_sub = min(N, 16384)
    sub_idx = np.sort(rng.choice(N, size=n_sub, replace=False))

    Z_sub_raw = np.empty((n_sub, G), dtype=np.float32)
    for s0 in range(0, n_sub, chunk_size):
        s1 = min(s0 + chunk_size, n_sub)
        idx_c = sub_idx[s0:s1]
        zp, _ = transform.transform_chunk(X[idx_c], 0, len(idx_c), apply_copula=False)
        Z_sub_raw[s0:s1] = zp

    if kappa < 0.999:
        transform.copula_mapper = StreamingCopulaMapper().fit(Z_sub_raw, active_mask)
        Z_sub_cop = transform.copula_mapper.transform(Z_sub_raw)
        Z_sub_np = (kappa * Z_sub_raw + (1.0 - kappa) * Z_sub_cop).astype(np.float32)
    else:
        Z_sub_np = Z_sub_raw

    Z_sub = torch.tensor(Z_sub_np, dtype=torch.float32, device=dev)
    Z_sub_mean = Z_sub.mean(0, keepdim=True)

    # Non-TF Lava right singular basis V_k on subsample for structural GRN
    V_k = None
    S_k_scaled = None
    shrink = None
    U_sub_k = None
    K_star = 0
    if len(non_tf_idx) >= max(20, T // 2):
        U_sub_k, S_sub, Vh_sub = torch.linalg.svd(Z_sub[:, ntf_t], full_matrices=False)
        K_star, tau_sub = gavish_donoho_rank(S_sub.detach().cpu().numpy(), n_sub, len(non_tf_idx))
        if K_star > 0 and K_star < min(n_sub, len(non_tf_idx)) - 1:
            V_k = Vh_sub[:K_star].T
            shrink = torch.clamp(1.0 - float(tau_sub) / torch.clamp(S_sub[:K_star], min=1e-8), min=0.0, max=0.999)
            S_k_scaled = S_sub[:K_star] * math.sqrt(float(N) / float(n_sub))
            U_sub_k = U_sub_k[:, :K_star]
            Z_sub_gls = apply_spectral_trim(Z_sub, U_sub_k, shrink)
        else:
            K_star = 0
            U_sub_k = None
            Z_sub_gls = Z_sub
    else:
        Z_sub_gls = Z_sub

    Zstf_c = Z_sub_gls[:, tf_t] - Z_sub_gls[:, tf_t].mean(0, keepdim=True)
    Zstf_s = torch.where(tf_act_t[None, :] & (Zstf_c.std(0, keepdim=True) > 1e-6), Zstf_c / torch.clamp(Zstf_c.std(0, keepdim=True), min=1e-6), torch.zeros_like(Zstf_c))
    X_s, Y_s, y2_s, n_s = _suffstats_from_tensors(Zstf_s, Z_sub_gls)
    _, _, pi_sub = james_stein_sbl_from_suffstats(X_s, Y_s, y2_s, n_s, tf_idx, n_iter=0)
    act_t = torch.tensor(active_mask, dtype=torch.bool, device=dev)
    mean_pi = float(pi_sub[act_t].mean().item()) if act_t.any() else 0.0
    n_eff_min = max(int(round((5.0 - 2.0 * mean_pi) * T)), int(round(120.0 - 60.0 * mean_pi)))
    M_star = min(14, max(1, N // n_eff_min))

    Z_sub_c = Z_sub - Z_sub_mean
    act_idx_t = torch.where(act_t)[0]
    Ga_m = int(act_idx_t.numel())
    _, S_m, Vh_m = torch.linalg.svd(Z_sub_c[:, act_idx_t], full_matrices=False)
    d_man, _ = gavish_donoho_rank(S_m.detach().cpu().numpy(), n_sub, Ga_m)
    d_man = max(2, min(d_man, 12, min(n_sub, Ga_m) - 1))
    V_man = torch.zeros((G, d_man), dtype=Z_sub.dtype, device=dev)
    V_man[act_idx_t] = Vh_m[:d_man].T
    coords_sub = Z_sub_c @ V_man
    c_idx = [int(torch.argmax((coords_sub ** 2).sum(1)).item())]
    dists = torch.cdist(coords_sub, coords_sub[c_idx[0] : c_idx[0] + 1]).squeeze(1)
    for _ in range(M_star - 1):
        nxt = int(torch.argmax(dists).item())
        c_idx.append(nxt)
        dists = torch.minimum(dists, torch.cdist(coords_sub, coords_sub[nxt : nxt + 1]).squeeze(1))
    centers = coords_sub[c_idx]
    D2_sub = torch.cdist(coords_sub, centers) ** 2
    target_neff_sub = max(float(n_eff_min), float(n_sub) / max(M_star * 0.75, 1.0))
    bw2_list = []
    for m in range(M_star):
        d2_m = D2_sub[:, m]
        lo = float(torch.quantile(d2_m, 0.01).item()) + 1e-6
        hi = float(torch.quantile(d2_m, 0.95).item()) + 1e-4
        bw2 = 0.5 * (lo + hi)
        for _ in range(10):
            wm = torch.exp(-0.5 * d2_m / max(bw2, 1e-8))
            wm = wm / torch.clamp(wm.sum(), min=1e-12)
            if float(1.0 / torch.clamp((wm ** 2).sum(), min=1e-12).item()) < target_neff_sub:
                lo = bw2
            else:
                hi = bw2
            bw2 = 0.5 * (lo + hi)
        bw2_list.append(max(bw2, 1e-6))
    bw2_t = torch.tensor(bw2_list, dtype=torch.float32, device=dev)
    del Z_sub_gls, Z_sub_c, coords_sub, D2_sub, Zstf_c, Zstf_s

    is_h1_all = None
    if compute_fdr:
        if split_labels is not None:
            uniq = np.unique(split_labels)
            h1_set = set(uniq[::2])
            is_h1_all = np.array([lbl in h1_set for lbl in split_labels], dtype=bool)
        else:
            is_h1_all = np.zeros(N, dtype=bool)
            is_h1_all[rng.permutation(N)[: N // 2]] = True

    # Pass 1 (if K_star > 0): accumulate U_k^T Z for structural Lava GLS
    UtZ_f = None
    if K_star > 0:
        UtZ = torch.zeros((K_star, G), dtype=torch.float64, device=dev)
        for s0 in range(0, N, chunk_size):
            s1 = min(s0 + chunk_size, N)
            Zb = transform.transform_chunk_torch(X, s0, s1, dev, apply_copula=True, return_pr=False)
            Ub = (Zb[:, ntf_t] @ V_k) / torch.clamp(S_k_scaled[None, :], min=1e-8)
            UtZ += Ub.double().T @ Zb.double()
            del Zb, Ub
        UtZ_f = shrink[:, None] * UtZ.float()

    # Pass 2: Single streaming accumulation of global GLS, local GLS, un-deconfounded Z (for sign + CATE-RR FDR!), and PR->CP10K perturbation!
    XtX_g = torch.zeros((T, T), dtype=torch.float64, device=dev)
    XtY_g = torch.zeros((T, G), dtype=torch.float64, device=dev)
    Y2_g = torch.zeros((G,), dtype=torch.float64, device=dev)
    sum_X = torch.zeros((T,), dtype=torch.float64, device=dev)
    sum_Y = torch.zeros((G,), dtype=torch.float64, device=dev)

    XtX_u = torch.zeros((T, T), dtype=torch.float64, device=dev)
    XtY_u = torch.zeros((T, G), dtype=torch.float64, device=dev)
    Y2_u = torch.zeros((G,), dtype=torch.float64, device=dev)
    sum_Xu = torch.zeros((T,), dtype=torch.float64, device=dev)
    sum_Yu = torch.zeros((G,), dtype=torch.float64, device=dev)

    XtX_loc = torch.zeros((M_star, T, T), dtype=torch.float64, device=dev)
    XtY_loc = torch.zeros((M_star, T, G), dtype=torch.float64, device=dev)
    Y2_loc = torch.zeros((M_star, G), dtype=torch.float64, device=dev)
    sum_X_loc = torch.zeros((M_star, T), dtype=torch.float64, device=dev)
    sum_Y_loc = torch.zeros((M_star, G), dtype=torch.float64, device=dev)
    w_sum = torch.zeros((M_star,), dtype=torch.float64, device=dev)
    w2_sum = torch.zeros((M_star,), dtype=torch.float64, device=dev)

    XtX_pr = torch.zeros((T, T), dtype=torch.float64, device=dev)
    XtY_pr2cp = torch.zeros((T, G), dtype=torch.float64, device=dev)
    Y2_cp = torch.zeros((G,), dtype=torch.float64, device=dev)
    conv_num = torch.zeros((T,), dtype=torch.float64, device=dev)

    if compute_fdr:
        XtX_h1 = torch.zeros((T, T), dtype=torch.float64, device=dev)
        XtY_h1 = torch.zeros((T, G), dtype=torch.float64, device=dev)
        Y2_h1 = torch.zeros((G,), dtype=torch.float64, device=dev)
        sum_X_h1 = torch.zeros((T,), dtype=torch.float64, device=dev)
        sum_Y_h1 = torch.zeros((G,), dtype=torch.float64, device=dev)

        XtX_h2 = torch.zeros((T, T), dtype=torch.float64, device=dev)
        XtY_h2 = torch.zeros((T, G), dtype=torch.float64, device=dev)
        Y2_h2 = torch.zeros((G,), dtype=torch.float64, device=dev)
        sum_X_h2 = torch.zeros((T,), dtype=torch.float64, device=dev)
        sum_Y_h2 = torch.zeros((G,), dtype=torch.float64, device=dev)
        n_h1, n_h2 = 0, 0

    for s0 in range(0, N, chunk_size):
        s1 = min(s0 + chunk_size, N)
        Zb, Zcpb, Zprb_tf = transform.transform_chunk_torch(X, s0, s1, dev, apply_copula=True, return_pr=True, tf_t=tf_t)

        # Accumulate EIV-deattenuated PR -> CP10K perturbation stats first and free Zcpb/Zprb_tf immediately!
        Zpr_tf = Zprb_tf.double(); Zcp_64 = Zcpb.double()
        XtX_pr += Zpr_tf.T @ Zpr_tf; XtY_pr2cp += Zpr_tf.T @ Zcp_64; Y2_cp += (Zcp_64 ** 2).sum(dim=0)
        conv_num += (Zpr_tf * Zcp_64[:, tf_t]).sum(dim=0)
        del Zcpb, Zprb_tf, Zpr_tf, Zcp_64

        if K_star > 0:
            Ub = (Zb[:, ntf_t] @ V_k) / torch.clamp(S_k_scaled[None, :], min=1e-8)
            Z_gls_b = Zb - Ub @ UtZ_f
            del Ub
        else:
            Z_gls_b = Zb

        P64 = Z_gls_b[:, tf_t].double()
        Y64 = Z_gls_b.double()
        XtX_g += P64.T @ P64; XtY_g += P64.T @ Y64; Y2_g += (Y64 ** 2).sum(dim=0)
        sum_X += P64.sum(dim=0); sum_Y += Y64.sum(dim=0)

        Pu64 = Zb[:, tf_t].double(); Yu64 = Zb.double()
        XtX_u += Pu64.T @ Pu64; XtY_u += Pu64.T @ Yu64; Y2_u += (Yu64 ** 2).sum(dim=0)
        sum_Xu += Pu64.sum(dim=0); sum_Yu += Yu64.sum(dim=0)

        coords_b = (Zb - Z_sub_mean) @ V_man
        D2_b = torch.cdist(coords_b, centers) ** 2
        W_b = torch.exp(-0.5 * D2_b / bw2_t[None, :]).double()
        w_sum += W_b.sum(dim=0); w2_sum += (W_b ** 2).sum(dim=0)
        for m in range(M_star):
            wm = W_b[:, m]
            P_w = P64 * wm[:, None]
            XtX_loc[m] += P_w.T @ P64; XtY_loc[m] += P_w.T @ Y64
            Y2_loc[m] += (wm[:, None] * (Y64 ** 2)).sum(dim=0)
            sum_X_loc[m] += (wm[:, None] * P64).sum(dim=0)
            sum_Y_loc[m] += (wm[:, None] * Y64).sum(dim=0)

        # Accumulate UN-DECONFOUNDED split-half stats for exact CATE-RR (ZERO descendant collider!)
        if compute_fdr:
            m1 = torch.tensor(is_h1_all[s0:s1], dtype=torch.bool, device=dev)
            m2 = ~m1
            if m1.any():
                P1, Y1 = Pu64[m1], Yu64[m1]
                XtX_h1 += P1.T @ P1; XtY_h1 += P1.T @ Y1; Y2_h1 += (Y1 ** 2).sum(dim=0)
                sum_X_h1 += P1.sum(dim=0); sum_Y_h1 += Y1.sum(dim=0)
                n_h1 += int(m1.sum().item())
            if m2.any():
                P2, Y2 = Pu64[m2], Yu64[m2]
                XtX_h2 += P2.T @ P2; XtY_h2 += P2.T @ Y2; Y2_h2 += (Y2 ** 2).sum(dim=0)
                sum_X_h2 += P2.sum(dim=0); sum_Y_h2 += Y2.sum(dim=0)
                n_h2 += int(m2.sum().item())

    mu_X = sum_X / float(N); mu_Y = sum_Y / float(N)
    XtX_c = XtX_g - float(N) * torch.outer(mu_X, mu_X)
    XtY_c = XtY_g - float(N) * torch.outer(mu_X, mu_Y)
    Y2_c = torch.clamp(Y2_g - float(N) * (mu_Y ** 2), min=0.0)
    sd_X = torch.sqrt(torch.clamp(torch.diagonal(XtX_c) / float(N), min=1e-12))
    inv_sd = torch.where(tf_act_t, 1.0 / sd_X, torch.zeros_like(sd_X))
    W_glob, _, pi_glob = james_stein_sbl_from_suffstats((XtX_c * (inv_sd[:, None] * inv_sd[None, :])).float(), (XtY_c * inv_sd[:, None]).float(), Y2_c.float(), float(N), tf_idx, n_iter=2)

    # Un-deconfounded global W_untr for James-Stein pi_g^2 sign stabilization
    mu_Xu = sum_Xu / float(N); mu_Yu = sum_Yu / float(N)
    XtX_uc = XtX_u - float(N) * torch.outer(mu_Xu, mu_Xu)
    XtY_uc = XtY_u - float(N) * torch.outer(mu_Xu, mu_Yu)
    Y2_uc = torch.clamp(Y2_u - float(N) * (mu_Yu ** 2), min=0.0)
    sd_Xu = torch.sqrt(torch.clamp(torch.diagonal(XtX_uc) / float(N), min=1e-12))
    inv_sdu = torch.where(tf_act_t, 1.0 / sd_Xu, torch.zeros_like(sd_Xu))
    W_untr, _, _ = gcv_ridge_from_suffstats((XtX_uc * (inv_sdu[:, None] * inv_sdu[None, :])).float(), (XtY_uc * inv_sdu[:, None]).float(), Y2_uc.float(), float(N), tf_indices=tf_idx)

    acc_sq = torch.zeros_like(W_glob)
    W_local_list = []
    for m in range(M_star):
        ws = float(max(w_sum[m].item(), 1e-12)); w2s = float(max(w2_sum[m].item(), 1e-12))
        n_eff_m = (ws * ws) / w2s; scale_m = n_eff_m / ws
        mu_Xm = sum_X_loc[m] / ws; mu_Ym = sum_Y_loc[m] / ws
        XtX_mc = (XtX_loc[m] - ws * torch.outer(mu_Xm, mu_Xm)) * scale_m
        XtY_mc = (XtY_loc[m] - ws * torch.outer(mu_Xm, mu_Ym)) * scale_m
        Y2_mc = torch.clamp((Y2_loc[m] - ws * (mu_Ym ** 2)) * scale_m, min=0.0)
        Wm, _, _ = james_stein_sbl_from_suffstats((XtX_mc * (inv_sd[:, None] * inv_sd[None, :])).float(), (XtY_mc * inv_sd[:, None]).float(), Y2_mc.float(), n_eff_m, tf_idx, n_iter=2)
        W_local_list.append(_mask_inactive_weights(Wm.detach().cpu().numpy().astype(np.float32), active_mask, tf_idx))
        acc_sq += Wm ** 2

    # Data-driven local Jacobian weight w_loc = 0.5 * math.sqrt(max(mean_pi, 0.0)) (replaces hardcoded 0.5/0.5!)
    w_loc = 0.5 * math.sqrt(max(float(pi_glob[act_t].mean().item()) if act_t.any() else 0.0, 0.0))
    W_rms = torch.sqrt((1.0 - w_loc) * (W_glob ** 2) + w_loc * (acc_sq / float(M_star)))
    W_sgn = _stabilize_sign_js(W_glob, W_untr, pi_glob)
    W_struct = (W_sgn * W_rms).detach().cpu().numpy().astype(np.float64)

    # Cyclic non-Gaussian core on subsample
    Z_sub_raw_tf = torch.tensor(Z_sub_raw[:, tf_idx], dtype=torch.float32, device=dev)
    sd_sub_tf = Z_sub_raw_tf.std(0, keepdim=True)
    Z_sub_raw_tf_s = torch.where(tf_act_t[None, :] & (sd_sub_tf > 1e-6), (Z_sub_raw_tf - Z_sub_raw_tf.mean(0, keepdim=True)) / torch.clamp(sd_sub_tf, min=1e-6), torch.zeros_like(Z_sub_raw_tf))
    act_tf_vals = Z_sub_raw_tf_s[:, tf_act_t]
    cyc_snr = 0.0
    if act_tf_vals.shape[1] >= 2:
        sk = (act_tf_vals ** 3).mean(0); ku = torch.clamp((act_tf_vals ** 4).mean(0), min=1.0)
        bc_med = float(torch.median((sk ** 2 + 1.0) / ku).item()); ku_med = float(torch.median(ku).item())
        if bc_med <= (5.0 / 9.0) and ku_med > 3.3:
            Z_cyc_in = apply_spectral_trim(Z_sub_raw_tf_s, U_sub_k, shrink) if (K_star > 0) else Z_sub_raw_tf_s
            W_cyc, cyc_snr = _cyclic_nongaussian_core(Z_cyc_in, dev, seed=seed)
            if cyc_snr > 0.2:
                tt = W_struct[:, tf_idx].copy()
                rms_tt = max(float(np.sqrt(np.mean(tt ** 2))), 1e-8)
                rms_c = max(float(np.sqrt(np.mean(W_cyc ** 2))), 1e-8)
                Wc = (W_cyc / rms_c) * rms_tt
                cyc_dir = np.tanh((np.abs(Wc) - np.abs(Wc.T)) / max(rms_tt, 1e-6))
                tt_o = tt * (1.0 + 0.30 * cyc_snr * cyc_dir)
                neg_fb = (Wc * Wc.T) < 0
                a_nf = 0.45 * cyc_snr
                tt_f = np.where(neg_fb, (1.0 - a_nf) * tt_o + a_nf * Wc, tt_o)
                np.fill_diagonal(tt_f, 0.0)
                W_struct[:, tf_idx] = tt_f

    if prior_weights is not None:
        pw = np.maximum(np.asarray(prior_weights, dtype=np.float64), 0.0)
        pw_norm = (1.0 + pw) / np.maximum(np.mean(1.0 + pw, axis=0, keepdims=True), 1e-8)
        W_struct = W_struct * pw_norm

    W_struct = _mask_inactive_weights(W_struct, active_mask, tf_idx)

    # EIV-deattenuated PR -> CP10K perturbation model
    W_p2c, _, _ = gcv_ridge_from_suffstats(XtX_pr.float(), XtY_pr2cp.float(), Y2_cp.float(), float(N), tf_indices=tf_idx)
    conv_pc = torch.clamp((conv_num / float(N)).float(), min=0.25) if kappa > 0.5 else torch.ones(T, device=dev)
    W_pert = _mask_inactive_weights((W_p2c * conv_pc[:, None]).detach().cpu().numpy().astype(np.float32), active_mask, tf_idx)

    # Exact Streaming CATE-RR (Tukey Biweight IRLS) Mirror e-BH!
    fdr_out = None
    if compute_fdr and n_h1 >= 20 and n_h2 >= 20:
        mu_X1 = sum_X_h1 / float(n_h1); mu_Y1 = sum_Y_h1 / float(n_h1)
        XtX_1c = XtX_h1 - float(n_h1) * torch.outer(mu_X1, mu_X1)
        XtY_1c = XtY_h1 - float(n_h1) * torch.outer(mu_X1, mu_Y1)
        Y2_1c = torch.clamp(Y2_h1 - float(n_h1) * (mu_Y1 ** 2), min=0.0)
        sd1 = torch.sqrt(torch.clamp(torch.diagonal(XtX_1c) / float(n_h1), min=1e-12))
        isd1 = torch.where(tf_act_t, 1.0 / sd1, torch.zeros_like(sd1))
        G1, _, _ = gcv_ridge_from_suffstats((XtX_1c * (isd1[:, None] * isd1[None, :])).float(), (XtY_1c * isd1[:, None]).float(), Y2_1c.float(), float(n_h1), tf_indices=tf_idx)

        mu_X2 = sum_X_h2 / float(n_h2); mu_Y2 = sum_Y_h2 / float(n_h2)
        XtX_2c = XtX_h2 - float(n_h2) * torch.outer(mu_X2, mu_X2)
        XtY_2c = XtY_h2 - float(n_h2) * torch.outer(mu_X2, mu_Y2)
        Y2_2c = torch.clamp(Y2_h2 - float(n_h2) * (mu_Y2 ** 2), min=0.0)
        sd2 = torch.sqrt(torch.clamp(torch.diagonal(XtX_2c) / float(n_h2), min=1e-12))
        isd2 = torch.where(tf_act_t, 1.0 / sd2, torch.zeros_like(sd2))
        G2, _, _ = gcv_ridge_from_suffstats((XtX_2c * (isd2[:, None] * isd2[None, :])).float(), (XtY_2c * isd2[:, None]).float(), Y2_2c.float(), float(n_h2), tf_indices=tf_idx)

        # Per-half orthogonal residual sketches from Z_sub (disjoint half-1 vs half-2 cells!)
        sub_h1_mask = is_h1_all[sub_idx]
        Z_sub_1 = Z_sub[torch.tensor(sub_h1_mask, dtype=torch.bool, device=dev)]
        Z_sub_2 = Z_sub[torch.tensor(~sub_h1_mask, dtype=torch.bool, device=dev)]
        W1 = _cate_rr_deconfound_gamma(G1, Z_sub_1, tf_idx, non_tf_idx) if Z_sub_1.shape[0] > T + 10 else G1
        W2 = _cate_rr_deconfound_gamma(G2, Z_sub_2, tf_idx, non_tf_idx) if Z_sub_2.shape[0] > T + 10 else G2

        W1_np = _mask_inactive_weights(W1.cpu().numpy(), active_mask, tf_idx)
        W2_np = _mask_inactive_weights(W2.cpu().numpy(), active_mask, tf_idx)
        fdr_out = mirror_fdr_ebh(W1_np, W2_np, tf_idx, prior_weights=prior_weights, alpha=fdr_alpha)

    Z_sub_raw_t = torch.tensor(Z_sub_raw, dtype=torch.float32, device=dev)
    Xtx_s, Xty_s, y2_s, ns_ = _suffstats_from_tensors(Z_sub_raw_t[:, tf_t], Z_sub_raw_t)
    W_s_r, _, _ = gcv_ridge_from_suffstats(Xtx_s, Xty_s, y2_s, ns_, tf_indices=tf_idx)
    R1_sub = Z_sub_raw_t - Z_sub_raw_t[:, tf_t] @ W_s_r
    epi_info = _fit_cv_epistasis_head(Z_sub_raw_t[:, tf_t], R1_sub, W_pert, tf_idx, dev, seed=seed)

    return {
        "W": W_struct.astype(np.float32),
        "W_pert": W_pert,
        "W_local": W_local_list,
        "manifold_basis": V_man.detach().cpu().numpy().astype(np.float32),
        "manifold_centers": centers.detach().cpu().numpy().astype(np.float32),
        "manifold_bw2": bw2_t.detach().cpu().numpy().astype(np.float32),
        "Z_log_cloud": Z_sub_raw[: min(n_sub, 512)].copy(),
        "sd_log": transform.std_log.astype(np.float32),
        "active_mask": active_mask.copy(),
        "K_conf": K_star,
        "M_states": M_star,
        "kappa_shot": kappa,
        "rho_lib": round(transform.rho_lib, 4),
        "cyc_snr": round(cyc_snr, 3),
        "epi_info": epi_info,
        "fdr": fdr_out,
    }


def fit_nomos_core(
    X,
    tf_indices: np.ndarray,
    pseudotime: Optional[np.ndarray] = None,
    prior_weights: Optional[np.ndarray] = None,
    split_labels: Optional[np.ndarray] = None,
    compute_fdr: bool = True,
    fdr_alpha: float = 0.05,
    device: str = "auto",
    seed: int = 42,
    chunk_size: int = 8192,
) -> dict:
    """Fit unified nomos v1.2.0 causal GRN model on dense or sparse array X (N x G)."""
    t0 = time.perf_counter()
    X = ensure_sliceable(X)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)

    N, G = X.shape
    tf_idx = np.asarray(tf_indices, dtype=int)
    T = len(tf_idx)
    if pseudotime is not None and len(pseudotime) != N:
        raise ValueError(f"pseudotime length ({len(pseudotime)}) does not match number of cells ({N}).")
    if split_labels is not None and len(split_labels) != N:
        raise ValueError(f"split_key length ({len(split_labels)}) does not match number of cells ({N}).")

    transform = StreamingCanonicalTransform(chunk_size=chunk_size, seed=seed).fit(X, tf_indices=tf_idx, device=dev)
    kappa = transform.kappa_shot
    active_mask = transform.active_mask

    if N > 32768 and pseudotime is None:
        out = _fit_streaming_large_n(
            X, tf_idx, transform, dev, seed, compute_fdr, fdr_alpha, prior_weights, split_labels, chunk_size=chunk_size
        )
        out["time_s"] = time.perf_counter() - t0
        out["transform"] = transform
        return out

    # In-memory exact path
    Z_raw_np, Z_cp_np, Z_pr_np = transform.transform_chunk(X, 0, N, apply_copula=False, return_pr=True)
    if kappa < 0.999:
        transform.copula_mapper = StreamingCopulaMapper().fit(Z_raw_np, active_mask)
        Z_cop_np = copula_normal_score(Z_raw_np, active_mask=active_mask)
        Z_canon_np = (kappa * Z_raw_np + (1.0 - kappa) * Z_cop_np).astype(np.float32)
    else:
        Z_canon_np = Z_raw_np

    non_tf_mask = np.ones(G, dtype=bool)
    non_tf_mask[tf_idx] = False
    non_tf_idx = np.where(non_tf_mask & active_mask)[0]

    Z = torch.tensor(Z_canon_np, dtype=torch.float32, device=dev)
    tf_t = torch.tensor(tf_idx, dtype=torch.long, device=dev)
    tf_act_t = torch.tensor(active_mask[tf_idx], dtype=torch.bool, device=dev)

    # 1. Non-TF-Anchored Soft Lava Spectral Whitening (for structural GRN)
    U_k, shrink, K_star = None, None, 0
    if len(non_tf_idx) >= max(20, T // 2):
        ntf_t = torch.tensor(non_tf_idx, dtype=torch.long, device=dev)
        U_k, shrink, K_star = lava_spectral_trim_operator(Z[:, ntf_t])
        Z_gls = apply_spectral_trim(Z, U_k, shrink)
    else:
        Z_gls = Z

    Z_tf_c = Z_gls[:, tf_t] - Z_gls[:, tf_t].mean(0, keepdim=True)
    Z_tf_sd = Z_tf_c.std(0, keepdim=True)
    Phi_tf = torch.where(tf_act_t[None, :] & (Z_tf_sd > 1e-6), Z_tf_c / torch.clamp(Z_tf_sd, min=1e-6), torch.zeros_like(Z_tf_c))

    # 2. Global + Multi-Scale Local Cell-State Jacobians via Batched Leave-Self-Out GCV + Smooth James-Stein SBL-ARD
    XtX_g, XtY_g, Y2_g, n_g = _suffstats_from_tensors(Phi_tf, Z_gls)
    W_glob, r2_glob, pi_glob = james_stein_sbl_from_suffstats(XtX_g, XtY_g, Y2_g, n_g, tf_idx, n_iter=2)
    act_t = torch.tensor(active_mask, dtype=torch.bool, device=dev)
    mean_pi = float(pi_glob[act_t].mean().item()) if act_t.any() else 0.0
    n_eff_min = max(int(round((5.0 - 2.0 * mean_pi) * T)), int(round(120.0 - 60.0 * mean_pi)))
    M_star = min(14, max(1, N // n_eff_min))

    # Un-deconfounded collider-free W_untr for James-Stein pi_g^2 sign stabilization
    XtX_u, XtY_u, Y2_u, n_u = _suffstats_from_tensors(Z[:, tf_t], Z)
    W_untr, _, _ = gcv_ridge_from_suffstats(XtX_u, XtY_u, Y2_u, n_u, tf_indices=tf_idx)

    W_local_list = []
    V_man_np, centers_np, bw2_np = None, None, None
    if M_star >= 2:
        Zc = Z - Z.mean(0, keepdim=True)
        act_idx_t = torch.where(act_t)[0]
        Ga_m = int(act_idx_t.numel())
        _, S_m, Vh_m = torch.linalg.svd(Zc[:, act_idx_t], full_matrices=False)
        d_man, _ = gavish_donoho_rank(S_m.detach().cpu().numpy(), N, Ga_m)
        d_man = max(2, min(d_man, 12, min(N, Ga_m) - 1))
        V_man = torch.zeros((G, d_man), dtype=Z.dtype, device=dev)
        V_man[act_idx_t] = Vh_m[:d_man].T
        coords = Zc @ V_man
        c_idx = [int(torch.argmax((coords ** 2).sum(1)).item())]
        dists = torch.cdist(coords, coords[c_idx[0] : c_idx[0] + 1]).squeeze(1)
        for _ in range(M_star - 1):
            nxt = int(torch.argmax(dists).item())
            c_idx.append(nxt)
            dists = torch.minimum(dists, torch.cdist(coords, coords[nxt : nxt + 1]).squeeze(1))
        centers = coords[c_idx]
        D2 = torch.cdist(coords, centers) ** 2
        target_neff = max(float(n_eff_min), float(N) / max(M_star * 0.75, 1.0))
        acc_sq = torch.zeros_like(W_glob)
        bw2_list = []
        for m in range(M_star):
            d2_m = D2[:, m]
            lo = float(torch.quantile(d2_m, 0.01).item()) + 1e-6
            hi = float(torch.quantile(d2_m, 0.95).item()) + 1e-4
            bw2 = 0.5 * (lo + hi)
            for _ in range(10):
                wm = torch.exp(-0.5 * d2_m / max(bw2, 1e-8))
                wm = wm / torch.clamp(wm.sum(), min=1e-12)
                if float(1.0 / torch.clamp((wm ** 2).sum(), min=1e-12).item()) < target_neff:
                    lo = bw2
                else:
                    hi = bw2
                bw2 = 0.5 * (lo + hi)
            bw2_list.append(max(bw2, 1e-6))
            wm = torch.exp(-0.5 * d2_m / max(bw2, 1e-8))
            wm = wm / torch.clamp(wm.sum(), min=1e-12)
            XtX_m, XtY_m, Y2_m, n_m = _suffstats_from_tensors(Phi_tf, Z_gls, weights=wm)
            Wm, _, _ = james_stein_sbl_from_suffstats(XtX_m, XtY_m, Y2_m, n_m, tf_idx, n_iter=2)
            W_local_list.append(_mask_inactive_weights(Wm.detach().cpu().numpy().astype(np.float32), active_mask, tf_idx))
            acc_sq += Wm ** 2
        # Data-driven local Jacobian weight w_loc = 0.5 * math.sqrt(max(mean_pi, 0.0)) (eliminates hardcoded 0.5/0.5!)
        w_loc = 0.5 * math.sqrt(max(mean_pi, 0.0))
        W_rms = torch.sqrt((1.0 - w_loc) * (W_glob ** 2) + w_loc * (acc_sq / float(M_star)))
        W_sgn = _stabilize_sign_js(W_glob, W_untr, pi_glob)
        W_struct = (W_sgn * W_rms).detach().cpu().numpy().astype(np.float64)
        V_man_np = V_man.detach().cpu().numpy().astype(np.float32)
        centers_np = centers.detach().cpu().numpy().astype(np.float32)
        bw2_np = np.asarray(bw2_list, dtype=np.float32)
    else:
        W_sgn = _stabilize_sign_js(W_glob, W_untr, pi_glob)
        W_struct = (W_sgn * torch.abs(W_glob)).detach().cpu().numpy().astype(np.float64)
        W_local_list = [_mask_inactive_weights(W_struct.astype(np.float32), active_mask, tf_idx)]

    # 3. Sarle (5/9) Bimodality-Gated Self-Stopping Cyclic Non-Gaussian Flow
    Z_raw_tf = torch.tensor(Z_raw_np[:, tf_idx], dtype=torch.float32, device=dev)
    sd_rtf = Z_raw_tf.std(0, keepdim=True)
    Z_raw_tf_s = torch.where(
        tf_act_t[None, :] & (sd_rtf > 1e-6),
        (Z_raw_tf - Z_raw_tf.mean(0, keepdim=True)) / torch.clamp(sd_rtf, min=1e-6),
        torch.zeros_like(Z_raw_tf),
    )
    act_tf_vals = Z_raw_tf_s[:, tf_act_t]
    cyc_snr = 0.0
    if act_tf_vals.shape[1] >= 2:
        sk = (act_tf_vals ** 3).mean(0)
        ku = torch.clamp((act_tf_vals ** 4).mean(0), min=1.0)
        bc_med = float(torch.median((sk ** 2 + 1.0) / ku).item())
        ku_med = float(torch.median(ku).item())
        if bc_med <= (5.0 / 9.0) and ku_med > 3.3:
            Z_cyc_in = apply_spectral_trim(Z_raw_tf_s, U_k, shrink) if (U_k is not None) else Z_raw_tf_s
            W_cyc, cyc_snr = _cyclic_nongaussian_core(Z_cyc_in, dev, seed=seed)
            if cyc_snr > 0.2:
                tt = W_struct[:, tf_idx].copy()
                rms_tt = max(float(np.sqrt(np.mean(tt ** 2))), 1e-8)
                rms_c = max(float(np.sqrt(np.mean(W_cyc ** 2))), 1e-8)
                Wc = (W_cyc / rms_c) * rms_tt
                cyc_dir = np.tanh((np.abs(Wc) - np.abs(Wc.T)) / max(rms_tt, 1e-6))
                tt_o = tt * (1.0 + 0.30 * cyc_snr * cyc_dir)
                neg_fb = (Wc * Wc.T) < 0
                a_nf = 0.45 * cyc_snr
                tt_f = np.where(neg_fb, (1.0 - a_nf) * tt_o + a_nf * Wc, tt_o)
                np.fill_diagonal(tt_f, 0.0)
                W_struct[:, tf_idx] = tt_f

    # 4. Optional Multi-Window Distributional Weak-Form Trajectory Flux
    if pseudotime is not None:
        pt_raw = np.asarray(pseudotime, dtype=np.float64)
        valid = np.isfinite(pt_raw)
        if valid.sum() >= max(40, 2 * T) and float(np.std(pt_raw[valid])) > 1e-6:
            pt_v = pt_raw[valid]
            Z_v = Z_gls[torch.tensor(valid, device=dev)]
            Phi_v = Phi_tf[torch.tensor(valid, device=dev)]
            Nv = Z_v.shape[0]
            order = torch.argsort(torch.tensor(pt_v, dtype=torch.float32, device=dev))
            Z_ord = Z_v[order]
            Phi_ord = Phi_v[order]
            pt_ord = np.sort(pt_v)
            n_win = max(6, min(16, int(round(math.sqrt(Nv) / 2.0))))
            splits = torch.chunk(torch.arange(Nv, device=dev), n_win)
            mu_w = torch.stack([Z_ord[s].mean(0) for s in splits], dim=0)
            sd_w = torch.stack([Z_ord[s].std(0) for s in splits], dim=0)
            phi_w = torch.stack([Phi_ord[s].mean(0) for s in splits], dim=0)
            t_w = np.array([pt_ord[s.cpu().numpy()].mean() for s in splits])
            dt_w = torch.tensor(np.maximum(np.diff(t_w), 1e-3), dtype=torch.float32, device=dev)[:, None]
            dmu = (mu_w[1:] - mu_w[:-1]) / dt_w
            dsd = (sd_w[1:] - sd_w[:-1]) / dt_w
            phi_mid = 0.5 * (phi_w[:-1] + phi_w[1:])
            phi_mid_n = (phi_mid - phi_mid.mean(0, keepdim=True)) / torch.clamp(phi_mid.std(0, keepdim=True), min=1e-4)
            dmu_n = (dmu - dmu.mean(0, keepdim=True)) / torch.clamp(dmu.std(0, keepdim=True), min=1e-4)
            XtX_o, XtY_o, Y2_o, n_o = _suffstats_from_tensors(phi_mid_n, dmu_n)
            W_ode, _, _ = gcv_ridge_from_suffstats(XtX_o, XtY_o, Y2_o, n_o, tf_indices=tf_idx)

            d_dist = torch.abs(dmu) + torch.abs(dsd)
            d_lx = d_dist[:-1, tf_t]
            d_ly = d_dist[1:, :]
            d_lx = (d_lx - d_lx.mean(0, keepdim=True)) / torch.clamp(d_lx.std(0, keepdim=True), min=1e-4)
            d_ly = (d_ly - d_ly.mean(0, keepdim=True)) / torch.clamp(d_ly.std(0, keepdim=True), min=1e-4)
            XtX_gr, XtY_gr, Y2_gr, n_gr = _suffstats_from_tensors(d_lx, d_ly)
            W_grang, _, _ = gcv_ridge_from_suffstats(XtX_gr, XtY_gr, Y2_gr, n_gr, tf_indices=tf_idx)

            mu_mid = 0.5 * (mu_w[:-1] + mu_w[1:])
            mu_mid_n = (mu_mid - mu_mid.mean(0, keepdim=True)) / torch.clamp(mu_mid.std(0, keepdim=True), min=1e-4)
            C_lead = (((phi_mid_n.T @ dmu_n) - (dmu_n[:, tf_t].T @ mu_mid_n)) / float(n_win - 1)).cpu().numpy()
            W_ode_np = W_ode.cpu().numpy()
            W_gr_np = np.abs(W_grang.cpu().numpy()) * np.sign(W_struct + 1e-12)
            r_s = max(float(np.sqrt(np.mean(W_struct ** 2))), 1e-8)
            r_o = max(float(np.sqrt(np.mean(W_ode_np ** 2))), 1e-8)
            r_g = max(float(np.sqrt(np.mean(W_gr_np ** 2))), 1e-8)
            w_ode = 0.30 * mean_pi
            w_gr = 0.30 * (1.0 - mean_pi) + 0.05
            W_struct = (
                (1.0 - w_ode - w_gr) * W_struct
                + w_ode * (W_ode_np / r_o) * r_s
                + w_gr * (W_gr_np / r_g) * r_s
            ) * (1.0 + 0.35 * np.tanh(C_lead * 2.5))

    # 5. Optional Soft Prior Fusion
    if prior_weights is not None:
        pw = np.maximum(np.asarray(prior_weights, dtype=np.float64), 0.0)
        pw_norm = (1.0 + pw) / np.maximum(np.mean(1.0 + pw, axis=0, keepdims=True), 1e-8)
        W_struct = W_struct * pw_norm

    W_struct = _mask_inactive_weights(W_struct, active_mask, tf_idx)

    # 6. EIV-Deattenuated PR -> CP10K Perturbation Model + Centered Non-TF Leak-Free 2-Fold CV Epistasis
    Z_cp_t = torch.tensor(Z_cp_np, dtype=torch.float32, device=dev)
    Z_pr_t = torch.tensor(Z_pr_np, dtype=torch.float32, device=dev)
    XtX_p, XtY_p, Y2_p, n_p = _suffstats_from_tensors(Z_pr_t[:, tf_t], Z_cp_t)
    W_p2c, _, _ = gcv_ridge_from_suffstats(XtX_p, XtY_p, Y2_p, n_p, tf_indices=tf_idx)
    conv_pc = torch.clamp((Z_pr_t[:, tf_t] * Z_cp_t[:, tf_t]).mean(dim=0), min=0.25) if kappa > 0.5 else torch.ones(T, device=dev)
    W_pert = _mask_inactive_weights((W_p2c * conv_pc[:, None]).detach().cpu().numpy().astype(np.float32), active_mask, tf_idx)

    # Epistasis CV strictly on collider-free Z_raw (never CP10K with full lib -> 0 compositional epistasis on shuffled Norman!)
    Z_raw_t = torch.tensor(Z_raw_np, dtype=torch.float32, device=dev)
    XtX_r, XtY_r, Y2_r, n_r = _suffstats_from_tensors(Z_raw_t[:, tf_t], Z_raw_t)
    W_r2r, _, _ = gcv_ridge_from_suffstats(XtX_r, XtY_r, Y2_r, n_r, tf_indices=tf_idx)
    R1 = Z_raw_t - Z_raw_t[:, tf_t] @ W_r2r
    epi_info = _fit_cv_epistasis_head(Z_raw_t[:, tf_t], R1, W_pert, tf_idx, dev, seed=seed)

    # 7. Exact Wang-Zhao-Hastie-Owen CATE-RR (Tukey Biweight IRLS) Split-Half Mirror e-BH!
    fdr_out = None
    if compute_fdr and N >= 40:
        if split_labels is not None:
            uniq = np.unique(split_labels)
            h1_set = set(uniq[::2])
            mask1 = np.array([lbl in h1_set for lbl in split_labels], dtype=bool)
            h1 = np.where(mask1)[0]
            h2 = np.where(~mask1)[0]
        else:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(N)
            h1, h2 = perm[: N // 2], perm[N // 2 :]
        if len(h1) >= 20 and len(h2) >= 20:
            Z_h1, Z_h2 = Z[h1], Z[h2]
            p1c = Z_h1[:, tf_t] - Z_h1[:, tf_t].mean(0, keepdim=True)
            p2c = Z_h2[:, tf_t] - Z_h2[:, tf_t].mean(0, keepdim=True)
            P1 = torch.where(tf_act_t[None, :] & (p1c.std(0, keepdim=True) > 1e-6), p1c / torch.clamp(p1c.std(0, keepdim=True), min=1e-6), torch.zeros_like(p1c))
            P2 = torch.where(tf_act_t[None, :] & (p2c.std(0, keepdim=True) > 1e-6), p2c / torch.clamp(p2c.std(0, keepdim=True), min=1e-6), torch.zeros_like(p2c))
            X1, Y1, n1_y2, n1 = _suffstats_from_tensors(P1, Z_h1)
            X2, Y2, n2_y2, n2 = _suffstats_from_tensors(P2, Z_h2)
            G1, _, _ = gcv_ridge_from_suffstats(X1, Y1, n1_y2, n1, tf_indices=tf_idx)
            G2, _, _ = gcv_ridge_from_suffstats(X2, Y2, n2_y2, n2, tf_indices=tf_idx)
            W1 = _cate_rr_deconfound_gamma(G1, Z_h1, tf_idx, non_tf_idx)
            W2 = _cate_rr_deconfound_gamma(G2, Z_h2, tf_idx, non_tf_idx)
            W1_np = _mask_inactive_weights(W1.cpu().numpy(), active_mask, tf_idx)
            W2_np = _mask_inactive_weights(W2.cpu().numpy(), active_mask, tf_idx)
            fdr_out = mirror_fdr_ebh(W1_np, W2_np, tf_idx, prior_weights=prior_weights, alpha=fdr_alpha)

    idx_cloud = np.linspace(0, N - 1, min(N, 512), dtype=int)
    return {
        "W": W_struct.astype(np.float32),
        "W_pert": W_pert,
        "W_local": W_local_list,
        "manifold_basis": V_man_np,
        "manifold_centers": centers_np,
        "manifold_bw2": bw2_np,
        "Z_log_cloud": Z_raw_np[idx_cloud].copy(),
        "sd_log": transform.std_log.astype(np.float32),
        "active_mask": active_mask.copy(),
        "K_conf": K_star,
        "M_states": M_star,
        "kappa_shot": kappa,
        "rho_lib": round(transform.rho_lib, 4),
        "cyc_snr": round(cyc_snr, 3),
        "epi_info": epi_info,
        "fdr": fdr_out,
        "time_s": time.perf_counter() - t0,
        "transform": transform,
    }
