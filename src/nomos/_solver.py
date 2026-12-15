"""
Core causal GRN inference and nonlinear perturbation solver for nomos.

Architecture:
1. Unified Latent State:
     Z_canon = kappa_shot * Z_PLN + (1 - kappa_shot) * Z_Copula
   with explicit silent/zero-variance gene masking and leave-gene-out count exposure.
2. Non-TF-Anchored GLS / Lava Spectral Whitening (Gavish-Donoho Marchenko-Pastur edge).
3. Multi-Scale Cell-State Local Manifold Jacobians (exact leave-self-out GCV Ridge +
   James-Stein Tipping SBL-ARD).
4. Sarle (5/9) Bimodality-Gated Block-Triangular Cyclic Non-Gaussian Flow (`slogdet(I_T - W_TT)`
   + skewed heavy-tailed Student-t innovations) on up to top-200 active TFs.
5. Optional Multi-Window Distributional Weak-Form Trajectory Flux when pseudotime is supplied.
6. EIV-Deattenuated Multi-Step Cyclic Perturbation Rollout + True Leak-Free 2-Fold CV
   Gavish-Donoho Rank-R* Bilinear Epistasis Head (canonical unit-scale tanh nonlinearity).
7. Independent Cell/Donor-Split Mirror Statistics + Valid Ren-Barber Mirror e-values &
   Wang-Ramdas Weighted e-BH.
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
)


def _gcv_ridge_single_target(
    XtX_sub: torch.Tensor,
    XtY_sub: torch.Tensor,
    y_norm2: float,
    n_eff: float,
) -> tuple[torch.Tensor, float, float]:
    """Exact leave-self-out GCV Ridge for one target using symmetric eigendecomposition of XtX_sub."""
    dev = XtX_sub.device
    eigvals, V = torch.linalg.eigh(0.5 * (XtX_sub + XtX_sub.T))
    s2 = torch.clamp(eigvals, min=0.0)
    VtXy = V.T @ XtY_sub
    pos = s2 > 1e-8
    UtY2 = torch.zeros_like(VtXy)
    if pos.any():
        UtY2[pos] = (VtXy[pos] ** 2) / s2[pos]
    perp = max(float(y_norm2) - float(UtY2.sum().item()), 0.0)
    s_med2 = float(torch.median(s2[pos]).item()) if pos.any() else 1.0
    alphas = torch.logspace(-2.5, 3.0, 24, device=dev) * s_med2

    best_gcv = float("inf")
    best_a = s_med2
    best_rss = float(y_norm2)
    for a in alphas:
        af = float(a.item())
        shrink2 = (af / (s2 + af)) ** 2
        rss = perp + float((shrink2 * UtY2).sum().item())
        df_eff = float((s2 / (s2 + af)).sum().item())
        denom = max(1.0 - df_eff / max(n_eff, 2.0), 0.05) ** 2
        gcv = rss / denom
        if gcv < best_gcv:
            best_gcv = gcv
            best_a = af
            best_rss = rss
    w = V @ (VtXy / (s2 + best_a + 1e-12))
    return w, max(best_rss, 0.0), best_a


def gcv_ridge_from_suffstats(
    XtX: torch.Tensor,
    XtY: torch.Tensor,
    Y_norm2: torch.Tensor,
    n_eff: float,
    tf_indices: Optional[np.ndarray] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact eigendecomposition GCV Ridge from sufficient statistics (XtX, XtY, Y_norm2).
    For TF targets, selects GCV regularization STRICTLY excluding self from predictors
    so self-collinearity never inflates TF->TF weights!
    """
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

    # Strict leave-self-out GCV alpha selection & solve for every TF target!
    if tf_indices is not None and len(tf_indices) > 0:
        for pos_i, g_idx in enumerate(tf_indices):
            if g_idx < 0 or g_idx >= G:
                continue
            if T <= 1:
                W[pos_i, g_idx] = 0.0
                best_rss[g_idx] = Y_norm2[g_idx]
                continue
            mask = torch.ones(T, dtype=torch.bool, device=dev)
            mask[pos_i] = False
            w_sub, rss_g, a_g = _gcv_ridge_single_target(
                XtX_sym[mask][:, mask],
                XtY[mask, g_idx],
                float(Y_norm2[g_idx].item()),
                n_eff,
            )
            W[mask, g_idx] = w_sub
            W[pos_i, g_idx] = 0.0
            best_rss[g_idx] = rss_g
            best_alpha[g_idx] = a_g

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
    James-Stein Sparse Bayesian Learning (Tipping 2001 ARD) from sufficient statistics:
      pi_g = max(0, (R^2_g - T/N_eff) / (R^2_g + T/N_eff)) in [0, 1)
    """
    W0, rss0, _ = gcv_ridge_from_suffstats(XtX, XtY, Y_norm2, n_eff, tf_indices=tf_indices)
    T, G = XtY.shape
    tss = torch.clamp(Y_norm2, min=1e-8)
    r2 = torch.clamp(1.0 - rss0 / tss, min=0.0, max=0.99)
    dof_ratio = float(T) / max(n_eff, 1.0)
    pi_js = torch.clamp((r2 - dof_ratio) / torch.clamp(r2 + dof_ratio, min=1e-8), min=0.0, max=1.0)

    active_g = torch.where(pi_js > 0.25)[0]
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


def _cyclic_nongaussian_core(Z_tf: torch.Tensor, dev: torch.device, seed: int = 42) -> tuple[np.ndarray, float]:
    """
    Block-Triangular Cyclic Non-Gaussian Equilibrium Flow on the TF core (uses local RNG only).
    If T > 200, runs on the top-200 highest-variance active TFs and embeds cleanly into (T, T).
    """
    N, T = Z_tf.shape
    if T < 2:
        return np.zeros((T, T), dtype=np.float32), 0.0

    # Handle T > 200 gracefully on top-200 active TFs instead of silently disabling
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

    for step in range(180):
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

        if (step + 1) % 30 == 0:
            with torch.no_grad():
                W2 = W_eff.detach() ** 2
                col_tau2 = torch.clamp(W2.mean(dim=1) + 1.0 / float(N), min=1e-4, max=10.0)
                edge_lam2 = torch.clamp((W2 / col_tau2[:, None]) + 1.0 / float(N), min=1e-4, max=10.0)

    with torch.no_grad():
        W_cyc = (W_tt * off_mask).detach()
        eps_f = Z_tf - (Z_tf @ W_cyc + b_t[None, :].detach())
        eps_s = (eps_f - eps_f.mean(0, keepdim=True)) / torch.clamp(eps_f.std(0, keepdim=True), min=1e-6)
        skew2 = (eps_s ** 3).mean(0) ** 2
        ex_kurt = (eps_s ** 4).mean(0) - 3.0
        ng_stat = float(((N / 6.0) * (skew2 + 0.25 * torch.clamp(ex_kurt, min=0.0) ** 2)).median().item())
        _, lad_f = torch.linalg.slogdet(eye_T - W_cyc.T)
        snr = float(ng_stat / (ng_stat + 50.0)) if float(lad_f.item()) > -2.0 else 0.0
    return W_cyc.cpu().numpy().astype(np.float32), snr


def _fit_cv_epistasis_head(
    Z_log_tf: torch.Tensor,
    R1: torch.Tensor,
    W_pert: np.ndarray,
    dev: torch.device,
    seed: int = 42,
) -> dict:
    """
    True leak-free 2-fold cross-validated Gavish-Donoho rank-R* bilinear epistasis head
    using canonical unit-scale tanh(z) features (no hardcoded synthetic slope, zero validation leakage!).
    Fits C_cross, SVD projection U_c, rank R_star, and GCV weights strictly inside each training fold.
    """
    N, T = Z_log_tf.shape
    G = R1.shape[1]
    out = {"R_epi": 0, "act_t": None, "iu": None, "ju": None, "proj": None, "C": None, "r2_val": 0.0}
    if T < 2 or N < 60:
        return out
    if T <= 64:
        act_t = torch.arange(T, device=dev)
    else:
        act_t = torch.topk(torch.tensor(np.linalg.norm(W_pert, axis=1), device=dev), k=64).indices
    Ta = len(act_t)
    # Canonical unit-scale bounded occupancy tanh(z) (no hardcoded synthetic slope!)
    Sa = torch.tanh(Z_log_tf[:, act_t])
    iu, ju = torch.triu_indices(Ta, Ta, offset=1, device=dev)
    P_int = Sa[:, iu] * Sa[:, ju]
    P_int = P_int - P_int.mean(0, keepdim=True)

    # Randomized 2-fold split (local RNG)
    rng = np.random.default_rng(seed + 17)
    perm = rng.permutation(N)
    folds = [
        (torch.tensor(perm[: N // 2], dtype=torch.long, device=dev), torch.tensor(perm[N // 2 :], dtype=torch.long, device=dev)),
        (torch.tensor(perm[N // 2 :], dtype=torch.long, device=dev), torch.tensor(perm[: N // 2], dtype=torch.long, device=dev)),
    ]

    r2_folds = []
    ranks = []
    for tr_idx, va_idx in folds:
        P_tr = P_int[tr_idx] - P_int[tr_idx].mean(0, keepdim=True)
        R_tr = R1[tr_idx] - R1[tr_idx].mean(0, keepdim=True)
        P_va = P_int[va_idx] - P_int[tr_idx].mean(0, keepdim=True)
        R_va = R1[va_idx] - R1[tr_idx].mean(0, keepdim=True)

        C_tr_cross = (P_tr.T @ R_tr) / float(len(tr_idx))
        U_tr, S_tr, _ = torch.linalg.svd(C_tr_cross, full_matrices=False)
        r_k, _ = gavish_donoho_rank(S_tr.detach().cpu().numpy(), P_tr.shape[1], G)
        r_k = min(r_k, 20)
        ranks.append(r_k)
        if r_k <= 0:
            r2_folds.append(0.0)
            continue
        Z_tr_int = P_tr @ U_tr[:, :r_k]
        Z_va_int = P_va @ U_tr[:, :r_k]
        XtX_tr, XtY_tr, Y2_tr, n_tr = _suffstats_from_tensors(Z_tr_int, R_tr)
        C_tr, _, _ = gcv_ridge_from_suffstats(XtX_tr, XtY_tr, Y2_tr, n_tr)
        pred_va = Z_va_int @ C_tr
        denom_va = max(float((R_va ** 2).sum().item()), 1e-8)
        r2_f = float(1.0 - ((R_va - pred_va) ** 2).sum().item() / denom_va)
        r2_folds.append(r2_f)

    mean_r2_cv = float(np.mean(r2_folds))
    # Strict positive out-of-sample CV gate: both folds must show genuine positive variance explained!
    min_r2_cv = float(np.min(r2_folds))
    if min_r2_cv <= 0.002 or mean_r2_cv <= 0.005:
        return out

    # Refit on full data once strictly validated out-of-sample
    C_cross = (P_int.T @ R1) / float(N)
    U_c, S_c, _ = torch.linalg.svd(C_cross, full_matrices=False)
    R_star, _ = gavish_donoho_rank(S_c.detach().cpu().numpy(), P_int.shape[1], G)
    R_star = min(max(R_star, 1), 20)
    Z_int = P_int @ U_c[:, :R_star]
    XtX_f, XtY_f, Y2_f, n_f = _suffstats_from_tensors(Z_int, R1)
    C_full, _, _ = gcv_ridge_from_suffstats(XtX_f, XtY_f, Y2_f, n_f)
    out.update({
        "R_epi": R_star,
        "act_t": act_t.detach().cpu().numpy(),
        "iu": iu.detach().cpu().numpy(),
        "ju": ju.detach().cpu().numpy(),
        "proj": U_c[:, :R_star].detach().cpu().numpy().astype(np.float32),
        "C": C_full.detach().cpu().numpy().astype(np.float32),
        "r2_val": mean_r2_cv,
    })
    return out


def _mask_inactive_weights(W: np.ndarray, active_mask: np.ndarray, tf_idx: np.ndarray) -> np.ndarray:
    """Ensure silent/zero-variance TFs and targets have exact 0.0 regulatory weights."""
    W = W.copy()
    tf_active = active_mask[tf_idx]
    W[~tf_active, :] = 0.0
    W[:, ~active_mask] = 0.0
    for pos, g in enumerate(tf_idx):
        if 0 <= g < W.shape[1]:
            W[pos, g] = 0.0
    return W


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
    chunk_size: int = 16384,
) -> dict:
    """
    Bounded-memory streaming sufficient-statistics path for large datasets (N > 32,768).
    Consistent with the in-memory path:
    - Fits & applies StreamingCopulaMapper to every chunk when kappa_shot < 0.999
    - Computes TF median/MAD on GLS-whitened subsample & applies GLS whitening to cyclic core
    - Uses identical M_star landmark formula & centered manifold coordinates
    - Properly centers both split-half sufficient statistics for Mirror e-BH FDR!
    """
    N, G = X.shape
    T = len(tf_idx)
    kappa = transform.kappa_shot
    active_mask = transform.active_mask
    non_tf_mask = np.ones(G, dtype=bool)
    non_tf_mask[tf_idx] = False
    non_tf_idx = np.where(non_tf_mask)[0]
    tf_t = torch.tensor(tf_idx, dtype=torch.long, device=dev)
    ntf_t = torch.tensor(non_tf_idx, dtype=torch.long, device=dev)

    rng = np.random.default_rng(seed)
    n_sub = min(N, 16384)
    sub_idx = np.sort(rng.choice(N, size=n_sub, replace=False))

    Z_sub_pln = np.empty((n_sub, G), dtype=np.float32)
    Z_sub_log = np.empty((n_sub, G), dtype=np.float32)
    for s0 in range(0, n_sub, chunk_size):
        s1 = min(s0 + chunk_size, n_sub)
        idx_c = sub_idx[s0:s1]
        zp, zl = transform.transform_chunk(X[idx_c], 0, len(idx_c), apply_copula=False)
        Z_sub_pln[s0:s1] = zp
        Z_sub_log[s0:s1] = zl

    # Fit streaming copula mapper on reference subsample when kappa < 0.999 so ALL chunks use copula!
    if kappa < 0.999:
        transform.copula_mapper = StreamingCopulaMapper().fit(Z_sub_pln, active_mask)
        Z_sub_cop = transform.copula_mapper.transform(Z_sub_pln)
        Z_sub_np = (kappa * Z_sub_pln + (1.0 - kappa) * Z_sub_cop).astype(np.float32)
    else:
        Z_sub_np = Z_sub_pln

    Z_sub = torch.tensor(Z_sub_np, dtype=torch.float32, device=dev)
    Z_sub_mean = Z_sub.mean(0, keepdim=True)

    # Non-TF Gavish-Donoho MP right singular basis V_k on subsample
    V_k = None
    S_k_scaled = None
    shrink = None
    K_star = 0
    if len(non_tf_idx) >= max(20, T // 2):
        U_sub_k, S_sub, Vh_sub = torch.linalg.svd(Z_sub[:, ntf_t], full_matrices=False)
        K_star, tau_sub = gavish_donoho_rank(S_sub.detach().cpu().numpy(), n_sub, len(non_tf_idx))
        if K_star > 0 and K_star < min(n_sub, len(non_tf_idx)) - 1:
            V_k = Vh_sub[:K_star].T
            shrink = torch.clamp(1.0 - float(tau_sub) / torch.clamp(S_sub[:K_star], min=1e-8), min=0.0, max=0.999)
            S_k_scaled = S_sub[:K_star] * math.sqrt(float(N) / float(n_sub))
            Z_sub_gls = apply_spectral_trim(Z_sub, U_sub_k[:, :K_star], shrink)
        else:
            K_star = 0
            Z_sub_gls = Z_sub
    else:
        Z_sub_gls = Z_sub

    # Compute TF median/MAD on GLS-whitened subsample (matching in-memory!)
    Z_sub_tf = Z_sub_gls[:, tf_t]
    med_tf = torch.median(Z_sub_tf, 0, keepdim=True).values
    mad_tf = torch.clamp(torch.median(torch.abs(Z_sub_tf - med_tf), 0, keepdim=True).values * 1.4826, min=0.25)
    alpha_h = 0.35 * kappa

    # Estimate mean_pi on subsample so M_star uses the EXACT SAME formula as in-memory!
    Phi_sub = (1.0 - alpha_h) * Z_sub_tf + alpha_h * torch.tanh((Z_sub_tf - med_tf) / mad_tf)
    Phi_sub = (Phi_sub - Phi_sub.mean(0, keepdim=True)) / torch.clamp(Phi_sub.std(0, keepdim=True), min=1e-6)
    X_s, Y_s, y2_s, n_s = _suffstats_from_tensors(Phi_sub, Z_sub_gls)
    _, _, pi_sub = james_stein_sbl_from_suffstats(X_s, Y_s, y2_s, n_s, tf_idx, n_iter=0)
    mean_pi = float(pi_sub.mean().item())
    n_eff_min = max(int(round((5.0 - 2.0 * mean_pi) * T)), int(round(120.0 - 60.0 * mean_pi)))
    M_star = min(14, max(1, N // n_eff_min))

    # Centered manifold basis V_man + M* landmarks on subsample
    Z_sub_c = Z_sub - Z_sub_mean
    _, S_m, Vh_m = torch.linalg.svd(Z_sub_c, full_matrices=False)
    d_man, _ = gavish_donoho_rank(S_m.detach().cpu().numpy(), n_sub, G)
    d_man = max(2, min(d_man, 12, min(n_sub, G) - 1))
    V_man = Vh_m[:d_man].T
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

    # Pass 1 (if K_star > 0): accumulate U_k^T Z in R^{K* x G}
    UtZ_f = None
    if K_star > 0:
        UtZ = torch.zeros((K_star, G), dtype=torch.float64, device=dev)
        for s0 in range(0, N, chunk_size):
            s1 = min(s0 + chunk_size, N)
            zp, _ = transform.transform_chunk(X, s0, s1, apply_copula=True)
            Zb = torch.tensor(zp, dtype=torch.float32, device=dev)
            Ub = (Zb[:, ntf_t] @ V_k) / torch.clamp(S_k_scaled[None, :], min=1e-8)
            UtZ += Ub.double().T @ Zb.double()
        UtZ_f = shrink[:, None] * UtZ.float()

    # Pass 2: Single streaming accumulation of global, local, perturbation, and centered FDR half-split stats
    XtX_g = torch.zeros((T, T), dtype=torch.float64, device=dev)
    XtY_g = torch.zeros((T, G), dtype=torch.float64, device=dev)
    Y2_g = torch.zeros((G,), dtype=torch.float64, device=dev)
    sum_X = torch.zeros((T,), dtype=torch.float64, device=dev)
    sum_Y = torch.zeros((G,), dtype=torch.float64, device=dev)

    XtX_loc = torch.zeros((M_star, T, T), dtype=torch.float64, device=dev)
    XtY_loc = torch.zeros((M_star, T, G), dtype=torch.float64, device=dev)
    Y2_loc = torch.zeros((M_star, G), dtype=torch.float64, device=dev)
    sum_X_loc = torch.zeros((M_star, T), dtype=torch.float64, device=dev)
    sum_Y_loc = torch.zeros((M_star, G), dtype=torch.float64, device=dev)
    w_sum = torch.zeros((M_star,), dtype=torch.float64, device=dev)
    w2_sum = torch.zeros((M_star,), dtype=torch.float64, device=dev)

    XtX_l2l = torch.zeros((T, T), dtype=torch.float64, device=dev)
    XtY_l2l = torch.zeros((T, G), dtype=torch.float64, device=dev)
    Y2_l2l = torch.zeros((G,), dtype=torch.float64, device=dev)
    XtX_p2l = torch.zeros((T, T), dtype=torch.float64, device=dev)
    XtY_p2l = torch.zeros((T, G), dtype=torch.float64, device=dev)
    conv_num = torch.zeros((T,), dtype=torch.float64, device=dev)

    if compute_fdr:
        if split_labels is not None:
            uniq = np.unique(split_labels)
            h1_set = set(uniq[::2])
            is_h1_all = np.array([lbl in h1_set for lbl in split_labels], dtype=bool)
        else:
            is_h1_all = np.zeros(N, dtype=bool)
            is_h1_all[rng.permutation(N)[: N // 2]] = True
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
        n_h1 = 0
        n_h2 = 0

    for s0 in range(0, N, chunk_size):
        s1 = min(s0 + chunk_size, N)
        # Canonical chunk (with copula when kappa < 0.999) + log1p chunk
        zc_np, zl_np = transform.transform_chunk(X, s0, s1, apply_copula=True)
        Zb = torch.tensor(zc_np, dtype=torch.float32, device=dev)
        Zlb = torch.tensor(zl_np, dtype=torch.float32, device=dev)

        if K_star > 0:
            Ub = (Zb[:, ntf_t] @ V_k) / torch.clamp(S_k_scaled[None, :], min=1e-8)
            Z_gls_b = Zb - Ub @ UtZ_f
        else:
            Z_gls_b = Zb

        Z_tf_b = Z_gls_b[:, tf_t]
        Phi_b = (1.0 - alpha_h) * Z_tf_b + alpha_h * torch.tanh((Z_tf_b - med_tf) / mad_tf)

        P64 = Phi_b.double()
        Y64 = Z_gls_b.double()
        XtX_g += P64.T @ P64
        XtY_g += P64.T @ Y64
        Y2_g += (Y64 ** 2).sum(dim=0)
        sum_X += P64.sum(dim=0)
        sum_Y += Y64.sum(dim=0)

        # Perturbation stats (raw PLN -> log1p when counts, else Zb -> Zlb)
        if kappa > 0.5:
            zp_raw_np = zc_np  # kappa ~ 1 => zc_np IS Z_pln
        else:
            zp_raw_np, _ = transform.transform_chunk(X, s0, s1, apply_copula=False)
        Zp_tf_b = torch.tensor(zp_raw_np[:, tf_idx], dtype=torch.float64, device=dev)
        Zl_tf_b = Zlb[:, tf_t].double()
        Zl_64 = Zlb.double()
        XtX_l2l += Zl_tf_b.T @ Zl_tf_b
        XtY_l2l += Zl_tf_b.T @ Zl_64
        Y2_l2l += (Zl_64 ** 2).sum(dim=0)
        XtX_p2l += Zp_tf_b.T @ Zp_tf_b
        XtY_p2l += Zp_tf_b.T @ Zl_64
        conv_num += (Zp_tf_b * Zl_tf_b).sum(dim=0)

        # Centered manifold coordinates for local cell-state Jacobians
        coords_b = (Zb - Z_sub_mean) @ V_man
        D2_b = torch.cdist(coords_b, centers) ** 2
        W_b = torch.exp(-0.5 * D2_b / bw2_t[None, :]).double()
        w_sum += W_b.sum(dim=0)
        w2_sum += (W_b ** 2).sum(dim=0)
        for m in range(M_star):
            wm = W_b[:, m]
            P_w = P64 * wm[:, None]
            XtX_loc[m] += P_w.T @ P64
            XtY_loc[m] += P_w.T @ Y64
            Y2_loc[m] += (wm[:, None] * (Y64 ** 2)).sum(dim=0)
            sum_X_loc[m] += (wm[:, None] * P64).sum(dim=0)
            sum_Y_loc[m] += (wm[:, None] * Y64).sum(dim=0)

        if compute_fdr:
            m1 = torch.tensor(is_h1_all[s0:s1], dtype=torch.bool, device=dev)
            m2 = ~m1
            if m1.any():
                P1, Y1 = P64[m1], Y64[m1]
                XtX_h1 += P1.T @ P1
                XtY_h1 += P1.T @ Y1
                Y2_h1 += (Y1 ** 2).sum(dim=0)
                sum_X_h1 += P1.sum(dim=0)
                sum_Y_h1 += Y1.sum(dim=0)
                n_h1 += int(m1.sum().item())
            if m2.any():
                P2, Y2 = P64[m2], Y64[m2]
                XtX_h2 += P2.T @ P2
                XtY_h2 += P2.T @ Y2
                Y2_h2 += (Y2 ** 2).sum(dim=0)
                sum_X_h2 += P2.sum(dim=0)
                sum_Y_h2 += Y2.sum(dim=0)
                n_h2 += int(m2.sum().item())

    # Center & standardize global stats (keeping inactive TFs at 0.0!)
    mu_X = sum_X / float(N)
    mu_Y = sum_Y / float(N)
    XtX_c = XtX_g - float(N) * torch.outer(mu_X, mu_X)
    XtY_c = XtY_g - float(N) * torch.outer(mu_X, mu_Y)
    Y2_c = torch.clamp(Y2_g - float(N) * (mu_Y ** 2), min=0.0)
    tf_act_t = torch.tensor(active_mask[tf_idx], dtype=torch.bool, device=dev)
    sd_X = torch.sqrt(torch.clamp(torch.diagonal(XtX_c) / float(N), min=1e-12))
    inv_sd = torch.where(tf_act_t, 1.0 / sd_X, torch.zeros_like(sd_X))
    XtX_n = (XtX_c * (inv_sd[:, None] * inv_sd[None, :])).float()
    XtY_n = (XtY_c * inv_sd[:, None]).float()
    Y2_n = Y2_c.float()

    W_glob, r2_glob, pi_glob = james_stein_sbl_from_suffstats(XtX_n, XtY_n, Y2_n, float(N), tf_idx, n_iter=2)

    acc_sq = torch.zeros_like(W_glob)
    W_local_list = []
    for m in range(M_star):
        ws = float(max(w_sum[m].item(), 1e-12))
        w2s = float(max(w2_sum[m].item(), 1e-12))
        n_eff_m = (ws * ws) / w2s
        scale_m = n_eff_m / ws
        mu_Xm = sum_X_loc[m] / ws
        mu_Ym = sum_Y_loc[m] / ws
        XtX_mc = (XtX_loc[m] - ws * torch.outer(mu_Xm, mu_Xm)) * scale_m
        XtY_mc = (XtY_loc[m] - ws * torch.outer(mu_Xm, mu_Ym)) * scale_m
        Y2_mc = torch.clamp((Y2_loc[m] - ws * (mu_Ym ** 2)) * scale_m, min=0.0)
        XtX_mn = (XtX_mc * (inv_sd[:, None] * inv_sd[None, :])).float()
        XtY_mn = (XtY_mc * inv_sd[:, None]).float()
        Wm, _, _ = james_stein_sbl_from_suffstats(XtX_mn, XtY_mn, Y2_mc.float(), n_eff_m, tf_idx, n_iter=2)
        W_local_list.append(_mask_inactive_weights(Wm.detach().cpu().numpy().astype(np.float32), active_mask, tf_idx))
        acc_sq += Wm ** 2

    W_rms = torch.sqrt(0.5 * (W_glob ** 2) + 0.5 * (acc_sq / float(M_star)))
    W_struct = (torch.sign(W_glob + 1e-12) * W_rms).detach().cpu().numpy().astype(np.float64)

    # GLS-whitened cyclic non-Gaussian core on subsample (matching in-memory!)
    Z_sub_pln_tf = torch.tensor(Z_sub_pln[:, tf_idx], dtype=torch.float32, device=dev)
    sd_sub_tf = Z_sub_pln_tf.std(0, keepdim=True)
    Z_sub_pln_tf_s = torch.where(
        tf_act_t[None, :] & (sd_sub_tf > 1e-6),
        (Z_sub_pln_tf - Z_sub_pln_tf.mean(0, keepdim=True)) / torch.clamp(sd_sub_tf, min=1e-6),
        torch.zeros_like(Z_sub_pln_tf),
    )
    act_tf_vals = Z_sub_pln_tf_s[:, tf_act_t]
    cyc_snr = 0.0
    if act_tf_vals.shape[1] >= 2:
        sk = (act_tf_vals ** 3).mean(0)
        ku = torch.clamp((act_tf_vals ** 4).mean(0), min=1.0)
        bc_med = float(torch.median((sk ** 2 + 1.0) / ku).item())
        ku_med = float(torch.median(ku).item())
        if (kappa > 0.5) or (bc_med <= (5.0 / 9.0) and ku_med > 3.3):
            Z_cyc_in = apply_spectral_trim(Z_sub_pln_tf_s, U_sub_k[:, :K_star], shrink) if (K_star > 0) else Z_sub_pln_tf_s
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

    # Perturbation model from streaming log1p & PLN->log1p sufficient stats
    W_l2l, _, _ = gcv_ridge_from_suffstats(XtX_l2l.float(), XtY_l2l.float(), Y2_l2l.float(), float(N), tf_indices=tf_idx)
    W_p2l, _, _ = gcv_ridge_from_suffstats(XtX_p2l.float(), XtY_p2l.float(), Y2_l2l.float(), float(N), tf_indices=tf_idx)
    conv = torch.clamp((conv_num / float(N)).float(), min=0.25)
    W_pert = _mask_inactive_weights(
        (0.65 * W_l2l + 0.35 * (W_p2l * conv[:, None])).detach().cpu().numpy().astype(np.float32),
        active_mask,
        tf_idx,
    )

    # Properly CENTERED streaming half-split Mirror e-BH FDR!
    fdr_out = None
    if compute_fdr and n_h1 >= 20 and n_h2 >= 20:
        mu_X1 = sum_X_h1 / float(n_h1); mu_Y1 = sum_Y_h1 / float(n_h1)
        XtX_1c = (XtX_h1 - float(n_h1) * torch.outer(mu_X1, mu_X1)) * (inv_sd[:, None] * inv_sd[None, :])
        XtY_1c = (XtY_h1 - float(n_h1) * torch.outer(mu_X1, mu_Y1)) * inv_sd[:, None]
        Y2_1c = torch.clamp(Y2_h1 - float(n_h1) * (mu_Y1 ** 2), min=0.0)

        mu_X2 = sum_X_h2 / float(n_h2); mu_Y2 = sum_Y_h2 / float(n_h2)
        XtX_2c = (XtX_h2 - float(n_h2) * torch.outer(mu_X2, mu_X2)) * (inv_sd[:, None] * inv_sd[None, :])
        XtY_2c = (XtY_h2 - float(n_h2) * torch.outer(mu_X2, mu_Y2)) * inv_sd[:, None]
        Y2_2c = torch.clamp(Y2_h2 - float(n_h2) * (mu_Y2 ** 2), min=0.0)

        W1, _, _ = james_stein_sbl_from_suffstats(XtX_1c.float(), XtY_1c.float(), Y2_1c.float(), float(n_h1), tf_idx, n_iter=1)
        W2, _, _ = james_stein_sbl_from_suffstats(XtX_2c.float(), XtY_2c.float(), Y2_2c.float(), float(n_h2), tf_idx, n_iter=1)
        W1_np = _mask_inactive_weights(W1.cpu().numpy(), active_mask, tf_idx)
        W2_np = _mask_inactive_weights(W2.cpu().numpy(), active_mask, tf_idx)
        fdr_out = mirror_fdr_ebh(W1_np, W2_np, tf_idx, prior_weights=prior_weights, alpha=fdr_alpha)

    # Leak-free 2-fold CV epistasis head on subsample
    Z_sub_log_t = torch.tensor(Z_sub_log, dtype=torch.float32, device=dev)
    R1_sub = Z_sub_log_t - Z_sub_log_t[:, tf_t] @ W_l2l
    epi_info = _fit_cv_epistasis_head(Z_sub_log_t[:, tf_t], R1_sub, W_pert, dev, seed=seed)

    return {
        "W": W_struct.astype(np.float32),
        "W_pert": W_pert,
        "W_local": W_local_list,
        "manifold_basis": V_man.detach().cpu().numpy().astype(np.float32),
        "manifold_centers": centers.detach().cpu().numpy().astype(np.float32),
        "manifold_bw2": bw2_t.detach().cpu().numpy().astype(np.float32),
        "Z_log_cloud": Z_sub_log[: min(n_sub, 512)].copy(),
        "sd_log": transform.std_log.astype(np.float32),
        "active_mask": active_mask.copy(),
        "K_conf": K_star,
        "M_states": M_star,
        "kappa_shot": kappa,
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
    chunk_size: int = 16384,
) -> dict:
    """Fit unified causal GRN model on dense or sparse array X (N x G) without mutating global RNG."""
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

    transform = StreamingCanonicalTransform(chunk_size=chunk_size).fit(X)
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
    Z_pln_np, Z_log_np = transform.transform_chunk(X, 0, N, apply_copula=False)
    if kappa < 0.999:
        transform.copula_mapper = StreamingCopulaMapper().fit(Z_pln_np, active_mask)
        Z_cop_np = copula_normal_score(Z_pln_np, active_mask=active_mask)
        Z_canon_np = (kappa * Z_pln_np + (1.0 - kappa) * Z_cop_np).astype(np.float32)
    else:
        Z_canon_np = Z_pln_np

    non_tf_mask = np.ones(G, dtype=bool)
    non_tf_mask[tf_idx] = False
    non_tf_idx = np.where(non_tf_mask)[0]

    Z = torch.tensor(Z_canon_np, dtype=torch.float32, device=dev)
    tf_t = torch.tensor(tf_idx, dtype=torch.long, device=dev)
    tf_act_t = torch.tensor(active_mask[tf_idx], dtype=torch.bool, device=dev)

    # 1. Non-TF-Anchored GLS / Lava Spectral Whitening
    U_k, shrink, K_star = None, None, 0
    if len(non_tf_idx) >= max(20, T // 2):
        ntf_t = torch.tensor(non_tf_idx, dtype=torch.long, device=dev)
        U_k, shrink, K_star = lava_spectral_trim_operator(Z[:, ntf_t])
        Z_gls = apply_spectral_trim(Z, U_k, shrink)
    else:
        Z_gls = Z

    Z_tf = Z_gls[:, tf_t]
    med = torch.median(Z_tf, 0, keepdim=True).values
    mad = torch.clamp(torch.median(torch.abs(Z_tf - med), 0, keepdim=True).values * 1.4826, min=0.25)
    alpha_h = 0.35 * kappa
    Phi_raw = (1.0 - alpha_h) * Z_tf + alpha_h * torch.tanh((Z_tf - med) / mad)
    Phi_c = Phi_raw - Phi_raw.mean(0, keepdim=True)
    Phi_sd = Phi_c.std(0, keepdim=True)
    # Keep silent/inactive TF columns at exact 0.0 (never rescale rounding noise to unit variance!)
    Phi_tf = torch.where(tf_act_t[None, :] & (Phi_sd > 1e-6), Phi_c / torch.clamp(Phi_sd, min=1e-6), torch.zeros_like(Phi_c))

    # 2. Global + Multi-Scale Local Cell-State Jacobians via Leave-Self-Out GCV + James-Stein SBL-ARD
    XtX_g, XtY_g, Y2_g, n_g = _suffstats_from_tensors(Phi_tf, Z_gls)
    W_glob, r2_glob, pi_glob = james_stein_sbl_from_suffstats(XtX_g, XtY_g, Y2_g, n_g, tf_idx, n_iter=2)
    mean_pi = float(pi_glob.mean().item())
    n_eff_min = max(int(round((5.0 - 2.0 * mean_pi) * T)), int(round(120.0 - 60.0 * mean_pi)))
    M_star = min(14, max(1, N // n_eff_min))

    W_local_list = []
    V_man_np, centers_np, bw2_np = None, None, None
    if M_star >= 2:
        Zc = Z - Z.mean(0, keepdim=True)
        _, S_m, Vh_m = torch.linalg.svd(Zc, full_matrices=False)
        d_man, _ = gavish_donoho_rank(S_m.detach().cpu().numpy(), N, G)
        d_man = max(2, min(d_man, 12, min(N, G) - 1))
        V_man = Vh_m[:d_man].T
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
        W_rms = torch.sqrt(0.5 * (W_glob ** 2) + 0.5 * (acc_sq / float(M_star)))
        W_struct = (torch.sign(W_glob + 1e-12) * W_rms).detach().cpu().numpy().astype(np.float64)
        V_man_np = V_man.detach().cpu().numpy().astype(np.float32)
        centers_np = centers.detach().cpu().numpy().astype(np.float32)
        bw2_np = np.asarray(bw2_list, dtype=np.float32)
    else:
        W_struct = W_glob.detach().cpu().numpy().astype(np.float64)
        W_local_list = [_mask_inactive_weights(W_struct.astype(np.float32), active_mask, tf_idx)]

    # 3. Sarle (5/9) Bimodality-Gated Cyclic Non-Gaussian Flow
    Z_pln_tf = torch.tensor(Z_pln_np[:, tf_idx], dtype=torch.float32, device=dev)
    sd_ptf = Z_pln_tf.std(0, keepdim=True)
    Z_pln_tf_s = torch.where(
        tf_act_t[None, :] & (sd_ptf > 1e-6),
        (Z_pln_tf - Z_pln_tf.mean(0, keepdim=True)) / torch.clamp(sd_ptf, min=1e-6),
        torch.zeros_like(Z_pln_tf),
    )
    act_tf_vals = Z_pln_tf_s[:, tf_act_t]
    cyc_snr = 0.0
    if act_tf_vals.shape[1] >= 2:
        sk = (act_tf_vals ** 3).mean(0)
        ku = torch.clamp((act_tf_vals ** 4).mean(0), min=1.0)
        bc_med = float(torch.median((sk ** 2 + 1.0) / ku).item())
        ku_med = float(torch.median(ku).item())
        if (kappa > 0.5) or (bc_med <= (5.0 / 9.0) and ku_med > 3.3):
            Z_cyc_in = apply_spectral_trim(Z_pln_tf_s, U_k, shrink) if (U_k is not None) else Z_pln_tf_s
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

    # 6. Interventional Perturbation Model + Leak-Free 2-Fold CV Epistasis
    Z_log_t = torch.tensor(Z_log_np, dtype=torch.float32, device=dev)
    Z_log_tf = Z_log_t[:, tf_t]
    XtX_l, XtY_l, Y2_l, n_l = _suffstats_from_tensors(Z_log_tf, Z_log_t)
    W_l2l, _, _ = gcv_ridge_from_suffstats(XtX_l, XtY_l, Y2_l, n_l, tf_indices=tf_idx)
    XtX_p, XtY_p, Y2_p, n_p = _suffstats_from_tensors(Z_pln_tf_s, Z_log_t)
    W_p2l, _, _ = gcv_ridge_from_suffstats(XtX_p, XtY_p, Y2_p, n_p, tf_indices=tf_idx)
    conv = torch.clamp((Z_pln_tf_s * Z_log_tf).mean(dim=0), min=0.25)
    W_pert = _mask_inactive_weights(
        (0.65 * W_l2l + 0.35 * (W_p2l * conv[:, None])).detach().cpu().numpy().astype(np.float32),
        active_mask,
        tf_idx,
    )

    R1 = Z_log_t - Z_log_tf @ W_l2l
    epi_info = _fit_cv_epistasis_head(Z_log_tf, R1, W_pert, dev, seed=seed)

    # 7. Independent Split Mirror Statistics + Valid Ren-Barber Mirror e-values & Weighted e-BH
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
            # Independent half-level Lava whitening when splitting by donor/batch (eliminates cross-half leakage!)
            Z_h1, Z_h2 = Z[h1], Z[h2]
            if len(non_tf_idx) >= max(20, T // 2):
                ntf_t = torch.tensor(non_tf_idx, dtype=torch.long, device=dev)
                U1, s1, _ = lava_spectral_trim_operator(Z_h1[:, ntf_t])
                U2, s2, _ = lava_spectral_trim_operator(Z_h2[:, ntf_t])
                Z_h1_g = apply_spectral_trim(Z_h1, U1, s1)
                Z_h2_g = apply_spectral_trim(Z_h2, U2, s2)
            else:
                Z_h1_g, Z_h2_g = Z_h1, Z_h2
            P1_raw = (1.0 - alpha_h) * Z_h1_g[:, tf_t] + alpha_h * torch.tanh((Z_h1_g[:, tf_t] - med) / mad)
            P2_raw = (1.0 - alpha_h) * Z_h2_g[:, tf_t] + alpha_h * torch.tanh((Z_h2_g[:, tf_t] - med) / mad)
            P1 = torch.where(tf_act_t[None, :], P1_raw, torch.zeros_like(P1_raw))
            P2 = torch.where(tf_act_t[None, :], P2_raw, torch.zeros_like(P2_raw))
            X1, Y1, n1_y2, n1 = _suffstats_from_tensors(P1, Z_h1_g)
            X2, Y2, n2_y2, n2 = _suffstats_from_tensors(P2, Z_h2_g)
            W1, _, _ = james_stein_sbl_from_suffstats(X1, Y1, n1_y2, n1, tf_idx, n_iter=1)
            W2, _, _ = james_stein_sbl_from_suffstats(X2, Y2, n2_y2, n2, tf_idx, n_iter=1)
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
        "Z_log_cloud": Z_log_np[idx_cloud].copy(),
        "sd_log": transform.std_log.astype(np.float32),
        "active_mask": active_mask.copy(),
        "K_conf": K_star,
        "M_states": M_star,
        "kappa_shot": kappa,
        "cyc_snr": round(cyc_snr, 3),
        "epi_info": epi_info,
        "fdr": fdr_out,
        "time_s": time.perf_counter() - t0,
        "transform": transform,
    }
