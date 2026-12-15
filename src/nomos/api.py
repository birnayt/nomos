"""
Public AnnData & NumPy API for nomos.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ._canonical import ensure_sliceable
from ._solver import fit_nomos_core


@dataclass
class GRNResult:
    """Container for fitted global directed GRN, Mirror FDR statistics, cell-state regulons, and diagnostics."""

    weights: np.ndarray                 # (T, G) directed TF -> target regulatory weights
    tf_names: list[str]                 # length T
    gene_names: list[str]               # length G
    tf_indices: np.ndarray              # length T indices into gene_names
    qvalues: Optional[np.ndarray]       # (T, G) Mirror local FDR q-values in [0, 1]
    evalues: Optional[np.ndarray]       # (T, G) Valid Ren-Barber Mirror e-values (weighted if prior given)
    selected: Optional[np.ndarray]      # (T, G) boolean e-BH selection mask at fdr_alpha
    local_weights: list[np.ndarray]     # M* cell-state-specific (T, G) regulatory Jacobians
    diagnostics: dict[str, Any]         # kappa_shot, K_conf, M_states, R_epi, cyc_snr, time_s

    def regulons(
        self,
        fdr: Optional[float] = None,
        top_k: Optional[int] = None,
        min_abs_weight: float = 0.0,
    ) -> pd.DataFrame:
        """Return tidy directed TF -> target regulon DataFrame sorted by |weight| descending."""
        T, G = self.weights.shape
        W = self.weights
        mask = np.abs(W) > min_abs_weight
        for pos, g_idx in enumerate(self.tf_indices):
            if 0 <= g_idx < G:
                mask[pos, g_idx] = False
        if fdr is not None:
            if self.qvalues is None:
                raise ValueError(
                    "FDR filtering requested (`fdr` is set), but Mirror FDR was not computed "
                    "(requires compute_fdr=True and >= 20 cells per split half)."
                )
            mask &= self.qvalues <= fdr

        rows, cols = np.where(mask)
        vals = W[rows, cols]
        order = np.argsort(-np.abs(vals), kind="mergesort")
        if top_k is not None:
            order = order[:top_k]
        rows, cols, vals = rows[order], cols[order], vals[order]

        data = {
            "tf": [self.tf_names[r] for r in rows],
            "target": [self.gene_names[c] for c in cols],
            "weight": vals.astype(np.float32),
            "abs_weight": np.abs(vals).astype(np.float32),
            "sign": np.where(vals >= 0, 1, -1).astype(np.int8),
        }
        if self.qvalues is not None:
            data["qvalue"] = self.qvalues[rows, cols].astype(np.float32)
            data["evalue"] = self.evalues[rows, cols].astype(np.float32)
        return pd.DataFrame(data)

    def cell_state_regulons(self, state: int) -> pd.DataFrame:
        """Return the (T x G) directed regulatory matrix for manifold cell state `state`."""
        W_m = self.local_weights[state]
        return pd.DataFrame(W_m, index=self.tf_names, columns=self.gene_names)

    def to_anndata(self, adata, key: str = "nomos") -> None:
        """Store inferred regulon weights, q-values, e-values, and diagnostics in `adata.uns[key]`."""
        adata.uns[key] = {
            "weights": self.weights,
            "tf_names": self.tf_names,
            "gene_names": self.gene_names,
            "qvalues": self.qvalues,
            "evalues": self.evalues,
            "selected": self.selected,
            "diagnostics": self.diagnostics,
        }


class Nomos:
    """
    Causal Gene Regulatory Network inference and nonlinear in-silico perturbation.
    """

    def __init__(self, device: str = "auto", seed: int = 42, chunk_size: int = 16384):
        self.device = device
        self.seed = int(seed)
        self.chunk_size = int(chunk_size)
        self._state: Optional[dict[str, Any]] = None
        self.result_: Optional[GRNResult] = None

    def fit(
        self,
        data,
        tf_names: Optional[Sequence[str]] = None,
        gene_names: Optional[Sequence[str]] = None,
        layer: Optional[str] = None,
        pseudotime: Optional[Union[str, np.ndarray]] = None,
        prior: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        split_key: Optional[Union[str, np.ndarray]] = None,
        compute_fdr: bool = True,
        fdr_alpha: float = 0.05,
    ) -> GRNResult:
        """Fit causal GRN, cell-state regulons, Mirror e-BH statistics, and perturbation propagator."""
        is_adata = hasattr(data, "X") and hasattr(data, "var_names") and hasattr(data, "obs")
        if is_adata:
            if layer is not None:
                if layer not in data.layers:
                    raise KeyError(f"Layer {layer!r} not found in adata.layers (available: {list(data.layers.keys())}).")
                X = data.layers[layer]
            else:
                X = data.X
            genes = [str(g) for g in data.var_names]
            pt_arr = data.obs[pseudotime].to_numpy() if isinstance(pseudotime, str) else pseudotime
            sp_arr = data.obs[split_key].to_numpy() if isinstance(split_key, str) else split_key
        else:
            X = data
            G = X.shape[1]
            genes = [str(g) for g in gene_names] if gene_names is not None else [f"G{i}" for i in range(G)]
            pt_arr = pseudotime
            sp_arr = split_key

        X = ensure_sliceable(X)
        g2i = {g: i for i, g in enumerate(genes)}
        if tf_names is None:
            tf_idx = np.arange(len(genes), dtype=int)
            tfs = list(genes)
        elif len(tf_names) > 0 and isinstance(tf_names[0], (int, np.integer)):
            tf_idx = np.asarray(tf_names, dtype=int)
            tfs = [genes[i] for i in tf_idx]
        else:
            tf_idx = np.asarray([g2i[str(t)] for t in tf_names if str(t) in g2i], dtype=int)
            tfs = [genes[i] for i in tf_idx]

        if len(tf_idx) == 0:
            raise ValueError("No candidate transcription factors matched the input gene names.")

        prior_arr = None
        if prior is not None:
            if isinstance(prior, pd.DataFrame):
                prior_arr = prior.reindex(index=tfs, columns=genes, fill_value=0.0).to_numpy(dtype=np.float32)
            else:
                prior_arr = np.asarray(prior, dtype=np.float32)
                if prior_arr.shape != (len(tf_idx), len(genes)):
                    raise ValueError(f"prior array shape {prior_arr.shape} must match (n_tfs={len(tf_idx)}, n_genes={len(genes)}).")

        core = fit_nomos_core(
            X,
            tf_indices=tf_idx,
            pseudotime=pt_arr,
            prior_weights=prior_arr,
            split_labels=sp_arr,
            compute_fdr=compute_fdr,
            fdr_alpha=fdr_alpha,
            device=self.device,
            seed=self.seed,
            chunk_size=self.chunk_size,
        )

        fdr = core["fdr"]
        res = GRNResult(
            weights=core["W"],
            tf_names=tfs,
            gene_names=genes,
            tf_indices=tf_idx,
            qvalues=fdr["qvalues"] if fdr is not None else None,
            evalues=fdr["evalues"] if fdr is not None else None,
            selected=fdr["selected"] if fdr is not None else None,
            local_weights=core["W_local"],
            diagnostics={
                "kappa_shot": core["kappa_shot"],
                "rho_lib": core.get("rho_lib", 0.0),
                "K_conf": core["K_conf"],
                "M_states": core["M_states"],
                "R_epi": core["epi_info"]["R_epi"],
                "epi_r2_val": round(core["epi_info"]["r2_val"], 4),
                "cyc_snr": core["cyc_snr"],
                "time_s": round(core["time_s"], 4),
            },
        )
        self._state = core
        self._state["gene_names"] = genes
        self._state["tf_names"] = tfs
        self._state["tf_indices"] = tf_idx
        self._state["g2i"] = g2i
        self._prep_propagator()
        self.result_ = res
        return res

    def _prep_propagator(self) -> None:
        st = self._state
        W_pert = st["W_pert"].astype(np.float64)
        tf_idx = st["tf_indices"]
        sd = st["sd_log"].astype(np.float64)
        active_mask = st["active_mask"]
        G = len(sd)
        T = len(tf_idx)
        A = np.zeros((G, G), dtype=np.float64)
        for pos, src in enumerate(tf_idx):
            # Guard silent / zero-variance regulators so sd[src] never divides by 1e-6!
            if not active_mask[src] or sd[src] <= 1e-6:
                continue
            A[:, src] = np.where(active_mask, W_pert[pos, :] * (sd / sd[src]), 0.0)
            A[src, src] = 0.0
        if T > 0:
            eig_max = float(np.max(np.abs(np.linalg.eigvals(A[np.ix_(tf_idx, tf_idx)]))))
            if eig_max >= 0.90:
                A *= 0.85 / eig_max
        st["A_prop"] = A

        epi = st["epi_info"]
        if epi["R_epi"] > 0 and epi["C"] is not None:
            Z0_tf = st["Z_log_cloud"][:, tf_idx]
            sa0 = np.tanh(Z0_tf[:, epi["act_t"]]) - epi["mu_th"]
            st["base_epi"] = (((sa0[:, epi["iu"]] * sa0[:, epi["ju"]]) - epi["mu_p"]) @ epi["proj"]) @ epi["C"]
        else:
            st["base_epi"] = None

    def simulate_perturbation(
        self,
        deltas: Mapping[Union[str, int], float],
        n_steps: int = 5,
        as_series: bool = True,
    ) -> Union[pd.Series, np.ndarray]:
        """Simulate single-TF or combinatorial multi-TF perturbation shift in log1p expression space."""
        if self._state is None:
            raise RuntimeError("Call fit() before simulate_perturbation().")
        st = self._state
        g2i = st["g2i"]
        G = len(st["gene_names"])
        A = st["A_prop"]
        tf_idx = st["tf_indices"]
        sd = st["sd_log"].astype(np.float64)
        active_mask = st["active_mask"]

        idx_deltas: dict[int, float] = {}
        for k, v in deltas.items():
            gi = int(k) if isinstance(k, (int, np.integer)) else g2i[str(k)]
            idx_deltas[gi] = float(v)

        state = np.zeros(G, dtype=np.float64)
        for gi, dv in idx_deltas.items():
            state[gi] = dv
        for _ in range(n_steps):
            state = A @ state
            for gi, dv in idx_deltas.items():
                state[gi] = dv

        epi = st["epi_info"]
        if epi["R_epi"] > 0 and epi["C"] is not None and st["base_epi"] is not None:
            Z0_tf = st["Z_log_cloud"][:, tf_idx]
            sd_tf = np.where(active_mask[tf_idx] & (sd[tf_idx] > 1e-6), sd[tf_idx], 1.0)
            dz_tf = np.where(active_mask[tf_idx] & (sd[tf_idx] > 1e-6), state[tf_idx] / sd_tf, 0.0)
            Z_p = Z0_tf + dz_tf[None, :]
            sa_p = np.tanh(Z_p[:, epi["act_t"]]) - epi["mu_th"]
            d_epi = ((((sa_p[:, epi["iu"]] * sa_p[:, epi["ju"]]) - epi["mu_p"]) @ epi["proj"]) @ epi["C"] - st["base_epi"]).mean(axis=0) * sd
            state = state + np.where(active_mask, d_epi, 0.0)
            for gi, dv in idx_deltas.items():
                state[gi] = dv

        out = state.astype(np.float32)
        if as_series:
            return pd.Series(out, index=st["gene_names"], name="predicted_delta")
        return out

    def cell_activity(self, data, layer: Optional[str] = None) -> pd.DataFrame:
        """Compute continuous per-cell TF regulatory activity scores (cells x TFs) in fit canonical space."""
        if self._state is None or self.result_ is None:
            raise RuntimeError("Call fit() before cell_activity().")
        is_adata = hasattr(data, "X") and hasattr(data, "var_names")
        if is_adata:
            if layer is not None:
                if layer not in data.layers:
                    raise KeyError(f"Layer {layer!r} not found in adata.layers.")
                X = data.layers[layer]
            else:
                X = data.X
        else:
            X = data
        X = ensure_sliceable(X)
        N = X.shape[0]
        tf_names = self.result_.tf_names
        W = self.result_.weights.astype(np.float32)
        norms = np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-6)
        W_unit = W / norms
        tr = self._state["transform"]
        act = np.empty((N, len(tf_names)), dtype=np.float32)
        for s0 in range(0, N, self.chunk_size):
            s1 = min(s0 + self.chunk_size, N)
            zc, _ = tr.transform_chunk(X, s0, s1, apply_copula=True)
            act[s0:s1] = zc @ W_unit.T
        idx = list(data.obs_names) if is_adata else np.arange(N)
        return pd.DataFrame(act, index=idx, columns=tf_names)


def fit(data, **kwargs) -> GRNResult:
    """Convenience functional entry point: `nomos.fit(adata, tf_names=...)`."""
    return Nomos().fit(data, **kwargs)
