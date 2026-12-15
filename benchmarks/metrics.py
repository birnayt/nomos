import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def evaluate_directed_grn(
    W: np.ndarray,
    tf_indices: np.ndarray,
    true_edges: set[tuple[int, int]],
    true_signs: dict[tuple[int, int], int] | None = None,
) -> dict:
    """
    Evaluate a directed GRN score matrix W of shape (T, G) (or (G, G))
    where W[t_pos, g] is the directed regulatory score from tf_indices[t_pos] -> g.
    Self-loops (tf == g) are excluded following official BEELINE evaluation.
    """
    tf_indices = np.asarray(tf_indices, dtype=int)
    G = W.shape[1]
    if W.shape[0] == G and len(tf_indices) < G:
        W_tg = W[tf_indices, :]
    else:
        W_tg = W

    # Build flat candidate list excluding self-loops
    tf_map = {int(t): pos for pos, t in enumerate(tf_indices)}
    scores_list = []
    signed_list = []
    labels_list = []
    pairs_list = []
    for pos, t in enumerate(tf_indices):
        for g in range(G):
            if g == t:
                continue
            s = float(W_tg[pos, g])
            scores_list.append(abs(s))
            signed_list.append(s)
            labels_list.append(1 if (int(t), int(g)) in true_edges else 0)
            pairs_list.append((int(t), int(g)))

    scores = np.asarray(scores_list, dtype=np.float64)
    signed = np.asarray(signed_list, dtype=np.float64)
    labels = np.asarray(labels_list, dtype=np.int32)
    # Replace NaN/Inf safely
    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    signed = np.nan_to_num(signed, nan=0.0, posinf=0.0, neginf=0.0)

    n_pos = int(labels.sum())
    n_tot = len(labels)
    if n_pos == 0 or n_pos == n_tot:
        return {"epr": np.nan, "auprc_ratio": np.nan, "auroc": np.nan, "dir_acc": np.nan, "sign_acc": np.nan, "n_pos": n_pos}

    density = n_pos / n_tot
    # Early Precision Ratio (EPR): precision in top n_pos predictions / random density
    # Break ties conservatively by average over tied ranks
    order = np.argsort(-scores, kind="mergesort")
    top_k_labels = labels[order[:n_pos]]
    ep = float(top_k_labels.mean())
    epr = ep / density

    auprc = float(average_precision_score(labels, scores))
    auprc_ratio = auprc / density
    auroc = float(roc_auc_score(labels, scores))

    # Directionality asymmetry: among non-reciprocal true edges (u->v) where v is also a TF
    dir_correct = 0
    dir_total = 0
    for (u, v) in true_edges:
        if u == v:
            continue
        if (v, u) not in true_edges and u in tf_map and v in tf_map:
            s_uv = abs(float(W_tg[tf_map[u], v]))
            s_vu = abs(float(W_tg[tf_map[v], u]))
            if s_uv > s_vu:
                dir_correct += 1.0
            elif s_uv == s_vu:
                dir_correct += 0.5
            dir_total += 1
    dir_acc = (dir_correct / dir_total) if dir_total > 0 else np.nan

    # Sign concordance on true signed edges
    sign_acc = np.nan
    if true_signs:
        sc = 0.0
        st = 0
        for (u, v), sgn in true_signs.items():
            if u == v or u not in tf_map or sgn == 0:
                continue
            val = float(W_tg[tf_map[u], v])
            if val * sgn > 0:
                sc += 1.0
            elif val == 0:
                sc += 0.5
            st += 1
        if st > 0:
            sign_acc = sc / st

    return {
        "epr": epr,
        "auprc_ratio": auprc_ratio,
        "auroc": auroc,
        "dir_acc": dir_acc,
        "sign_acc": sign_acc,
        "n_pos": n_pos,
        "density": density,
    }


def evaluate_perturbation_shift(pred_delta: np.ndarray, true_delta: np.ndarray, exclude_idx: list[int] | None = None, top_k: int = 50) -> dict:
    mask = np.ones(len(true_delta), dtype=bool)
    if exclude_idx:
        for idx in exclude_idx:
            if 0 <= idx < len(mask):
                mask[idx] = False
    p = np.nan_to_num(np.asarray(pred_delta, dtype=np.float64)[mask])
    t = np.nan_to_num(np.asarray(true_delta, dtype=np.float64)[mask])
    if np.std(p) < 1e-12 or np.std(t) < 1e-12:
        r = 0.0
        cos = 0.0
    else:
        r = float(np.corrcoef(p, t)[0, 1])
        cos = float(np.dot(p, t) / (np.linalg.norm(p) * np.linalg.norm(t) + 1e-12))
    k = min(top_k, len(t))
    top_idx = np.argsort(-np.abs(t))[:k]
    sign_top = float(np.mean(np.sign(p[top_idx]) == np.sign(t[top_idx])))
    r_top = float(np.corrcoef(p[top_idx], t[top_idx])[0, 1]) if (np.std(p[top_idx]) > 1e-12 and np.std(t[top_idx]) > 1e-12) else 0.0
    return {"pearson_r": r, "cosine": cos, "top50_sign_acc": sign_top, "top50_r": r_top}
