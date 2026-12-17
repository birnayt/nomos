"""Build the nomos benchmark plates from the verified benchmark result files.

Every plotted number, and every count or ranking stated in a title, is computed from the
JSON result files; nothing is typed in by hand.

Usage: python make_figures.py [results_dir] [out_dir]
(results_dir defaults to $NOMOS_RESULTS_DIR, then ./results)
"""
import json, os, sys
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D

RES = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("NOMOS_RESULTS_DIR", "./results")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))

TEAL, NAVY, GREY, GLIGHT = "#0B7A80", "#27408B", "#8A93A0", "#C9CED6"
INK, MUTED, AMBER, AMBER_BG, CORAL = "#1E1E1E", "#5B6370", "#B36A00", "#FFF3DC", "#C8453A"
HALO = [pe.withStroke(linewidth=2.5, foreground="white")]
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.labelsize": 11.5,
    "xtick.labelsize": 10.5, "ytick.labelsize": 11.5, "axes.linewidth": 0.9,
    "axes.edgecolor": "#2A2A2A", "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 3.5,
    "ytick.major.size": 0, "legend.frameon": False, "savefig.facecolor": "white",
    "pdf.fonttype": 42, "svg.fonttype": "none"})

def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)

inc = load("incumbents_dev.json")
nom = load("nomos_v1_final_dev.json")["dev"]
blind = load("blind_heldout_results.json")
sf = load("scaling_and_fdr.json")
dev = dict(nom); dev.update(inc)

OBS, PT = "nomos (obs-only)", "nomos (+pt)"
ORDER = [OBS, PT, "GRNBoost2", "PIDC", "CellOracleRidge", "Lasso", "PartialCorr", "Pearson",
         "SINCERITIES", "SCODE"]
NAME = {OBS: "nomos", PT: "nomos + pseudotime", "GRNBoost2": "GRNBoost2", "PIDC": "PIDC",
        "CellOracleRidge": "CellOracle ridge", "Lasso": "Lasso", "PartialCorr": "Partial correlation",
        "Pearson": "Pearson", "SINCERITIES": "SINCERITIES", "SCODE": "SCODE"}
COL = {m: GREY for m in ORDER}; COL[OBS] = TEAL; COL[PT] = NAVY
TASKS = list(inc["Pearson"])
CAT = {t: inc["Pearson"][t]["category"] for t in TASKS}

def panel_title(fig, x_in, y_in, letter, title, size=13.5):
    W, H = fig.get_size_inches()
    fig.text(x_in / W, y_in / H, letter, fontsize=18, fontweight="bold", color="#111111", va="baseline")
    fig.text((x_in + 0.32) / W, y_in / H, title, fontsize=size, color=INK, va="baseline")

def axes_in(fig, x, y, w, h, **kw):
    W, H = fig.get_size_inches()
    return fig.add_axes([x / W, y / H, w / W, h / H], **kw)

def method_rows(ax, methods, show=True):
    ax.set_ylim(len(methods) - 0.4, -0.6)
    ax.set_yticks(range(len(methods)))
    if show:
        ax.set_yticklabels([NAME[m] for m in methods])
        for lab, m in zip(ax.get_yticklabels(), methods):
            if m in (OBS, PT):
                lab.set_color(COL[m]); lab.set_fontweight("bold")
    else:
        ax.tick_params(labelleft=False)
    ax.spines["left"].set_visible(False)

def stack_offsets(vals, step):
    """Vertical offsets so that marks with the same value sit side by side, not on top."""
    keys = np.round(np.asarray(vals, float), 3)
    off = np.zeros(len(vals))
    for k in np.unique(keys):
        idx = np.where(keys == k)[0]
        off[idx] = (np.arange(len(idx)) - (len(idx) - 1) / 2.0) * step
    return off

def strip_rows(ax, rows, xlim, ref=None, label_above=True, step=0.13, fmt="{:.2f}", ms=8.5, valcol=None):
    """rows: list of (label, {method: value}). Grey = comparison methods, colour = nomos."""
    for i, (lab, vals) in enumerate(rows):
        ax.plot([xlim[0], valcol[0] if valcol else xlim[1]], [i, i], color="#E6E8EC", lw=0.9, zorder=1)
        if valcol:
            ax.text(valcol[1], i, fmt.format(vals[OBS]), fontsize=10.5, color=TEAL, fontweight="bold", ha="right", va="center")
        others = [(m, v) for m, v in vals.items() if m not in (OBS, PT) and v is not None]
        xs = [v for _, v in others]
        offs = stack_offsets(xs, step)
        ax.plot(xs, i + offs, "o", ms=ms - 2.5, mfc="white", mec=GREY, mew=1.3, zorder=3, clip_on=False)
        if vals.get(PT) is not None:
            ax.plot(vals[PT], i, "D", ms=ms - 0.5, color=NAVY, mec="white", mew=0.9, zorder=5, clip_on=False)
        if vals.get(OBS) is not None:
            ax.plot(vals[OBS], i, "o", ms=ms + 1.5, color=TEAL, mec="white", mew=0.9, zorder=6, clip_on=False)
        if label_above:
            ax.text(xlim[0], i - 0.40, lab, fontsize=10.8, color=INK, va="bottom", ha="left")
    if ref is not None:
        if label_above:   # short segments so the line never runs through a row label
            for i in range(len(rows)):
                ax.plot([ref, ref], [i - 0.22, i + 0.26], color="#555555", lw=0.9, ls=(0, (3, 2)), zorder=2)
        else:
            ax.plot([ref, ref], [-0.38, len(rows) - 0.5], color="#555555", lw=0.9, ls=(0, (4, 3)), zorder=2)
    ax.set_xlim(xlim[0], valcol[1] if valcol else xlim[1]); ax.set_ylim(len(rows) - 0.5, -0.85)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)

# ------------------------------------------------------------------ Figure 1
def figure1():
    fig = plt.figure(figsize=(16, 10.5))

    # ---- A: mean accuracy per development suite
    suites = [("stress", "Analytical stress tests"), ("beeline_syn", "Simulated trajectories"),
              ("beeline_cur", "Curated Boolean models"), ("beeline_real", "Real tissue, ChIP-seq truth"),
              ("perturbseq", "Real CRISPR screens")]
    def suite_best(cat):
        ts = [t for t in TASKS if CAT[t] == cat]
        mean = {m: np.mean([dev[m][t]["epr"] for t in ts]) for m in ORDER if all(t in dev[m] for t in ts)}
        return max(mean, key=mean.get)
    n_lead = sum(suite_best(c) in (OBS, PT) for c, _ in suites)
    words = ["zero", "one", "two", "three", "four", "five"]
    panel_title(fig, 0.25, 10.1, "A", f"nomos tops mean early precision in {words[n_lead]} of {words[len(suites)]} suites"
                + " (bold = suite leader)")
    x0, w, gap = 2.15, 2.42, 0.28
    for j, (cat, title) in enumerate(suites):
        ax = axes_in(fig, x0 + j * (w + gap), 7.6, w, 1.95)
        ts = [t for t in TASKS if CAT[t] == cat]
        vals = {}
        for m in ORDER:
            if all(t in dev[m] for t in ts):
                vals[m] = (np.mean([dev[m][t]["epr"] for t in ts]), np.mean([dev[m][t]["auprc_ratio"] for t in ts]))
        hi = max(max(v) for v in vals.values())
        lo = min(min(min(v) for v in vals.values()), 1.0)
        span = hi - lo
        xl = (lo - 0.06 * span, hi + 0.30 * span)
        best = max(vals, key=lambda m: vals[m][0])
        for i, m in enumerate(ORDER):
            if m not in vals:
                ax.text(1.0 + 0.03 * span, i, "not run", fontsize=9.5, color="#7A828E", style="italic", va="center")
                continue
            e, a = vals[m]
            ax.plot([1.0, e], [i, i], color=COL[m], lw=2.2 if m in (OBS, PT) else 1.6, zorder=2,
                    solid_capstyle="butt", alpha=1 if m in (OBS, PT) else 0.75)
            ax.plot(a, i, "D", ms=6.5, mfc="white", mec=COL[m], mew=1.4, zorder=3)
            ax.plot(e, i, "o", ms=9.5 if m in (OBS, PT) else 8, color=COL[m], mec="white", mew=0.8, zorder=4)
            ax.text(xl[1], i, f"{e:.2f}", fontsize=10, va="center", ha="right",
                    color=COL[m] if m in (OBS, PT) else MUTED,
                    fontweight="bold" if m == best else "normal")
        ax.axvline(1.0, color="#555555", lw=0.9, ls=(0, (4, 3)), zorder=1)
        ax.set_xlim(*xl)
        method_rows(ax, ORDER, show=(j == 0))
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
        ax.set_title(f"{title}", fontsize=11.8, color=INK, loc="left", pad=19)
        ax.text(0, 1.02, f"{len(ts)} datasets", transform=ax.transAxes, fontsize=10, color=MUTED, va="bottom")
        if j == 2:
            ax.set_xlabel("Mean fold over a random predictor (dashed line = 1, random)")
    W, H = fig.get_size_inches()
    fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=9, color=GREY, label="early precision (value at right)"),
                        Line2D([], [], marker="D", ls="", ms=6.5, mfc="white", mec=GREY, mew=1.4, label="precision-recall area"),
                        Line2D([], [], ls="", marker="", label="not run: needs cell ordering")],
               loc="lower right", bbox_to_anchor=(15.75 / W, 10.0 / H), ncol=3, fontsize=10,
               handletextpad=0.3, columnspacing=1.2, borderaxespad=0)

    # ---- B: real perturbation screens
    Bm = [OBS, "GRNBoost2", "PIDC", "CellOracleRidge", "Lasso", "PartialCorr", "Pearson"]
    sets = [("Norman 2019", "K562 activation screen", {m: dev[m]["norman_2019"] for m in Bm}, False),
            ("Adamson 2016", "K562 stress knockdown", {m: dev[m]["adamson_2016_upr"] for m in Bm}, False),
            ("Replogle 2022", "RPE1 \u00b7 held-out", {m: blind[m]["blind_replogle_rpe1"] for m in Bm}, True)]
    first_all = all(max(Bm, key=lambda m: d[m][k]) == OBS for _, _, d, _ in sets for k in ("epr", "auprc_ratio"))
    n_first = sum(all(max(Bm, key=lambda m: d[m][k]) == OBS for k in ("epr", "auprc_ratio")) for _, _, d, _ in sets)
    panel_title(fig, 0.25, 6.62, "B", "nomos ranks first on all three real CRISPR screens" if first_all
                else f"nomos ranks first on {n_first} of {len(sets)} real CRISPR screens")
    bx, bw, bgap = 2.15, 1.98, 0.26
    for j, (t1, t2, d, is_blind) in enumerate(sets):
        ax = axes_in(fig, bx + j * (bw + bgap), 4.3, bw, 1.7)
        if is_blind:
            ax.set_facecolor(AMBER_BG)
        hi = max(max(d[m]["epr"], d[m]["auprc_ratio"]) for m in Bm)
        for i, m in enumerate(Bm):
            ax.barh(i, d[m]["epr"], height=0.62, color=COL[m] if m == OBS else GLIGHT, zorder=2)
            ax.plot(d[m]["auprc_ratio"], i, "D", ms=6.5, mfc="white", mec=TEAL if m == OBS else "#59616D", mew=1.4, zorder=4)
            if m in ("GRNBoost2", "PIDC"):
                fold = d[OBS]["epr"] / d[m]["epr"]
                ax.text(max(d[m]["epr"], d[m]["auprc_ratio"]) + 0.05 * hi, i, f"{fold:.1f}\u00d7 lower",
                        fontsize=10, color=AMBER, va="center", fontweight="bold")
        x_val = d[OBS]["epr"] - 0.03 * hi   # value sits at the bar end, or left of the diamond if they would collide
        if d[OBS]["auprc_ratio"] > x_val - 0.27 * hi:
            x_val = d[OBS]["auprc_ratio"] - 0.06 * hi
        ax.text(x_val, 0, f"{d[OBS]['epr']:.2f}", color="white", fontsize=10.5,
                fontweight="bold", va="center", ha="right", zorder=5)
        ax.axvline(1.0, color="#555555", lw=0.9, ls=(0, (4, 3)), zorder=3)
        ax.set_xlim(0, hi * 1.12)
        method_rows(ax, Bm, show=(j == 0))
        ax.set_title(t1, fontsize=11.8, loc="left", pad=19, color=AMBER if is_blind else INK,
                     fontweight="bold" if is_blind else "normal")
        ax.text(0, 1.02, t2, transform=ax.transAxes,
                fontsize=9.8, color=AMBER if is_blind else MUTED, va="bottom")
        if j == 1:
            ax.set_xlabel("Fold over random.  Bar: early precision \u00b7 \u25c7: precision-recall area\n"
                          "Networks fitted on unperturbed control cells only", labelpad=5)

    # ---- C: blind held-out sets
    def blind_first(task, key):
        """True when a nomos variant holds the strict top value on a held-out set."""
        vals = {m: blind[m][task][key] for m in ORDER if task in blind[m]}
        top = max(vals.values())
        leaders = [m for m, v in vals.items() if np.isclose(v, top)]
        return all(m in (OBS, PT) for m in leaders)
    rep_e, rep_a = blind_first("blind_replogle_rpe1", "epr"), blind_first("blind_replogle_rpe1", "auprc_ratio")
    bfc_e, bfc_a = blind_first("dyn-BFC-2000-1", "epr"), blind_first("dyn-BFC-2000-1", "auprc_ratio")
    wins = []
    if rep_e and rep_a:
        wins.append("Replogle screen")
    elif rep_e or rep_a:
        wins.append("Replogle " + ("early precision" if rep_e else "precision-recall area"))
    if bfc_e and bfc_a:
        wins.append("dyn-BFC")
    elif bfc_e or bfc_a:
        wins.append("dyn-BFC " + ("early precision" if bfc_e else "precision-recall area"))
    panel_title(fig, 8.95, 6.62, "C", "Held-out: first on " + " and ".join(wins) if wins
                else "Held-out sets: no first places")
    rows_def = [("dyn-BFC-2000-1", "Simulated bifurcation (dyn-BFC)"), ("mCAD-2000-1", "Cortical area model (mCAD)"),
                ("mCAD-2000-1-50", "mCAD, 50% dropout"), ("mCAD-2000-1-70", "mCAD, 70% dropout"),
                ("blind_real_hHep", "Human hepatocytes (hHep)"), ("blind_real_mHSC-GM", "Mouse blood, myeloid (mHSC-GM)"),
                ("blind_real_mESC_ChIP", "Mouse ES cells, ChIP-seq truth"),
                ("blind_real_mESC_LOFGOF", "Mouse ES cells, knockout truth"),
                ("blind_replogle_rpe1", "Replogle 2022 RPE1 screen")]
    cx, cw, cgap = 11.75, 1.82, 0.3
    for j, (key, xlabel) in enumerate([("epr", "Early precision ratio"), ("auprc_ratio", "Precision-recall area ratio")]):
        ax = axes_in(fig, cx + j * (cw + cgap), 4.3, cw, 1.95)
        rows = [(lab, {m: blind[m][t][key] if t in blind[m] else None for m in ORDER}) for t, lab in rows_def]
        allv = [v for _, d in rows for v in d.values() if v is not None]
        xl = (min(allv) - 0.15, max(allv) + 0.15)
        strip_rows(ax, rows, xl, ref=1.0, label_above=False, step=0.17, ms=7.5)
        ax.set_ylim(len(rows) - 0.4, -0.6)
        ax.set_xlabel(xlabel)
        ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(1))
        if j == 0:
            ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=10.8)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=10, color=TEAL, mec="white", label="nomos"),
                        Line2D([], [], marker="D", ls="", ms=8, color=NAVY, mec="white", label="nomos + pseudotime"),
                        Line2D([], [], marker="o", ls="", ms=6.5, mfc="white", mec=GREY, mew=1.3, label="each comparison method"),
                        Line2D([], [], ls=(0, (4, 3)), color="#555555", lw=0.9, label="random")],
               loc="lower left", bbox_to_anchor=(9.3 / W, 3.42 / H), ncol=4, fontsize=10.5,
               handletextpad=0.2, columnspacing=1.4, borderaxespad=0)
    fig.text(9.27 / W, 6.36 / H, f"Held-out sets (first blind on v1.0.0; re-scored on v{blind['version']})", fontsize=9.6, color=AMBER, va="baseline")

    # ---- D: edge direction
    traj = [t for t in TASKS if CAT[t] in ("beeline_syn", "beeline_cur", "beeline_real")]
    dm = {m: np.mean([dev[m][t]["dir_acc"] for t in traj]) for m in ORDER}
    d_best = max(dm, key=dm.get)
    fb_val = dev[OBS]["stress_neg_feedback"]["dir_acc"]
    if dm[PT] > dm[OBS]:
        d_title = f"Cell ordering lifts direction accuracy ({dm[OBS]:.2f} to {dm[PT]:.2f})"
        ahead = sorted((m for m in ORDER if m not in (OBS, PT) and dm[m] > dm[PT]), key=dm.get, reverse=True)
        if len(ahead) == 1:
            d_title += f", second to {NAME[ahead[0]]}"
        elif ahead:
            d_title += f", still behind {NAME[d_best]}"
    else:
        d_title = "Cell ordering does not lift direction accuracy"
    panel_title(fig, 0.25, 3.0, "D", d_title)
    ax = axes_in(fig, 2.15, 0.85, 2.1, 1.8)
    for i, m in enumerate(ORDER):
        ax.plot([0.5, dm[m]], [i, i], color=COL[m], lw=2.2 if m in (OBS, PT) else 1.6, alpha=1 if m in (OBS, PT) else 0.75)
        ax.plot(dm[m], i, "D" if m == PT else "o", ms=8.5 if m in (OBS, PT) else 7, color=COL[m], mec="white", mew=0.8, zorder=4)
        if m in (OBS, PT, d_best):
            side = 1 if dm[m] >= 0.5 else -1
            ax.text(dm[m] + side * 0.02, i, f"{dm[m]:.2f}", fontsize=10, va="center", ha="left" if side > 0 else "right",
                    color=COL[m] if m in (OBS, PT) else MUTED, fontweight="bold" if m in (OBS, PT) else "normal")
    ax.axvline(0.5, color="#555555", lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.set_xlim(min(0.45, min(dm.values()) - 0.085), max(dm.values()) + 0.065)
    method_rows(ax, ORDER); ax.tick_params(axis="y", labelsize=10.5)
    ax.set_xlabel(f"Mean direction accuracy,\n{len(traj)} trajectory datasets")

    ax = axes_in(fig, 4.95, 0.85, 3.3, 1.8)
    fb = [("stress_neg_feedback", "Negative-feedback loop"), ("dyn-LI-2000-1", "Linear cascade (dyn-LI)"),
          ("VSC-2000-1", "Spinal cord model (VSC)")]
    rows = [(lab, {m: dev[m][t]["dir_acc"] if t in dev[m] else None for m in ORDER}) for t, lab in fb]
    lo = min(v for _, d in rows for v in d.values() if v is not None)
    x_lo = min(0.3, np.floor(lo * 5) / 5 - 0.04)
    strip_rows(ax, rows, (x_lo, 1.04), ref=0.5, step=0.15, valcol=(1.06, 1.2))
    ax.set_xticks([t for t in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0) if t >= x_lo]); ax.spines["bottom"].set_bounds(x_lo, 1.04)
    ax.set_xlabel("Direction accuracy, three feedback-rich\nnetworks (nomos value at right; 0.5 = coin flip)")

    # ---- E: perturbation prediction
    Em = [OBS, "CellOracleRidge", "Lasso", "PartialCorr", "PIDC", "GRNBoost2", "Pearson"]
    syn_first = max(Em, key=lambda m: dev[m]["stress_epistasis_and_or"]["pert"]["epistasis_r"]) == OBS
    nk_keys = ("single_r", "double_r", "epistasis_r")
    nk_first = sum(max(Em, key=lambda m: dev[m]["norman_2019"]["pert"][k]) == OBS for k in nk_keys)
    if syn_first and nk_first == len(nk_keys):
        e_title = "In-silico perturbations lead synthetic epistasis and Norman shifts"
    elif syn_first:
        e_title = f"In-silico perturbations lead synthetic epistasis; {nk_first} of {len(nk_keys)} Norman shifts"
    else:
        e_title = f"In-silico perturbations: first on {nk_first} of {len(nk_keys)} Norman shift measures"
    panel_title(fig, 8.95, 3.0, "E", e_title)
    ax = axes_in(fig, 10.6, 0.85, 1.9, 1.8)
    ev = {m: dev[m]["stress_epistasis_and_or"]["pert"]["epistasis_r"] for m in Em}
    for i, m in enumerate(Em):
        ax.barh(i, ev[m], height=0.62, color=TEAL if m == OBS else GLIGHT, zorder=2)
        ax.text(max(ev[m], 0) + 0.012, i, f"{ev[m]:+.3f}", fontsize=10, va="center",
                ha="left", color=TEAL if m == OBS else MUTED,
                fontweight="bold" if m == OBS else "normal")
    ax.axvline(0, color="#2A2A2A", lw=0.9)
    ax.set_xlim(-0.08, 0.42)
    method_rows(ax, Em); ax.tick_params(axis="y", labelsize=10.5)
    ax.set_xlabel("Non-additive effect, predicted\nvs true, r (synthetic network)")

    ax = axes_in(fig, 13.3, 0.85, 2.45, 1.8)
    nk = [("single_r", "Single-gene shift"), ("double_r", "Two-gene shift"), ("epistasis_r", "Non-additive part")]
    rows = [(lab, {m: dev[m]["norman_2019"]["pert"][k] for m in Em}) for k, lab in nk]
    strip_rows(ax, rows, (0.0, 0.24), step=0.15, valcol=(0.246, 0.292), fmt="{:.3f}")
    ax.set_xticks([0, 0.1, 0.2]); ax.spines["bottom"].set_bounds(0, 0.24)
    n_top = sum(max(v, key=v.get) == OBS for _, v in rows)
    ax.set_xlabel("Norman 2019, PR\u2192CP10K rollout:\nr with measured shifts\n"
                  + (f"(nomos first on all {len(rows)})" if n_top == len(rows) else f"(nomos first on {n_top} of {len(rows)})"),
                  fontsize=10.8)

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig1_nomos_benchmark_plate.{ext}"), dpi=300)
    plt.close(fig)

# ------------------------------------------------------------------ Figure 2
def figure2():
    fig = plt.figure(figsize=(17.9, 8.0))
    TY, AH = 7.52, 6.05   # title baseline and axes height, inches
    W, H = fig.get_size_inches()
    sc = sf["scaling"]
    def kind(name):
        """Result-file method name -> series key (nomos runs are tagged by device)."""
        if name.startswith("nomos"):
            return "nomos_gpu" if "GPU" in name.upper() else "nomos_cpu"
        return name
    def series(method, key="time_s"):
        pts = sorted((r["N"], r[key]) for r in sc if kind(r["method"]) == method and key in r)
        return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    cells_fmt = mpl.ticker.FuncFormatter(lambda v, _: {1e4: "10k", 5e4: "50k", 2.5e5: "250k", 1e6: "1M"}.get(v, ""))

    # ---- A runtime
    xg, yg = series("GRNBoost2"); xn, yn = series("nomos_gpu"); xc, yc = series("nomos_cpu")
    panel_title(fig, 0.3, TY, "A", (f"One million cells in {yn[-1]:.1f} seconds on one GPU" if yn[-1] < 60
                                   else f"One million cells in {yn[-1] / 60:.1f} minutes on one GPU"), size=12)
    ax = axes_in(fig, 1.05, 0.95, 5.0, AH)
    # the two 50k end marks nearly coincide: draw the comparison's as an open square around the other
    same50 = xc[-1] == xg[-1] and abs(np.log10(yg[-1] / yc[-1])) < 0.05
    if same50:
        ax.plot(xg[-1], yg[-1], "s", ms=13, mfc="white", mec="#59616D", mew=1.6, zorder=2.5, clip_on=False)
    styles = [("GRNBoost2", "#59616D", "s", 1.8), ("nomos_cpu", NAVY, "D", 2.2), ("nomos_gpu", TEAL, "o", 2.8),
              ("PIDC", GREY, "^", 1.6), ("CellOracleRidge", GREY, "v", 1.6)]
    for key, c, mk, lw in styles:
        x, y = series(key)
        ax.plot(x, y, marker=mk, color=c, lw=lw, ms=8 if key.startswith("nomos") else 7, mec="white", mew=0.8,
                markevery=(list(range(len(x) - 1)) if key == "GRNBoost2" and same50 else None),
                zorder=5 if key == "nomos_gpu" else 3, clip_on=False)
    cpu_threads = {r.get("threads") for r in sc if kind(r["method"]) == "nomos_cpu"}
    cpu_label = f"nomos ({cpu_threads.pop()} CPU threads)" if len(cpu_threads) == 1 and None not in cpu_threads else "nomos (CPU)"
    # line-start labels in a left gutter, each level with its own first mark
    close = abs(np.log10(yg[0] / yc[0])) < 0.12   # first marks nearly level: stack the two gutter labels
    up = yg[0] >= yc[0]
    ax.text(xg[0] * 0.86, yg[0] * ((1.14 if up else 0.88) if close else 1), "GRNBoost2 (16 cores)", color="#59616D",
            fontsize=10.4, ha="right", va=("bottom" if up else "top") if close else "center")
    ax.text(xc[0] * 0.86, yc[0] * ((0.88 if up else 1.14) if close else 1), cpu_label, color=NAVY,
            fontsize=10.4, fontweight="bold", ha="right", va=("top" if up else "bottom") if close else "center")
    ax.text(xn[-1] * 0.9, yn[-1] * 1.12, f"{yn[-1]:.1f} s", color=TEAL, fontsize=11, fontweight="bold", ha="right", va="bottom")
    for xi, yi in zip(xn[:-1], yn[:-1]):
        ax.text(xi * 1.12, yi * 0.84, f"{yi:.1f} s", color=TEAL, fontsize=10, ha="left", va="top", path_effects=HALO)
    ax.text(1.4e6, np.sqrt(yn[0] * yn[1]) * 0.95, "nomos (one H100 GPU)", color=TEAL, fontsize=11, fontweight="bold", ha="right", va="top")
    for key, lab in (("PIDC", "PIDC (GPU)"), ("CellOracleRidge", "CellOracle ridge")):
        x, y = series(key)
        ax.text(x[-1] * 1.18, y[-1], lab, color=MUTED, fontsize=10.8, va="center", ha="left")
    i50 = list(xn).index(50000); xa = 5e4 * 1.3
    ax.annotate("", xy=(xa, yn[i50]), xytext=(xa, yg[-1]),
                arrowprops=dict(arrowstyle="<->", color=AMBER, lw=1.3, shrinkA=0, shrinkB=0))
    for yy in (yg[-1], yn[i50]):   # bracket ticks from each 50k mark to the arrow
        ax.plot([5e4 * 1.09, xa * 1.06], [yy, yy], color=AMBER, lw=0.9)
    # label sits above the bracket's top end, in the empty band over every line
    ax.text(xa * 0.97, max(yg[-1], yc[-1]) * 1.3, f"GRNBoost2\n{yg[-1] / yn[i50]:.1f}\u00d7 slower\nat 50k cells",
            color=AMBER, fontsize=11, fontweight="bold", ha="left", va="bottom", linespacing=1.25)
    if same50:   # two stacked end values, up and to the left of the shared mark, clear of both lines
        hi_first = yc[-1] >= yg[-1]
        top = (f"{yc[-1]:.1f} s", NAVY, "bold") if hi_first else (f"{yg[-1]:.1f} s", "#59616D", "normal")
        bot = (f"{yg[-1]:.1f} s", "#59616D", "normal") if hi_first else (f"{yc[-1]:.1f} s", NAVY, "bold")
        y_end = max(yc[-1], yg[-1])
        for (txt, c, wgt), fy in ((top, 2.05), (bot, 1.55)):
            ax.text(xc[-1] * 0.93, y_end * fy, txt, color=c, fontsize=10, fontweight=wgt, ha="right", va="center")
    else:
        ax.text(xc[-1] * 1.07, yc[-1] * 0.58, f"{yc[-1]:.0f} s", color=NAVY, fontsize=10, ha="right", va="top")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(2.6e2, 1.5e6); ax.set_ylim(0.15, 1000)
    ax.set_xticks([1e4, 5e4, 2.5e5, 1e6]); ax.xaxis.set_major_formatter(cells_fmt); ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_yticks([1, 10, 100, 1000]); ax.set_yticklabels(["1 s", "10 s", "100 s", "1,000 s"]); ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.tick_params(axis="y", length=3.5)
    ax.set_xlabel("Cells (2,000 genes, 150 regulators; log scale)")
    ax.set_ylabel("Wall-clock time (log scale)")
    ax.text(0.0, 1.03, "Matched rank-6 sparse CSR inputs; comparisons timed to 50k", transform=ax.transAxes, fontsize=10, color=MUTED)

    # ---- B memory
    vram = series("nomos_gpu", "peak_vram_mb")[1] / 1000.0
    panel_title(fig, 6.75, TY, "B", f"GPU memory stays under {np.ceil(vram.max() * 10) / 10:.1f} GB", size=12)
    ax = axes_in(fig, 7.5, 0.95, 2.45, AH)
    x, y = series("nomos_gpu", "peak_vram_mb"); y = y / 1000.0
    ax.fill_between(x, 0, y, color=TEAL, alpha=0.10, lw=0)
    ax.plot(x, y, "-o", color=TEAL, lw=2.6, ms=9, mec="white", mew=0.9, clip_on=False, zorder=4)
    y_top = 1.5 if y.max() < 1.2 else np.ceil(y.max() * 1.6)
    u = y_top / 30.0   # one label offset unit
    if len({f"{v:.2f}" for v in y}) == 1:      # perfectly flat: one label for the whole line
        ax.text(np.sqrt(x[0] * x[-1]), y[0] + 1.2 * u, f"{y[0]:.2f} GB at every size",
                color=TEAL, fontsize=10.8, fontweight="bold", ha="center", va="bottom")
    elif len({f"{v:.2f}" for v in y[1:]}) == 1:
        ax.text(x[0], y[0] + 1.1 * u, f"{y[0]:.2f}", color=TEAL, fontsize=10.8, fontweight="bold", ha="left", va="bottom")   # one label for a flat run of identical readings
        ax.text(np.sqrt(x[1] * x[-1]), y[1] + 1.2 * u, f"~{np.mean(y[1:]):.2f} GB\nat every larger size",
                color=TEAL, fontsize=10.8, fontweight="bold", ha="center", va="bottom", linespacing=1.3)
    else:
        ax.text(x[0], y[0] + 1.1 * u, f"{y[0]:.2f}", color=TEAL, fontsize=10.8, fontweight="bold", ha="left", va="bottom")
        for k, (xi, yi) in enumerate(zip(x[1:], y[1:])):   # unit once, on the last label
            last = k == len(x) - 2
            below = last and yi < y[-2]            # a falling last segment: label under the mark, clear of the line
            ax.text(xi, yi - 1.2 * u if below else yi + 1.1 * u, f"{yi:.2f}" + (" GB" if last else ""), color=TEAL,
                    fontsize=10.8, fontweight="bold", ha="center", va="top" if below else "bottom")
    ax.set_xscale("log"); ax.set_xlim(7e3, 2.2e6); ax.set_ylim(0, y_top)
    ax.set_xticks([1e4, 5e4, 2.5e5, 1e6]); ax.xaxis.set_major_formatter(cells_fmt); ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.tick_params(axis="y", length=3.5)
    ax.set_xlabel("Cells (log scale)"); ax.set_ylabel("Peak GPU memory, nomos (GB)")
    ax.text(0.0, 1.03, "Cells are streamed in fixed-size blocks", transform=ax.transAxes, fontsize=10, color=MUTED)
    atlas = [r for r in sf.get("flagship_atlas_scale", []) if "peak_vram_gb" in r and "log1p" not in r["mode"] and "pseudotime" not in r["mode"]]
    if atlas:   # the largest full-transcriptome run, stated as a note (different problem size, so not on the curve)
        big = max(atlas, key=lambda r: r["G"] * r["T"] * r["N"])
        ax.text(0.5, 0.30, "Full-transcriptome run", transform=ax.transAxes, fontsize=10, color=MUTED, ha="center", va="bottom")
        ax.text(0.5, 0.285, f"{big['N'] // 1000}k cells \u00d7 {big['G'] // 1000}k genes\n\u00d7 {big['T']:,} regulators:", transform=ax.transAxes,
                fontsize=10.4, color=INK, ha="center", va="top", linespacing=1.3)
        ax.text(0.5, 0.165, f"{big['peak_vram_gb']:.2f} GB peak", transform=ax.transAxes, fontsize=11.5, color=TEAL,
                fontweight="bold", ha="center", va="top")

    # ---- C calibration
    ax = axes_in(fig, 14.95, 0.95, 2.3, AH)
    f = sf["fdr"]
    g, p, dg, n = f["pure_gaussian_null"], f["poisson_nb_lib_null"], f["dominant_gene_nb_null"], f["norman_2019_nulls"]
    ms = f["multiseed_cate_rr"]
    def null_row(label, r):
        return (label, r["empirical_fpr_0.05"], None, f"{r['selected_at_0.05']} of {r['n_candidates']:,} candidate edges called", TEAL)
    def shuffled_row(label, key, tail):
        seeds = n[f"{key}_selected_5seeds"]
        clean = sum(v == 0 for v in seeds)
        if clean == len(seeds):
            note = f"0 of {n['n_candidates']:,} called on {clean} of {len(seeds)} seeds{tail}"
        else:
            note = f"{min(seeds)}-{max(seeds)} of {n['n_candidates']:,} called across {len(seeds)} seeds{tail}"
        return (label, n[f"{key}_fpr_0.05"], None, note, TEAL if n[f"{key}_fpr_0.05"] <= 0.05 else CORAL)
    def multiseed_row(label, r):
        v = r["mean_fdr"]
        rng_pair = (r["min_fdr"], r["max_fdr"])
        tt_note = " (0 TF\u2013TF)" if r.get("max_tf_tf_fp") == 0 else ""
        note = f"{r['n_seeds']}-seed mean; range {r['min_fdr']:.3f}\u2013{r['max_fdr']:.3f}{tt_note}; recall {r['mean_recall']:.2f}"
        return (label, v, rng_pair, note, TEAL if v < 0.10 else AMBER if v < 0.25 else CORAL)
    epi_clean = not any(n["all_genes_shuffled_R_epi_5seeds"])
    cm = f["stress_confounded_master"]["alpha_0.05"]
    v11_fdr = f["v110_stress_confounded_fdr"]
    dc = ms["deep_counts_unconf_30k"]
    nulls = [null_row("Gaussian noise, no true edges", g),
             null_row("Count noise, shared sequencing depth", p),
             null_row("Count noise, three dominant genes", dg),
             shuffled_row("Norman 2019, every gene shuffled", "all_genes_shuffled",
                          "; no epistasis calls" if epi_clean else ""),
             shuffled_row("Norman 2019, only regulators shuffled", "tf_shuffled",
                          f" vs {n['real_selected_0.05']:,} real")]
    truths = [multiseed_row("Skewed-regulator network (32k cells)", ms["skewed_gamma_unconf_32k"]),
              multiseed_row("Strong hidden factors, continuous (30k)", ms["cont_strong_hidden_30k"]),
              multiseed_row("Strong hidden factors, shallow counts (30k)", ms["shallow_strong_hidden_30k"]),
              ("80% hidden confounding, dense (4k)", cm["empirical_fdr"], None,
               f"{cm['selected'] - cm['tp']} of {cm['selected']} calls false (v1.1 FDP: {v11_fdr:.2f}); recall {cm['recall']:.2f}", CORAL)]
    c_head = "Zero calls on nulls" if all(r[1] == 0 for r in nulls) else "Null calls stay rare"
    near = [ms[k]["mean_fdr"] for k in ("skewed_gamma_unconf_32k", "cont_strong_hidden_30k")]
    panel_title(fig, 10.45, TY, "C", c_head + (f"; skewed & continuous hidden-factor FDP {min(near):.2f}\u2013{max(near):.2f}"
                                               if max(near) < 0.10 else "; FDP rises above 0.10 on true networks"), size=12)
    ys = list(range(len(nulls))) + [len(nulls) + 0.75 + k for k in range(len(truths))]
    y_sep, y_end = len(nulls) - 0.42, ys[-1] + 0.45
    lab_tr = mpl.transforms.blended_transform_factory(fig.transFigure, ax.transData)
    x_lab = 10.77 / W
    ax.fill_betweenx([-0.55, y_end], 0, 0.05, color="#EEF1F4", lw=0, zorder=0)
    ax.plot([0.05, 0.05], [-0.55, y_end], color="#555555", lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.text(0.05, 1.012, "nominal 0.05", transform=ax.get_xaxis_transform(), fontsize=10, color=MUTED, ha="center", va="bottom")
    for y, (lab, v, rng_pair, note, c) in zip(ys, nulls + truths):
        ax.text(x_lab, y - 0.04, lab, transform=lab_tr, fontsize=11, color=INK, va="bottom", ha="left")
        ax.text(x_lab, y + 0.07, note, transform=lab_tr, fontsize=9.8, color=MUTED if c == TEAL else c, va="top", ha="left")
        ax.plot([0, v], [y, y], color=c, lw=2.4, solid_capstyle="butt", zorder=3)
        if rng_pair is not None:
            ax.plot([rng_pair[0], rng_pair[1]], [y, y], color=c, lw=4.5, alpha=0.35, solid_capstyle="round", zorder=2)
        ax.plot(v, y, "o", ms=10, color=c, mec="white", mew=0.9, zorder=4, clip_on=False)
        txt = "0" if v == 0 else f"{v:.5f}" if v < 0.001 else f"{v:.3f}" if v < 0.1 else f"{v:.2f}"
        ax.text(0.85, y, txt, fontsize=11.5, color=c, fontweight="bold", va="center", ha="right", zorder=5)
    ax.plot([x_lab, 17.25 / W], [y_sep, y_sep], transform=lab_tr, color="#B9BEC6", lw=0.8, ls=":", clip_on=False)
    ax.text(x_lab, y_sep + 0.1, "TRUE NETWORKS (CATE-RR): MULTI-SEED FDP", transform=lab_tr, fontsize=8.6,
            color=MUTED, va="top", ha="left")
    ax.text(x_lab, ys[-1] + 0.78,
            f"Deep nonlinear counts (30k: {dc['mean_fdr']:.2f}, {dc['min_fdr']:.2f}\u2013{dc['max_fdr']:.2f}) & dense 80% confounding remain above 0.05.",
            transform=lab_tr, fontsize=9.7, color=CORAL, style="italic", va="center", ha="left")
    ax.set_xlim(0, 0.85); ax.set_ylim(ys[-1] + 1.05, -0.55)
    ax.set_xticks([0, 0.2, 0.4, 0.6]); ax.spines["bottom"].set_bounds(0, 0.6)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlabel(f"Fraction of null edges called (rows 1\u2013{len(nulls)})\nor false discovery proportion (rows {len(nulls) + 1}\u2013{len(ys)})")

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig2_nomos_scaling_calibration.{ext}"), dpi=300)
    plt.close(fig)

if __name__ == "__main__":
    figure1(); figure2()
