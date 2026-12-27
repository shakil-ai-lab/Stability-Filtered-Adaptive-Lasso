"""Figures 1-4 of the paper (static PNGs for print, light background).

Colour roles: SFAL is always blue (categorical slot 1); other methods are gray in
highlight charts, or orange / aqua (slots 2-3) when each needs its own identity.
Text stays in neutral inks; legends plus axis labels carry identity.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import config as C  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, INK, INK2, GRID = "#b4b4b4", "#191919", "#666666", "#e7e7e7"

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def _save(fig, name):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = C.FIG_DIR / name
    fig.savefig(path)
    plt.close(fig)
    return path


def fig1_frequencies(freq_ss, freq_sfal, truth, tau_ss, tau_sfal, dataset=""):
    """Selection frequencies on one dataset: stability selection vs SFAL."""
    p = len(truth)
    x = np.arange(1, p + 1)
    colors = [BLUE if t else GRAY for t in truth]
    fig, axes = plt.subplots(2, 1, figsize=(7, 4.6), sharex=True)
    for ax, f, tau, title in ((axes[0], freq_ss, tau_ss, "Stability Selection"),
                              (axes[1], freq_sfal, tau_sfal, "SFAL (proposed)")):
        ax.bar(x, f, color=colors, width=0.62, edgecolor="white", linewidth=0.8)
        ax.axhline(tau, color=INK, ls="--", lw=0.9)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Frequency")
        ax.set_title(f"{title}, threshold {tau:.2f}", loc="left", fontsize=9, color=INK)
        ax.grid(axis="x", visible=False)
    axes[1].set_xticks(x[::3])
    axes[1].set_xlabel("Feature number")
    h = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=GRAY)]
    axes[0].legend(h, ["True feature", "Irrelevant feature"], loc="upper right",
                   ncol=2, bbox_to_anchor=(1, 1.28))
    fig.suptitle(f"Selection frequencies ({dataset})" if dataset else None, y=1.02, fontsize=9)
    return _save(fig, "fig1_selection_frequencies.png")


def fig2_f1_bars(summary):
    """summary: DataFrame indexed by (condition, method) with column F1."""
    methods = ["SFAL", "Stability Selection", "Adaptive Lasso", "Lasso-1SE",
               "Lasso-BIC", "Lasso-CV", "Elastic Net"]
    fig, axes = plt.subplots(1, 3, figsize=(8.5, 3), sharey=True)
    for ax, (cond, rho) in zip(axes, C.BENCH_LEVELS.items()):
        vals = [summary.loc[(cond, m), "F1"] for m in methods]
        y = np.arange(len(methods))[::-1]
        ax.barh(y, vals, color=[BLUE if m == "SFAL" else GRAY for m in methods], height=0.62)
        for yi, v in zip(y, vals):
            ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=7.5, color=INK)
        ax.set_yticks(y, methods)
        ax.set_xlim(0, 1.12)
        ax.set_xlabel("Mean F1")
        ax.set_title(f"\u03c1 = {rho}", loc="left", fontsize=9)
        ax.grid(axis="y", visible=False)
    return _save(fig, "fig2_benchmark_f1.png")


def fig3_precision_recall(summary):
    """summary: DataFrame indexed by (setting, method) with precision, recall."""
    settings = [s for s, _ in C.STRESS_SETTINGS]
    order = ["n = 50", "n = 100", "Reference", "n = 500"] + [s for s in settings if s not in
                                                            ("n = 50", "n = 100", "Reference", "n = 500")]
    styles = [("SFAL", BLUE, "o", "SFAL (proposed)"),
              ("Stability Selection", ORANGE, "s", "Stability Selection"),
              ("Adaptive Lasso", AQUA, "^", "Adaptive Lasso")]
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2), sharey=True)
    y = np.arange(len(order))[::-1]
    for ax, metric in zip(axes, ["precision", "recall"]):
        for k, (m, col, mk, lab) in enumerate(styles):
            v = [summary.loc[(s, m), metric] for s in order]
            ax.scatter(v, y + (1 - k) * 0.12, color=col, marker=mk, s=42, label=lab,
                       edgecolor="white", linewidth=1, zorder=3)
        ax.set_title(metric.capitalize(), loc="left", fontsize=9)
        ax.set_yticks(y, order)
        ax.grid(axis="y", visible=False)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.08), ncol=3)
    return _save(fig, "fig3_stress_precision_recall.png")


def fig4_threshold(taus, f1_sfal, f1_ss, tau_sfal, tau_ss):
    taus, f1_sfal, f1_ss = (np.asarray(v, float) for v in (taus, f1_sfal, f1_ss))
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.plot(taus, f1_sfal, color=BLUE, lw=2, marker="o", ms=5, label="SFAL (proposed)")
    ax.plot(taus, f1_ss, color=ORANGE, lw=2, marker="s", ms=5, label="Stability Selection")
    for t, xs, ys in ((tau_sfal, taus, f1_sfal), (tau_ss, taus, f1_ss)):
        i = int(np.argmin(np.abs(np.asarray(xs) - t)))
        ax.scatter([xs[i]], [ys[i]], s=180, facecolor="none", edgecolor=INK, lw=1, zorder=4)
    ax.set_xlabel("Threshold \u03c4")
    ax.set_ylabel("Mean F1")
    ax.legend(loc="lower right")
    return _save(fig, "fig4_threshold_sensitivity.png")
