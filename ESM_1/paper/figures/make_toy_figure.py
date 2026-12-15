"""Reconstruct the representative two-dimensional example in archived Figure 3 using the run_toy random draw order, noise 0.3 and C_reg 1. Compare recall against stored values before interpreting the figure."""
import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1]
sys.path.insert(0, str(HERE.parents[1] / "src"))
from sklearn.linear_model import LogisticRegression  # noqa: E402

from memprobe.formulas import FormulaSet  # noqa: E402
from memprobe.manifest import derive_seed  # noqa: E402
from memprobe.toy import _inputs, _pairs  # noqa: E402

NOISE, CREG, N, REP, SEED = 0.3, 1.0, 256, 0, 20260922
INK, MUTED, GRID = "#1a1a1a", "#55534e", "#e4e3df"
SWITCH, MMC = "#b9b6ae", "#1f5fa8"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.linewidth": 0.6, "axes.edgecolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "pdf.fonttype": 42, "savefig.dpi": 400,
})


def rerun(cond):
    """Repeat one run_toy replicate in its original draw order."""
    F = FormulaSet()
    rng = np.random.default_rng(derive_seed("toy", SEED, cond, NOISE, CREG, N, REP))
    cal = _inputs(F, _pairs(F, 250, 125, 125, cond, rng), NOISE, rng)
    test = _inputs(F, _pairs(F, 1000, 500, 500, cond, rng), NOISE, rng)
    fits = {}
    for probe, (nt, nmm, ngg) in (("A", (N, 0, 0)), ("C", (N // 2, N // 4, N // 4))):
        X, y, _ = _inputs(F, _pairs(F, nt, nmm, ngg, cond, rng), NOISE, rng)
        clf = LogisticRegression(C=CREG, solver="lbfgs", max_iter=5000, tol=1e-8).fit(X, (y > 0).astype(int))
        w, b = clf.coef_[0], clf.intercept_[0]
        thr = F.threshold_at_fpr(F.probe_score(cal[0], w, b)[cal[1] < 0], 0.05)
        pred = F.decide_positive(F.probe_score(test[0], w, b), thr["threshold_kind"], thr["threshold_value"])
        fits[probe] = (w, b, thr["threshold_value"], float(pred[test[2] == "MM"].mean()))
    return test, fits


def stored(path, **keys):
    with open(path, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if all(float(r[k]) == v if k != "condition" and k != "probe"
                                                    else r[k] == v for k, v in keys.items())]


fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), sharey=True)
rng_plot = np.random.default_rng(7)
for ax, cond, tag, axis_name in ((axes[0], "failure", "(a)", "first"), (axes[1], "success", "(b)", "second")):
    (X, y, pt), fits = rerun(cond)
    means = {}
    for probe in ("A", "C"):
        row = stored(ROOT / "reports/toy/toy_results.csv", condition=cond, noise=NOISE, C_reg=CREG,
                     N_train_pairs=N, rep=REP, probe=probe)
        assert len(row) == 1 and abs(float(row[0]["mm_recall"]) - fits[probe][3]) < 1e-12, (cond, probe)
        summ = stored(ROOT / "reports/toy/toy_summary.csv", condition=cond, noise=NOISE, C_reg=CREG,
                      N_train_pairs=N, probe=probe)
        means[probe] = 100 * float(summ[0]["mm_recall_mean"])
    show = rng_plot.choice(len(X), 600, replace=False)
    for kind, mk, face, edge, size in (("T+", "^", SWITCH, SWITCH, 9), ("T-", "v", SWITCH, SWITCH, 9),
                                        ("MM", "o", MMC, MMC, 11), ("GG", "o", "white", MMC, 11)):
        if kind.startswith("T"):
            m = (pt[show] == "T") & ((y[show] > 0) == (kind == "T+"))
        else:
            m = pt[show] == kind
        ax.scatter(X[show][m, 0], X[show][m, 1], s=size, marker=mk, facecolors=face, edgecolors=edge,
                   linewidths=0.6, zorder=2 if kind.startswith("T") else 3)
    xs = np.array([-2.5, 2.5])
    for probe, ls in (("A", (0, (3, 2))), ("C", "-")):
        w, b, t, _ = fits[probe]
        if abs(w[1]) > abs(w[0]):
            ax.plot(xs, (t - b - w[0] * xs) / w[1], color=INK, lw=1.1, ls=ls, zorder=4)
        else:
            ax.plot((t - b - w[1] * xs) / w[0], xs, color=INK, lw=1.1, ls=ls, zorder=4)
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.5, 2.5)
    ax.set_aspect("equal")
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("feature 1 (shared by both orders)")
    ax.set_title(f"Retained label on the {axis_name} axis", fontsize=8.5, color=INK)
    pct = {p: ("100" if abs(v - 100) < 1e-9 else f"{v:.1f}") for p, v in means.items()}
    ax.text(0.03, 0.03, f"MM recall: $\\rho$ = 0, {pct['A']}%;  $\\rho$ = 0.5, {pct['C']}%",
            transform=ax.transAxes, fontsize=7.3, color=INK, ha="left", va="bottom",
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    ax.text(-0.02, 1.04, f"$\\mathbf{{{tag}}}$", transform=ax.transAxes, fontsize=9, ha="right")
    print(cond, {p: round(100 * f[3], 2) for p, f in fits.items()}, "mean:", {p: round(v, 2) for p, v in means.items()})
axes[0].set_ylabel("feature 2 (differs within\nswitching pairs)")
handles = [Line2D([], [], ls="", marker="^", color=SWITCH, label="switching, M input"),
           Line2D([], [], ls="", marker="v", color=SWITCH, label="switching, G input"),
           Line2D([], [], ls="", marker="o", color=MMC, label="MM"),
           Line2D([], [], ls="", marker="o", mfc="white", mec=MMC, label="GG"),
           Line2D([], [], color=INK, ls=(0, (3, 2)), label="boundary, $\\rho$ = 0"),
           Line2D([], [], color=INK, ls="-", label="boundary, $\\rho$ = 0.5")]
fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, handlelength=1.5, columnspacing=1.0,
           bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(w_pad=1.5, rect=(0, 0, 1, 0.9))
fig.savefig(HERE / "fig_toy_geometry.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(HERE / "fig_toy_geometry.png", bbox_inches="tight", pad_inches=0.02)
print("wrote fig_toy_geometry.pdf/png")
