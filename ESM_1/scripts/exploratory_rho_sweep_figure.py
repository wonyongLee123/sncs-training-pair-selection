"""Record figure for the exploratory rho sweep (pilot split). Not for the manuscript (page budget).

Usage: python -I scripts/exploratory_rho_sweep_figure.py <project_root>
"""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(sys.argv[1])
out = root / "reports" / "exploratory_rho_sweep"
s = json.load(open(out / "summary.json", encoding="utf-8"))
rhos = sorted(float(c[4:]) for c in s["E1_per_rho"] if c.startswith("rho_") and c != "rho_star")

def series(stat, cond):
    v = s["E1_per_rho"][cond][stat]
    return v["estimate"], v["ci"][0], v["ci"][1]

BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
                     "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.5, 4.4), gridspec_kw={"height_ratios": [2, 1.2], "hspace": 0.45})
stars = [s["E3_algorithm1"][r]["rho_star"] for r in ("11", "23", "47")]
for ax in (a1, a2):
    for st in sorted(set(stars)):
        ax.axvline(100 * st, color=MUTED, lw=0.7, ls=":", zorder=0)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel("Retained share of training pairs, ρ (%)")
    ax.set_xlim(-4, 104)
for stat, color, mk, face, lab, dx in (("mm_recall", BLUE, "o", BLUE, "MM recall", -0.8),
                                       ("transition_m_recall", ORANGE, "s", "white", "Switching M recall", 0.8)):
    e, lo, hi = zip(*(series(stat, f"rho_{r:.3f}") for r in rhos))
    xs = [100 * r + dx for r in rhos]
    a1.plot(xs, e, color=color, lw=1.2)
    a1.errorbar(xs, e, yerr=[[x - l for x, l in zip(e, lo)], [h - x for x, h in zip(e, hi)]], fmt=mk, ms=3.5,
                mfc=face, mec=color, ecolor=color, elinewidth=0.9, capsize=1.5, label=lab)
    be, bl, bh = series(stat, "B")
    a1.errorbar([82 + dx], [be], yerr=[[be - bl], [bh - be]], fmt="D", ms=3.8, mfc="white", mec=color, ecolor=color,
                elinewidth=0.9, capsize=1.5)
a1.set_ylabel("Recall (%)")
a1.set_ylim(0, 52)
a1.legend(loc="upper left", frameon=False, fontsize=7)
a1.text(0.99, 0.02, "pilot split, exploratory\nopen diamonds: condition B\ndotted: ρ* per LM seed", transform=a1.transAxes,
        ha="right", va="bottom", fontsize=6.5, color=MUTED)
e, lo, hi = zip(*(series("fpr_all", f"rho_{r:.3f}") for r in rhos))
a2.plot([100 * r for r in rhos], e, color=INK, lw=1.2)
a2.errorbar([100 * r for r in rhos], e, yerr=[[x - l for x, l in zip(e, lo)], [h - x for x, h in zip(e, hi)]], fmt="^",
            ms=3.5, color=INK, elinewidth=0.9, capsize=1.5)
be, bl, bh = series("fpr_all", "B")
a2.errorbar([82], [be], yerr=[[be - bl], [bh - be]], fmt="D", ms=3.8, mfc="white", mec=INK, ecolor=INK, capsize=1.5)
a2.axhline(5, color=MUTED, lw=0.7, ls="--")
a2.set_ylabel("False-positive rate (%)")
a2.set_ylim(3, 6.5)
for ax, lab in ((a1, "(a)"), (a2, "(b)")):
    ax.text(-0.16, 1.02, lab, transform=ax.transAxes, fontsize=8, va="bottom")
fig.savefig(out / "fig2_rho_sweep.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
print("saved", out / "fig2_rho_sweep.png", "rho*", stars)
