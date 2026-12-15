"""Regenerate archived Figures 1, 4, 5 and D1 from read-only results. Run python make_figures.py [results directory]. Save plots and plotted_values.csv here. The condition codes A, C_0.125, C_0.25, C and B identify switching-only, three fixed fractions and Balanced Random. Use make_toy_figure.py for archived Figure 3."""
import csv
import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1]

G8 = "result/g8_evaluation/pythia-1-4b__58c11a73c6/2026-10-09_g8_v1/bootstrap.csv"
OLMO = "reports/A1_olmo/summary.json"
P410 = "reports/A1b_pythia410m/summary.json"
A4 = "reports/A4_orders/summary.json"
NCV = {"Pythia-1.4B": "reports/A2_nested_cv", "OLMo-2-1B": "reports/A1_olmo/nested_cv",
       "Pythia-410M": "reports/A1b_pythia410m/nested_cv"}
AUDIT = {"Pythia-1.4B": "runs/confirmatory_v1/pythia-1-4b__58c11a73c6/r0.3_e1",
         "OLMo-2-1B": "runs/journal_olmo2_v1/olmo2-1b__7c187bc2f5/r0.3_e1",
         "Pythia-410M": "runs/journal_pythia410m_v1/pythia-410m__ca8430380d/r0.3_e1"}
CONDS = [("A", 0.0), ("C_0.125", 12.5), ("C_0.25", 25.0), ("C", 50.0)]

INK, MUTED, GRID, BAND = "#1a1a1a", "#55534e", "#e4e3df", "#f2f1ee"
ORANGE, BLUE, PURPLE, GRAY = "#d95f02", "#1f6fc5", "#7b3fa0", "#8c8a85"
SWITCH, MMC, GGC = "#e08a3c", "#1f5fa8", "#a9c4e4"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.edgecolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
    "pdf.fonttype": 42, "savefig.dpi": 400,
})

rows_out = []


def rec(fig, series, cond, stat, est, lo, hi, level, src):
    rows_out.append({"figure": fig, "series": series, "condition": cond, "stat": stat,
                     "estimate": round(est, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                     "ci_level": round(level, 4), "source": src})


def load_json(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def load_boot(rel):
    with open(ROOT / rel, encoding="utf-8") as f:
        return {(r["stat"], r["contrast"]): r for r in csv.DictReader(f)}


def from_boot(boot, stat, cond):
    r = boot[(stat, cond)]
    assert r["ci_status"] == "ok", (stat, cond)
    return 100 * float(r["estimate"]), 100 * float(r["ci_low"]), 100 * float(r["ci_high"]), float(r["ci_level"])


def from_summary(entry):
    assert entry["ci_status"] == "ok"
    return entry["estimate"], entry["ci"][0], entry["ci"][1], entry["ci_level"]


def b_share(model):
    """Mean realized stable percentage in B from 2k/N across 3 LM seeds × 5 sampling seeds."""
    paths = glob.glob(str(ROOT / AUDIT[model] / "seed_*" / "sel_*" / "selection" / "selection_audit.json"))
    assert len(paths) == 15, (model, len(paths))
    shares = []
    for p in paths:
        b = json.loads(Path(p).read_text(encoding="utf-8"))["condition_B"]
        assert b["n_pairs"] == 512
        shares.append(100 * 2 * b["k"] / b["n_pairs"])
    return sum(shares) / len(shares), min(shares), max(shares)


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(HERE / f"{name}.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# Figure 4. Composition effects in four settings
shares = {m: b_share(m) for m in AUDIT}
g8 = load_boot(G8)
olmo, p410, a4 = load_json(OLMO), load_json(P410), load_json(A4)


def getter_g8(stat):
    return lambda c: from_boot(g8, stat, c)


def getter_sum(summary, stat):
    return lambda c: from_summary(summary["per_condition"]["activation"][c][stat])


def getter_a4(stat):
    return lambda c: from_summary(a4["per_condition"][c][stat])


SERIES = [  # Name, label, MM recall, FPR, color, marker, line style, offset, model for B fraction, source
    ("Pythia-1.4B, two orders", "Pythia-1.4B, two orders (97.5%)", getter_g8("mm_recall"),
     getter_g8("fpr_all"), ORANGE, "o", "-", -1.2, "Pythia-1.4B", G8),
    ("Pythia-1.4B, six orders (MM-6)", "Pythia-1.4B, six orders, MM-6 (97.5%)", getter_a4("mmk_recall"),
     getter_a4("fpr_all"), PURPLE, "D", "--", -0.4, "Pythia-1.4B", A4),
    ("OLMo-2-1B, two orders", "OLMo-2, two orders (98.33%)", getter_sum(olmo, "mm_recall"),
     getter_sum(olmo, "fpr_all"), BLUE, "s", "-.", 0.4, "OLMo-2-1B", OLMO),
    ("Pythia-410M, two orders", "Pythia-410M, two orders (98.33%, secondary)", getter_sum(p410, "mm_recall"),
     getter_sum(p410, "fpr_all"), GRAY, "^", "-", 1.2, "Pythia-410M", P410),
]
X_B2 = 72.0  # Separate B with a dashed line and report its realized fraction in the caption.

fig, (ax_r, ax_f) = plt.subplots(1, 2, figsize=(6.5, 2.85), gridspec_kw={"width_ratios": [1.35, 1]})
for name, label, g_mm, g_fpr, col, mk, ls, dx, bm, src in SERIES:
    for ax, g, stat in ((ax_r, g_mm, "mm_recall"), (ax_f, g_fpr, "fpr_all")):
        pts = [(x + dx, *g(c)) for c, x in CONDS]
        for (c, _), (x, e, lo, hi, lev) in zip(CONDS, pts):
            rec(4, name, c, stat, e, lo, hi, lev, src)
        xs, es, los, his = [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts], [p[3] for p in pts]
        ax.errorbar(xs, es, yerr=[[e - l for e, l in zip(es, los)], [h - e for e, h in zip(es, his)]],
                    fmt=mk + ls, color=col, ms=3.6, mfc=col, mec=col, lw=1.2, elinewidth=0.8, capsize=1.6,
                    zorder=3, label=label if ax is ax_r else None)
        e, lo, hi, lev = g("B")
        rec(4, name, "B", stat, e, lo, hi, lev, src)
        ax.errorbar([X_B2 + dx], [e], yerr=[[e - lo], [hi - e]], fmt=mk, color=col, ms=3.8, mfc="white", mec=col,
                    mew=1.1, elinewidth=0.8, capsize=1.6, zorder=3)
for ax in (ax_r, ax_f):
    style(ax)
    ax.axvline(61, color=MUTED, lw=0.6, ls=(0, (2, 2)))
    ax.set_xlim(-4, 79)
    ax.set_xticks([0, 12.5, 25, 50, X_B2])
    # Plot percentages with fractional tick labels.
    ax.set_xticklabels(["0", "0.125", "0.25", "0.5", "Random"])
    ax.set_xlabel("Retained share of training pairs, $\\rho$")
ax_r.set_ylabel("MM recall (%)")
ax_r.set_ylim(0, 70)
ax_f.axhline(5.0, color=MUTED, lw=0.7, ls=":", zorder=1)
ax_f.set_ylabel("Test FPR (%)")
ax_f.set_ylim(2.5, 9.0)
for ax, t in ((ax_r, "(a)"), (ax_f, "(b)")):
    ax.text(-0.02, 1.04, f"$\\mathbf{{{t}}}$", transform=ax.transAxes, fontsize=9, ha="right")
fig.legend(*ax_r.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, handlelength=1.8,
           columnspacing=1.6, labelspacing=0.3, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(w_pad=1.2, rect=(0, 0, 1, 0.87))
save(fig, "fig_composition")

# Figure 5. Nested CV
GRID_R = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]
NCV_STYLE = {"Pythia-1.4B": (ORANGE, "o", -1.0, "95%, development-used splits"),
             "OLMo-2-1B": (BLUE, "s", 0.0, "98.33%, confirmatory H4c"),
             "Pythia-410M": (GRAY, "^", 1.0, "98.33%, secondary")}
# Use distinct line styles and hatching for grayscale printing.
NCV_LINE = {"Pythia-1.4B": "-", "OLMo-2-1B": "-.", "Pythia-410M": "-"}
NCV_HATCH = {"Pythia-1.4B": "", "OLMo-2-1B": "////", "Pythia-410M": "...."}
SHOW = {"Pythia-1.4B": "Pythia-1.4B", "OLMo-2-1B": "OLMo-2", "Pythia-410M": "Pythia-410M"}  # Manuscript notation
X_STAR, X_B = 120.0, 138.0
fig, ax_a = plt.subplots(figsize=(5.0, 2.75))
picks = {}
for model, rel in NCV.items():
    col, mk, dx, lev_note = NCV_STYLE[model]
    boot = load_boot(rel + "/bootstrap.csv")
    pts = []
    for r in GRID_R:
        e, lo, hi, lev = from_boot(boot, "mm_recall", f"rho_{r:.3f}")
        rec(5, model, f"rho_{r:.3f}", "mm_recall", e, lo, hi, lev, rel + "/bootstrap.csv")
        pts.append((100 * r + dx, e, lo, hi))
    xs, es, los, his = zip(*pts)
    ax_a.errorbar(xs, es, yerr=[[e - l for e, l in zip(es, los)], [h - e for e, h in zip(es, his)]],
                  fmt=mk + NCV_LINE[model], color=col, ms=3.4, lw=1.1, elinewidth=0.7, capsize=1.4, zorder=3,
                  label=f"{SHOW[model]} ({lev_note})")
    for cond, x, face in (("rho_star", X_STAR, col), ("B", X_B, "white")):
        e, lo, hi, lev = from_boot(boot, "mm_recall", cond)
        rec(5, model, cond, "mm_recall", e, lo, hi, lev, rel + "/bootstrap.csv")
        ax_a.errorbar([x + dx * 1.6], [e], yerr=[[e - lo], [hi - e]], fmt=mk, color=col, ms=3.8, mfc=face,
                      mec=col, mew=1.1, elinewidth=0.8, capsize=1.5, zorder=3)
    picks[model] = load_json(rel + "/summary.json")["rho_star"]
    assert len(picks[model]) == 15
style(ax_a)
ax_a.axvline(109, color=MUTED, lw=0.6, ls=(0, (2, 2)))
ax_a.set_xlim(-6, 145)
ax_a.set_xticks([0, 25, 50, 75, 100, X_STAR, X_B])
ax_a.set_xticklabels(["0", "0.25", "0.5", "0.75", "1", "Selected", "Random"])
ax_a.set_xlabel("Retained share of training pairs, $\\rho$")
ax_a.set_ylabel("MM recall, outer folds (%)")
ax_a.set_ylim(0, 55)
ax_a.text(50, 54, "fixed $\\rho$ grid", ha="center", va="top", fontsize=7, color=MUTED)
fig.legend(*ax_a.get_legend_handles_labels(), loc="upper center", ncol=1, frameon=False, handlelength=1.8,
           labelspacing=0.3, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.8))
save(fig, "fig_nested_cv")

# Figure D1. Distribution of selected fractions
fig, ax_b = plt.subplots(figsize=(4.0, 2.3))
width = 0.27
for i, model in enumerate(NCV):
    col = NCV_STYLE[model][0]
    counts = [sum(1 for v in picks[model].values() if abs(v - r) < 1e-9) for r in GRID_R]
    ax_b.bar([j + (i - 1) * width for j in range(len(GRID_R))], counts, width=width * 0.95, color=col,
             edgecolor="white", linewidth=0.4, hatch=NCV_HATCH[model], label=SHOW[model], zorder=3)
    for r, n in zip(GRID_R, counts):
        rows_out.append({"figure": "D1", "series": model, "condition": f"rho_star_count_{r:.3f}", "stat": "count",
                         "estimate": n, "ci_low": "", "ci_high": "", "ci_level": "",
                         "source": NCV[model] + "/summary.json"})
style(ax_b)
ax_b.set_xticks(range(len(GRID_R)))
ax_b.set_xticklabels(["0", "", "0.25", "", "0.5", "", "0.75", "", "1"])
ax_b.set_xlabel("Selected share $\\rho^*$")
ax_b.set_ylabel("Count (of 15 outer folds)")
ax_b.set_ylim(0, 10)
ax_b.legend(loc="upper left", frameon=False, handlelength=1.6, borderaxespad=0.2)
fig.tight_layout()
save(fig, "fig_selected_shares")

# Figure 1. Conceptual diagram
pm = shares["Pythia-1.4B"][0]
k_b = pm / 100 * 512 / 2
COMP = [("$\\rho = 0$", 512, 0, 0, "switching only"), ("$\\rho = 0.125$", 448, 32, 32, ""),
        ("$\\rho = 0.25$", 384, 64, 64, ""), ("$\\rho = 0.5$", 256, 128, 128, ""),
        ("Random", 512 - 2 * k_b, k_b, k_b, f"$\\rho \\approx$ {pm / 100:.2f} (mean)")]
fig = plt.figure(figsize=(6.5, 2.35))
ax_t = fig.add_axes([0.0, 0.02, 0.40, 0.90])
ax_c = fig.add_axes([0.50, 0.17, 0.48, 0.72])
ax_t.set_xlim(0, 10)
ax_t.set_ylim(0, 9)
ax_t.axis("off")
ax_t.text(5.6, 8.55, "Output under order 1", ha="center", va="center", fontsize=8, color=INK)
ax_t.text(0.35, 3.6, "Output under order 0", ha="center", va="center", rotation=90, fontsize=8, color=INK)
cells = {("M", "M"): ("MM", "retained\nmemorization", MMC, "white"),
         ("M", "G"): ("MG", "switching", SWITCH, "white"),
         ("G", "M"): ("GM", "switching", SWITCH, "white"),
         ("G", "G"): ("GG", "retained\ncontextual", GGC, INK)}
x0, y0, w, h = 2.0, 0.5, 3.6, 3.15
for j, b1 in enumerate("MG"):
    ax_t.text(x0 + w * j + w / 2, 7.75, f"$\\mathbf{{{b1}}}$", ha="center", va="center", fontsize=9, color=INK)
for i, b0 in enumerate("MG"):
    ax_t.text(1.35, y0 + h * (1 - i) + h / 2, f"$\\mathbf{{{b0}}}$", ha="center", va="center", fontsize=9,
              color=INK)
    for j, b1 in enumerate("MG"):
        code, desc, face, tc = cells[(b0, b1)]
        x, y = x0 + w * j, y0 + h * (1 - i)
        ax_t.add_patch(FancyBboxPatch((x + 0.08, y + 0.08), w - 0.16, h - 0.16,
                                      boxstyle="round,pad=0,rounding_size=0.18", fc=face, ec="white", lw=1.2))
        ax_t.text(x + w / 2, y + h * 0.66, f"$\\mathbf{{{code}}}$", ha="center", va="center", fontsize=10.5,
                  color=tc)
        ax_t.text(x + w / 2, y + h * 0.30, desc, ha="center", va="center", fontsize=7.5, color=tc,
                  linespacing=1.05)
ax_t.text(5.6, 0.05, "M = memorized answer, G = contextual answer", ha="center", va="center", fontsize=7.5,
          color=MUTED)
ax_t.text(-0.1, 8.75, "$\\mathbf{(a)}$", fontsize=9, va="center")
y_pos = list(range(len(COMP)))[::-1]
for y, (name, s, mm, gg, rho) in zip(y_pos, COMP):
    left = 0.0
    for val, col in ((s, SWITCH), (mm, MMC), (gg, GGC)):
        ax_c.barh(y, val, left=left, color=col, height=0.62, ec="white", lw=0.6)
        if val >= 30:
            txt = f"{val:.0f}" if name != "Random" else f"$\\approx${val:.0f}"
            ax_c.text(left + val / 2, y, txt, ha="center", va="center", fontsize=7.2 if val >= 60 else 7.0,
                      color="white" if col != GGC else INK)
        left += val
    if rho:
        ax_c.text(522, y, rho, ha="left", va="center", fontsize=7.5, color=INK)
ax_c.set_yticks(y_pos)
ax_c.set_yticklabels([c[0] for c in COMP])
ax_c.set_xlim(0, 512)
ax_c.set_xticks([0, 128, 256, 384, 512])
ax_c.set_xlabel("Training pairs (N = 512; every set has 512 M and 512 G inputs)")
for s in ("top", "right", "left"):
    ax_c.spines[s].set_visible(False)
ax_c.tick_params(axis="y", length=0)
ax_c.legend(handles=[Patch(color=SWITCH, label="switching (MG, GM)"), Patch(color=MMC, label="MM"),
                     Patch(color=GGC, label="GG")],
            loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, handlelength=1.2,
            columnspacing=1.0)
ax_c.text(-0.13, 1.13, "$\\mathbf{(b)}$", transform=ax_c.transAxes, fontsize=9)
save(fig, "fig1_concept")

# Figure 3 recall annotation averages 10 simulations with noise 0.3, C_reg 1 and 256 training pairs.
with open(ROOT / "reports/toy/toy_summary.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if float(r["noise"]) == 0.3 and float(r["C_reg"]) == 1.0 and int(r["N_train_pairs"]) == 256:
            rows_out.append({"figure": 3, "series": f"toy, {r['condition']}", "condition": r["probe"],
                             "stat": "mm_recall_mean_10_reps", "estimate": round(100 * float(r["mm_recall_mean"]), 4),
                             "ci_low": "", "ci_high": "", "ci_level": "", "source": "reports/toy/toy_summary.csv"})
for m, (mean, lo, hi) in shares.items():
    rows_out.append({"figure": "1,4", "series": m, "condition": "B", "stat": "retained_share_pct",
                     "estimate": round(mean, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                     "ci_level": "min/max over 15 sets", "source": AUDIT[m] + "/**/selection_audit.json"})
with open(HERE / "plotted_values.csv", "w", encoding="utf-8", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
    wr.writeheader()
    wr.writerows(rows_out)
print("B share (mean, min, max):", {m: tuple(round(v, 2) for v in s) for m, s in shares.items()})
print("rows:", len(rows_out))
