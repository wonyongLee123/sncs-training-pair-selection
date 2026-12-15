"""A2. Five outer folds hold out two groups per source split from tuning, calibration and pilot. Divide remaining groups evenly within source into U′ and V′. Fit each seed, sample, condition and C_reg once using the independent training pool. For each fold select C_reg by U′ AUROC, calibrate on V′ and select ρ by overall M recall on U′∪V′ averaged over five sampling seeds, favoring lower ρ on ties. No test access."""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--config", default="configs/confirmatory.yaml")
ap.add_argument("--sel-root", default=None, help='Run directory containing selection.parquet (default: configured run directory)')
ap.add_argument("--out", default=None)
ap.add_argument("--ci", type=float, default=None,
                help='Simulation checks only. A2 uses 0.95. A1 uses 1 − 0.05/k for H4c and 0.95 otherwise.')
ap.add_argument("--experiment", default="A2")
ap.add_argument("--no-prereg", action="store_true", help='Simulation or small-model checks only')
args = ap.parse_args()
ROOT = Path(args.root).resolve()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from memprobe.bootstrap import contrast_table  # noqa: E402
from memprobe.calibration import calibrate  # noqa: E402
from memprobe.config import load_config  # noqa: E402
from memprobe.dataset import load_split  # noqa: E402
from memprobe.formulas import FormulaSet  # noqa: E402
from memprobe.manifest import MemprobeError, derive_seed  # noqa: E402
from memprobe.paths import LMPaths, run_dir  # noqa: E402
from memprobe.probe import ProbeFitError, auroc_or_none, fit_linear  # noqa: E402
from memprobe_journal import prereg  # noqa: E402
from memprobe_journal.common import (RHO_GRID, a1_out, ci_entry, lower_above, now, rho_feasible,  # noqa: E402
                                     rho_name, score_inputs, selection_for, to_obs, train_xy, type_counts,
                                     upper_at_most, upper_below, within, write_json)
from memprobe_journal.decisions import SECONDARY_CI, plan  # noqa: E402

SCRIPT = Path(__file__).resolve()
E_SPLITS = ["probe_tune", "probe_calibration", "pilot"]
N_FOLDS, N_BOOT = 5, 5000
EQUIV_PP, FPR_MARGIN_PP = 5.0, 2.0          # §A2-3
STATS = ["mm_recall", "transition_m_recall", "m_recall_all", "fpr_all", "mm_both_recall"]

cfg = load_config(ROOT / args.config)
F = FormulaSet(cfg.formulas.overrides)
if args.no_prereg:
    if cfg.model.source == "huggingface":
        raise MemprobeError('Use --no-prereg only with a simulation or small model.')
    reg = None
else:
    reg = prereg.verify(ROOT, args.experiment, [SCRIPT])
if reg is not None and args.experiment == "A1":
    _p = plan(reg["section5_inputs"])["A1"]
    CI = _p["ci_level"] if _p["h4c_registered"] else SECONDARY_CI
    ROLE = _p["nested_cv_role"]
elif reg is not None:
    CI, ROLE = 0.95, "A2 (exploratory-split evaluation, 95%)"
else:
    CI, ROLE = args.ci or 0.95, "mock check"
if reg is not None and args.ci is not None and abs(args.ci - CI) > 1e-12:
    raise MemprobeError(f'--ci {args.ci} differs from registered confidence level {CI}.')
args.ci = CI
LM_SEEDS, SAMPLE_SEEDS = list(cfg.seeds.lm), list(cfg.seeds.selection)
N = cfg.selection.n_pairs
lm_tag = LMPaths(cfg, LM_SEEDS[0]).lm_tag
SEL_ROOT = Path(args.sel_root) if args.sel_root else run_dir(cfg, lm_tag)
OUT = Path(args.out) if args.out else (a1_out(ROOT, cfg)[0] / "nested_cv" if args.experiment == "A1"
                                       else ROOT / "reports" / "A2_nested_cv")
OUT.mkdir(parents=True, exist_ok=True)
FOLD_SEED = derive_seed("journal-A2-folds", cfg.seeds.split)
KEYS = [*RHO_GRID, "B"]


def kname(k) -> str:
    return k if isinstance(k, str) else rho_name(k)


# Structure-group folds stratified by source split
def make_folds(groups_by_split: dict[str, list[str]]):
    outer: dict[str, int] = {}
    for sp in E_SPLITS:
        gs = sorted(groups_by_split[sp])
        perm = np.random.default_rng(derive_seed(FOLD_SEED, "outer", sp)).permutation(len(gs))
        for i, j in enumerate(perm):
            outer[gs[j]] = i % N_FOLDS
    inner: dict[int, tuple[set, set]] = {}
    for f in range(N_FOLDS):
        U, V = set(), set()
        for sp in E_SPLITS:
            rest = sorted(g for g in groups_by_split[sp] if outer[g] != f)
            perm = np.random.default_rng(derive_seed(FOLD_SEED, "inner", f, sp)).permutation(len(rest))
            half = len(rest) // 2
            U |= {rest[j] for j in perm[:half]}
            V |= {rest[j] for j in perm[half:]}
        inner[f] = (U, V)
    return outer, inner


record = {"started": now(), "experiment": args.experiment, "analysis": "A2 nested CV", "config": args.config,
          "sel_root": str(SEL_ROOT), "E_splits": E_SPLITS, "n_folds": N_FOLDS, "fold_seed": FOLD_SEED,
          "grid": RHO_GRID, "ci_level": args.ci, "role": ROLE, "n_boot": N_BOOT,
          "prereg_registered": reg["registered"] if reg else None}
write_json(OUT / "run_record.json", record)
prereg.log(ROOT, args.experiment, "nested_cv_started", out=str(OUT), code_sha256=prereg.code_hashes(ROOT, [SCRIPT]))
print("A2", cfg.model_key(), lm_tag, "N", N, "sel_root", SEL_ROOT, flush=True)

t0 = time.time()
fold_meta, val_store, outer_store, rows = None, {}, {}, []
feasible, pool_counts = {}, {}
groups_all: set[str] = set()
for r in LM_SEEDS:
    lp = LMPaths(cfg, r)
    pool = load_split(cfg, lp, "probe_pool")
    parts = [(sp, load_split(cfg, lp, sp)) for sp in E_SPLITS]
    gbs = {sp: sorted(set(sd.rows["group_id"])) for sp, sd in parts}
    if fold_meta is None:
        outer, inner = make_folds(gbs)
        fold_meta = {"groups_by_split": gbs, "outer": outer,
                     "inner": {f: {"U": sorted(u), "V": sorted(v)} for f, (u, v) in inner.items()}}
        write_json(OUT / "folds.json", {"fold_seed": FOLD_SEED, **fold_meta})
    elif gbs != fold_meta["groups_by_split"]:
        raise MemprobeError('E structure groups differ across LM seeds')
    rows_E = pd.concat([sd.rows.assign(src=sp) for sp, sd in parts], ignore_index=True)
    X_E = np.vstack([sd.X for _, sd in parts])
    pairs_E = pd.concat([sd.pairs for _, sd in parts], ignore_index=True)
    groups_all |= set(rows_E["group_id"])
    lab = rows_E["behavior_label"].to_numpy()
    is_m = lab == "M"
    in_mm = rows_E["pair_id"].isin(set(pairs_E.loc[pairs_E["pair_type"] == "MM", "pair_id"])).to_numpy()
    gid = rows_E["group_id"].to_numpy()
    fold_of = np.array([outer[g] for g in gid])
    pool_counts[r] = pool.pairs[pool.pairs["mg_only"]]["pair_type"].replace({"GM": "S", "MG": "S"}).value_counts() \
        .to_dict()
    feasible[r] = {kname(k): (True if isinstance(k, str) else rho_feasible(pool.pairs, N, k)) for k in KEYS}
    for s in SAMPLE_SEEDS:
        for k in KEYS:
            if not feasible[r][kname(k)]:
                continue
            sel = selection_for(k, pool.pairs, SEL_ROOT, N, r, s)
            _, Xtr, y = train_xy(pool, sel, N)
            tc = type_counts(sel, N)
            Z = {}
            for C in sorted(cfg.probe.c_grid):
                try:
                    Z[C] = fit_linear(Xtr, y, C, cfg.probe, F).score(X_E, F)
                except ProbeFitError as e:
                    print("  fit fail", r, s, kname(k), C, e, flush=True)
            if not Z:
                raise MemprobeError(f'All C_reg fits failed: seed {r} sel {s} {kname(k)}')
            for f in range(N_FOLDS):
                U = np.isin(gid, list(inner[f][0]))
                V = np.isin(gid, list(inner[f][1]))
                O = fold_of == f
                aus = {C: auroc_or_none(is_m[U], z[U]) for C, z in Z.items()}
                ok = {C: a for C, a in aus.items() if a is not None}
                if not ok:
                    raise MemprobeError(f'U′ lacks positives or negatives (fold {f})')
                best = max(ok.values())
                C_star = min(C for C, a in ok.items() if best - a <= cfg.probe.tie_tolerance)
                z = Z[C_star]
                thr = calibrate(z[V], lab[V], cfg.calibration, F)
                pred = F.decide_positive(z, thr["threshold_kind"], thr["threshold_value"])
                UV = U | V
                val_store[(r, s, kname(k), f)] = {
                    "C": C_star, "r_all": float(pred[UV & is_m].mean()) if (UV & is_m).any() else np.nan,
                    "r_mm": float(pred[UV & is_m & in_mm].mean()) if (UV & is_m & in_mm).any() else np.nan}
                rO = rows_E[O].reset_index(drop=True)
                pO = pairs_E[pairs_E["group_id"].isin(set(rO["group_id"]))].reset_index(drop=True)
                inp, ps, vals = score_inputs(rO, pO, z[O], thr, F)
                outer_store[(r, s, kname(k), f)] = (inp, ps, vals, thr, C_star, tc)
        print(f"  seed {r} sel {s} done ({time.time() - t0:.0f}s)", flush=True)

# ---------------------------------------------------------------- ρ* per (LM seed, fold)
rho_star, rho_star_mm, curves = {}, {}, {}
for r in LM_SEEDS:
    cands = [k for k in RHO_GRID if feasible[r][kname(k)]]
    for f in range(N_FOLDS):
        cur = {k: float(np.mean([val_store[(r, s, kname(k), f)]["r_all"] for s in SAMPLE_SEEDS])) for k in cands}
        cur_mm = {k: float(np.nanmean([val_store[(r, s, kname(k), f)]["r_mm"] for s in SAMPLE_SEEDS]))
                  if not all(np.isnan(val_store[(r, s, kname(k), f)]["r_mm"]) for s in SAMPLE_SEEDS) else np.nan
                  for k in cands}
        b = max(cur.values())
        rho_star[(r, f)] = min(k for k in cands if b - cur[k] <= 1e-12)
        fin = {k: v for k, v in cur_mm.items() if np.isfinite(v)}
        if fin:
            bm = max(fin.values())
            rho_star_mm[(r, f)] = min(k for k in fin if bm - fin[k] <= 1e-12)
        curves[f"{r}:{f}"] = {"val_recall_all": {kname(k): v for k, v in cur.items()},
                              "val_mm_recall": {kname(k): v for k, v in cur_mm.items()}}

for (r, s, kn, f), (inp, ps, vals, thr, C_star, tc) in list(outer_store.items()):
    for cond, star in (("rho_star", rho_star), ("rho_star_mm", rho_star_mm)):
        if (r, f) in star and kname(star[(r, f)]) == kn:
            outer_store.setdefault((r, s, cond, f), (inp, ps, vals, thr, C_star, tc))

for (r, s, kn, f), (inp, ps, vals, thr, C_star, tc) in sorted(outer_store.items(), key=lambda x: str(x[0])):
    sel_rho = (rho_star.get((r, f)) if kn == "rho_star" else rho_star_mm.get((r, f)) if kn == "rho_star_mm"
               else None if kn == "B" else float(kn[4:]))
    v = val_store.get((r, s, kname(sel_rho) if kn.startswith("rho_star") else kn, f), {})
    per_fold_auroc = vals.get("auroc_all")
    rows.append({"lm_seed": r, "sample_seed": s, "outer_fold": f, "condition": kn, "rho_selected": sel_rho,
                 "rho_actual": tc["rho_actual"], "C_reg": C_star, "threshold": thr["threshold_value"],
                 "mm_recall": vals.get("mm_recall"), "sw_recall": vals.get("transition_m_recall"),
                 "all_m_recall": vals.get("m_recall_all"), "fpr": vals.get("fpr_all"), "auroc": per_fold_auroc,
                 "val_recall_all": v.get("r_all"), "val_mm_recall": v.get("r_mm"),
                 "n_outer_MM_pairs": vals.get("n_MM_pairs")})
df = pd.DataFrame(rows)
df.to_csv(OUT / "results.csv", index=False)

# ---------------------------------------------------------------- bootstrap over the E structure groups
groups = sorted(groups_all)
gpos = {g: i for i, g in enumerate(groups)}
pobs = {}
conds = sorted({k[2] for k in outer_store})
for r in LM_SEEDS:
    for s in SAMPLE_SEEDS:
        for c in conds:
            fs = [outer_store.get((r, s, c, f)) for f in range(N_FOLDS)]
            if any(x is None for x in fs):
                continue
            inp = pd.concat([x[0] for x in fs], ignore_index=True)
            ps = pd.concat([x[1] for x in fs], ignore_index=True)
            pobs[(r, s, c)] = to_obs(inp, ps, gpos)
full = [c for c in conds if all((r, s, c) in pobs for r in LM_SEEDS for s in SAMPLE_SEEDS)]
pobs = {k: v for k, v in pobs.items() if k[2] in full}
A, C, R75 = rho_name(0.0), rho_name(0.5), rho_name(0.75)
contrasts = [(hi, lo) for hi in ("rho_star", "rho_star_mm") for lo in (A, C, "B", R75)] + [("B", C)]
contrasts = [(a, b) for a, b in contrasts if a in full and b in full]
boot = contrast_table(pobs, groups, contrasts, STATS, N_BOOT, int(cfg.seeds.bootstrap),
                      cfg.evaluation.min_valid_bootstrap_fraction, ci_level=args.ci)
boot.to_csv(OUT / "bootstrap.csv", index=False)


def g(stat, contrast):
    return ci_entry(boot, stat, contrast)


# Decisions (§A2-3, §5-2, §7)
def classify(star: str) -> dict:
    mm_c, fpr_c, mm_b = g("mm_recall", f"{star}-{C}"), g("fpr_all", f"{star}-{C}"), g("mm_recall", f"{star}-B")
    better_c = lower_above(mm_c, 0.0) and upper_at_most(fpr_c, FPR_MARGIN_PP)
    equiv_b = within(mm_b, -EQUIV_PP, EQUIV_PP)
    worse_b = upper_below(mm_b, -EQUIV_PP)
    superior_b = lower_above(mm_b, EQUIV_PP)
    if not better_c:
        cls, handling = "G3", "G3"
    elif equiv_b:
        cls, handling = "G1", "G1"
    elif worse_b:
        cls, handling = "G2", "G2"
    elif superior_b:
        cls, handling = "G1-superior", "G1"
    else:
        cls, handling = "undetermined-vs-B", "G2"
    return {"rho_star_minus_C_mm": mm_c, "rho_star_minus_C_fpr": fpr_c, "rho_star_minus_B_mm": mm_b,
            "better_than_C": better_c, "equivalent_to_B": equiv_b, "worse_than_B": worse_b,
            "superior_to_B": superior_b, "class": cls, "handling_for_A1_A4": handling}


picks = [rho_star[(r, f)] for r in LM_SEEDS for f in range(N_FOLDS)]
cnt = Counter(picks)
modal = max(cnt.values())
S = len(cnt) >= 4 and modal < len(picks) / 2
auroc_mean = (df.groupby(["condition", "lm_seed", "sample_seed"])["auroc"].mean()
              .groupby(["condition", "lm_seed"]).mean().groupby("condition").mean())
summary = {
    "experiment": args.experiment, "role": ROLE, "model_key": cfg.model_key(),
    "eval": "outer folds of E (tune+calibration+pilot), never probe_test",
    "note": "pilot split was used earlier to set N and in the exploratory rho sweep; report this in the manuscript",
    "n_groups": len(groups), "ci_level": args.ci, "n_boot": N_BOOT, "units": "percent / percentage points",
    "pool_counts_mg_only": {str(r): pool_counts[r] for r in LM_SEEDS},
    "feasible": {str(r): feasible[r] for r in LM_SEEDS},
    "rho_star": {f"{r}:{f}": rho_star[(r, f)] for r in LM_SEEDS for f in range(N_FOLDS)},
    "rho_star_mm_sensitivity": {f"{r}:{f}": rho_star_mm.get((r, f)) for r in LM_SEEDS for f in range(N_FOLDS)},
    "rho_star_distribution": {kname(k): v for k, v in sorted(cnt.items())},
    "selection_curves": curves,
    "per_condition": {c: {st: g(st, c) for st in STATS} | {"auroc_mean_over_folds": float(auroc_mean.get(c, np.nan))}
                      for c in full},
    "contrasts": {f"{a}-{b}": {st: g(st, f"{a}-{b}") for st in STATS} for a, b in contrasts},
    "judgement_primary": classify("rho_star"),
    "judgement_sensitivity_mm_criterion": classify("rho_star_mm") if "rho_star_mm" in full else None,
    "instability_S": {"S": bool(S), "n_distinct": len(cnt), "modal_count": modal, "n_picks": len(picks),
                      "rule": 'S requires ≥ 4 distinct ρ* values and a modal share < 1/2 (§7)'},
    "aliases": {"A": A, "C": C, "fixed_0.75": R75},
}
write_json(OUT / "summary.json", summary)

# Plots of ρ* and condition-specific MM recall and FPR
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw={"width_ratios": [1, 1.4]})
    xs = [100 * k for k in RHO_GRID]
    bottom = np.zeros(len(RHO_GRID))
    for r, col in zip(LM_SEEDS, ("#2a78d6", "#eb6834", "#52514e")):
        h = np.array([sum(rho_star[(r, f)] == k for f in range(N_FOLDS)) for k in RHO_GRID])
        a1.bar(xs, h, width=9, bottom=bottom, color=col, label=f"LM seed {r}")
        bottom += h
    a1.set_xlabel("selected ρ* (%)")
    a1.set_ylabel("folds")
    a1.legend(frameon=False, fontsize=7)
    names = [("A", A), ("C", C), ("0.75", R75), ("B", "B"), ("ρ*", "rho_star")]
    for i, (lab_, c) in enumerate(names):
        e, fp = g("mm_recall", c), g("fpr_all", c)
        if e and e["estimate"] is not None:
            a2.errorbar([i - 0.1], [e["estimate"]], yerr=[[e["estimate"] - e["ci"][0]], [e["ci"][1] - e["estimate"]]],
                        fmt="o", color="#2a78d6", capsize=2, label="MM recall" if i == 0 else None)
        if fp and fp["estimate"] is not None:
            a2.errorbar([i + 0.1], [fp["estimate"]], yerr=[[fp["estimate"] - fp["ci"][0]],
                                                           [fp["ci"][1] - fp["estimate"]]],
                        fmt="^", color="#0b0b0b", capsize=2, label="FPR" if i == 0 else None)
    a2.set_xticks(range(len(names)), [n for n, _ in names])
    a2.set_ylabel("%")
    a2.legend(frameon=False, fontsize=7)
    a2.set_title(f"outer folds, {round(100 * args.ci, 2)}% CI", fontsize=8)
    for ax, t in ((a1, "(a)"), (a2, "(b)")):
        ax.text(-0.14, 1.02, t, transform=ax.transAxes, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_a2_nested_cv.png", dpi=300)
except Exception as e:  # noqa: BLE001 — plotting failures leave results intact
    print("figure skipped:", e, flush=True)

record.update({"finished": now(), "elapsed_s": round(time.time() - t0, 1), "n_rows": len(df),
               "class": summary["judgement_primary"]["class"], "S": bool(S)})
write_json(OUT / "run_record.json", record)
prereg.log(ROOT, args.experiment, "nested_cv_finished", out=str(OUT), decision=summary["judgement_primary"]["class"],
           S=bool(S))
print("A2 done", summary["judgement_primary"]["class"], "S", S, record["elapsed_s"], "s", flush=True)
