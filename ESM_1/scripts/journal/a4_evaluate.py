"""A4-3 to A4-5. All M defines MM-K and all G defines GG-K. Separate cases with O from mixed M/G cases. Use orders 0 and 1 as the paired reference. Average recall by problem and pool all G/O negatives for FPR. Count MM-K before scoring with --count-only. Fewer than 60 across seeds or 10 distinct groups precludes confirmatory inference. Use fixed probes and 5,000 paired group draws. H5a requires the upper 97.5% bound for A MM-K minus mixed M recall below zero. H5b requires a positive lower bound for C minus A MM-K and an FPR upper bound ≤2 pp. Use 95% for secondary analyses."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--config", default="configs/confirmatory.yaml")
ap.add_argument("--data", default=None)
ap.add_argument("--count-only", action="store_true", help='R3: count MM-K problems without using probe scores')
ap.add_argument("--mlp", default=None, choices=["off", "secondary"], help='Simulation checks only')
ap.add_argument("--extra", default=None, help='Simulation checks only: comma-separated rho_star,rho_0.750')
ap.add_argument("--mlp-dir", default=None, help='A3 MLP probe directory (default runs/journal_a3_mlp/<key>/<tag>)')
ap.add_argument("--out", default=None)
ap.add_argument("--rerun", default=None, help='Reason for recomputation (exploratory)')
ap.add_argument("--no-prereg", action="store_true", help='Small-model or simulation checks only')
args = ap.parse_args()
ROOT = Path(args.root).resolve()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from memprobe.bootstrap import aggregate, group_counts, summarize  # noqa: E402
from memprobe.calibration import calibrate  # noqa: E402
from memprobe.config import load_config  # noqa: E402
from memprobe.data.splits import DataPaths  # noqa: E402
from memprobe.dataset import load_split  # noqa: E402
from memprobe.formulas import FormulaSet  # noqa: E402
from memprobe.manifest import MemprobeError, load_npy, read_json, read_jsonl, sha256_file  # noqa: E402
from memprobe.paths import LMPaths, run_dir  # noqa: E402
from memprobe.probe import FittedProbe, tune_and_fit  # noqa: E402
from memprobe_journal import prereg  # noqa: E402
from memprobe_journal.common import (PRIMARY_CONDITIONS, RHO_GRID, now, rho_feasible, rho_name,  # noqa: E402
                                     selection_for, train_xy, write_json)
from memprobe_journal.decisions import SECONDARY_CI, plan  # noqa: E402

SCRIPT = Path(__file__).resolve()
PRIMARY_CI = 0.975                 # R2: two confirmatory hypotheses H5a and H5b
FPR_MARGIN_PP = 2.0
MIN_MMK_PROBLEMS, MIN_MMK_GROUPS = 60, 10   # R3
cfg = load_config(ROOT / args.config)
F = FormulaSet(cfg.formulas.overrides)
if args.no_prereg:
    if cfg.model.source == "huggingface":
        raise MemprobeError('Use --no-prereg only for small-model or simulation checks.')
    reg = None
else:
    reg = prereg.verify(ROOT, "A4", [SCRIPT])
if reg is not None:
    if args.mlp is not None or args.extra is not None:
        raise MemprobeError('Omit --mlp/--extra for registered runs. Section 5 determines the plan.')
    PLAN = plan(reg["section5_inputs"])["A4"]
    MLP, EXTRA = PLAN["mlp"], list(PLAN["extra_conditions"])
else:
    PLAN = None
    MLP = args.mlp or "off"
    EXTRA = [x for x in (args.extra or "").split(",") if x]
OUT = Path(args.out) if args.out else ROOT / "reports" / "A4_orders"
if (OUT / "summary.json").exists() and not args.rerun and not args.count_only:
    raise MemprobeError(f"{OUT / 'summary.json'} exists. Give an exploratory reason using --rerun.")
DATA = Path(args.data) if args.data else ROOT / "data" / "journal_A4" / DataPaths(cfg).key
man = read_json(DATA / "manifest.json")
if sha256_file(DATA / "problems.jsonl") != man["file_sha256"]:
    raise MemprobeError('A4 problem file hash differs from manifest.')
K = man["K"]
LM_SEEDS, SAMPLE_SEEDS = list(cfg.seeds.lm), list(cfg.seeds.selection)
lm_tag = LMPaths(cfg, LM_SEEDS[0]).lm_tag
FROZEN = run_dir(cfg, lm_tag)
MLP_DIR = Path(args.mlp_dir) if args.mlp_dir else ROOT / "runs" / "journal_a3_mlp" / cfg.model_key() / lm_tag
rows = pd.DataFrame(sorted(read_jsonl(DATA / "problems.jsonl"), key=lambda r: r["row_uid"]))
t0 = time.time()


def load_a4(r: int, with_activations: bool = True):
    base = ROOT / "artifacts" / "journal_A4" / cfg.model_key() / lm_tag / f"seed_{r}"
    m = read_json(base / "manifest.json")
    if m["data_manifest"] != man["file_sha256"]:
        raise MemprobeError('A4 activations came from a different problem file')
    labs = pd.DataFrame(read_jsonl(base / "labels.jsonl"))
    if list(labs["row_uid"]) != list(rows["row_uid"]):
        raise MemprobeError('A4 label/problem row_uid mismatch')
    if not with_activations:
        return labs["behavior_label"].to_numpy(), None
    idx = pd.read_parquet(base / "index.parquet")
    if list(idx["row_uid"]) != list(rows["row_uid"]):
        raise MemprobeError('A4 activation/problem row_uid mismatch')
    cache = {}
    X = np.stack([(cache.setdefault(p, load_npy(base / p)))[o] for p, o in zip(idx["shard_path"], idx["row_offset"])])
    return labs["behavior_label"].to_numpy(), X.astype(np.float64)


def problem_types(lab: np.ndarray) -> pd.DataFrame:
    L = lab.reshape(-1, K)  # Rows sorted by problem_id and order_id
    allm, allg, anyo = (L == "M").all(1), (L == "G").all(1), (L == "O").any(1)
    t = np.where(anyo, "O-containing", np.where(allm, "MM-K", np.where(allg, "GG-K", "mixed")))
    two = np.char.add(L[:, 0].astype(str), L[:, 1].astype(str))
    return pd.DataFrame({"type_K": t, "type_2": two, "labels": ["".join(x) for x in L]})


prob = rows[rows["order_id"] == 0].reset_index(drop=True)
assert (rows["order_id"].to_numpy().reshape(-1, K) == np.arange(K)).all()
groups = sorted(set(prob["group_id"]))
gidx = prob["group_id"].map({g: i for i, g in enumerate(groups)}).to_numpy()
G = len(groups)

# R3: count MM-K before inspecting probe scores.
labels_out, types_by_seed = [], {}
for r in LM_SEEDS:
    lab, _ = load_a4(r, with_activations=False)
    types_by_seed[r] = problem_types(lab)
    labels_out.append(prob[["problem_id", "group_id", "presence_condition"]].assign(lm_seed=r, **{
        c: types_by_seed[r][c] for c in types_by_seed[r]}))
lab_df = pd.concat(labels_out, ignore_index=True)
mmk = lab_df[lab_df["type_K"] == "MM-K"]
count = {"created": now(), "rule": f'Total across three seeds ≥ {MIN_MMK_PROBLEMS} and ≥ {MIN_MMK_GROUPS} distinct structure groups with MM-K',
         "mmk_per_seed": {str(r): int((types_by_seed[r]["type_K"] == "MM-K").sum()) for r in LM_SEEDS},
         "mmk_total": int(len(mmk)), "mmk_groups_union": int(mmk["group_id"].nunique()),
         "mixed_per_seed": {str(r): int((types_by_seed[r]["type_K"] == "mixed").sum()) for r in LM_SEEDS}}
count["power_ok"] = bool(count["mmk_total"] >= MIN_MMK_PROBLEMS and count["mmk_groups_union"] >= MIN_MMK_GROUPS)
OUT.mkdir(parents=True, exist_ok=True)
cpath = OUT / "mmk_count.json"
if cpath.exists():
    prev = read_json(cpath)
    if {k: prev[k] for k in ("mmk_per_seed", "mmk_total", "mmk_groups_union")} != \
            {k: count[k] for k in ("mmk_per_seed", "mmk_total", "mmk_groups_union")}:
        raise MemprobeError('Recorded MM-K counts disagree with current labels.')
else:
    write_json(cpath, count)
    prereg.log(ROOT, "A4", "r3_mmk_count", **{k: count[k] for k in ("mmk_total", "mmk_groups_union", "power_ok")})
print("R3 MM-K:", count["mmk_per_seed"], "total", count["mmk_total"], "groups", count["mmk_groups_union"],
      "power_ok", count["power_ok"], flush=True)
if args.count_only:
    sys.exit(0)
prereg.log(ROOT, "A4", "evaluation_started", rerun=args.rerun, plan=PLAN,
           code_sha256=prereg.code_hashes(ROOT, [SCRIPT]))


def per_group(pred: np.ndarray, lab: np.ndarray, types: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per-group numerators and denominators weighted by bootstrap multiplicity."""
    P, L = pred.reshape(-1, K).astype(float), lab.reshape(-1, K)
    t = types["type_K"].to_numpy()
    isM = L == "M"
    out = {}
    mk = t == "MM-K"
    out["mmk_recall"] = (np.bincount(gidx[mk], P[mk].mean(1), G), np.bincount(gidx[mk], None, G).astype(float))
    mx = t == "mixed"
    frac = (P[mx] * isM[mx]).sum(1) / isM[mx].sum(1)
    out["mixed_m_recall"] = (np.bincount(gidx[mx], frac, G), np.bincount(gidx[mx], None, G).astype(float))
    out["mixed_m_recall_pooled"] = (np.bincount(gidx[mx], (P[mx] * isM[mx]).sum(1), G),
                                    np.bincount(gidx[mx], isM[mx].sum(1), G).astype(float))
    neg = ~isM
    out["fpr_all"] = (np.bincount(gidx, (P * neg).sum(1), G), np.bincount(gidx, neg.sum(1), G).astype(float))
    mm2 = types["type_2"].to_numpy() == "MM"
    out["mm2_recall"] = (np.bincount(gidx[mm2], P[mm2, :2].mean(1), G), np.bincount(gidx[mm2], None, G).astype(float))
    return out


cnt = group_counts(groups, cfg.evaluation.bootstrap_replicates, int(cfg.seeds.bootstrap))
ones = np.ones((1, G))


def rep(ng, w):
    num, den = ng
    with np.errstate(invalid="ignore", divide="ignore"):
        return (w @ num) / (w @ den)


# Probe scores
store, results, retention, extra_info = {}, [], [], {}
for r in LM_SEEDS:
    lab, X = load_a4(r)
    types = types_by_seed[r]
    ct = pd.crosstab(types["type_2"], types["type_K"])
    for t2 in ct.index:
        retention.append({"lm_seed": r, "type_2": t2, **{c: int(ct.loc[t2, c]) for c in ct.columns}})
    probes = {}
    for s in SAMPLE_SEEDS:
        for c in PRIMARY_CONDITIONS:
            d = FROZEN / f"seed_{r}" / f"sel_{s}" / "activation" / c
            probes[(s, c)] = (FittedProbe.load(d), read_json(d / "thresholds.json"))
            if MLP != "off":
                dm = MLP_DIR / f"seed_{r}" / f"sel_{s}" / "mlp" / c
                probes[(s, f"mlp:{c}")] = (FittedProbe.load(dm), read_json(dm / "thresholds.json"))
    if EXTRA:
        lp = LMPaths(cfg, r)
        pool, tune, cal = (load_split(cfg, lp, sp) for sp in ("probe_pool", "probe_tune", "probe_calibration"))
        tune_is_m = (tune.rows["behavior_label"] == "M").to_numpy()

        def fit_rho(rho, s):
            sel = selection_for(rho, pool.pairs, FROZEN, cfg.selection.n_pairs, r, s)
            _, Xtr, y = train_xy(pool, sel, cfg.selection.n_pairs)
            p, _ = tune_and_fit(Xtr, y, tune.X, tune_is_m, cfg.probe, F)
            return p, calibrate(p.score(cal.X, F), cal.rows["behavior_label"].to_numpy(), cfg.calibration, F)

        if "rho_star" in EXTRA:  # Algorithm 1: tune U, calibrate V, search R for overall M recall and prefer smaller ρ in ties.
            val_lab = np.concatenate([tune.rows["behavior_label"].to_numpy(), cal.rows["behavior_label"].to_numpy()])
            curve, fitted = {}, {}
            for rho in [x for x in RHO_GRID if rho_feasible(pool.pairs, cfg.selection.n_pairs, x)]:
                rec = []
                for s in SAMPLE_SEEDS:
                    p, thr = fitted[(rho, s)] = fit_rho(rho, s)
                    zv = np.concatenate([p.score(tune.X, F), p.score(cal.X, F)])
                    rec.append(F.decide_positive(zv, thr["threshold_kind"], thr["threshold_value"])[val_lab == "M"]
                               .mean())
                curve[rho] = float(np.mean(rec))
            best = max(curve.values())
            star = min(k for k, v in curve.items() if best - v <= 1e-12)
            extra_info[str(r)] = {"rho_star": star, "curve": {rho_name(k): v for k, v in curve.items()}}
            for s in SAMPLE_SEEDS:
                probes[(s, "rho_star")] = fitted[(star, s)]
        for name in [x for x in EXTRA if x.startswith("rho_") and x != "rho_star"]:
            for s in SAMPLE_SEEDS:
                probes[(s, name)] = fit_rho(float(name[4:]), s)
    for (s, c), (p, thr) in probes.items():
        pred = F.decide_positive(p.score(X, F), thr["threshold_kind"], thr["threshold_value"])
        ng = per_group(pred, lab, types)
        store[(r, s, c)] = ng
        results.append({"lm_seed": r, "sample_seed": s, "condition": c, "threshold": thr["threshold_value"],
                        "role": "primary" if c in PRIMARY_CONDITIONS else "secondary",
                        **{k: float(rep(v, ones)[0]) for k, v in ng.items()},
                        "n_MMK": int((types["type_K"] == "MM-K").sum()),
                        "n_mixed": int((types["type_K"] == "mixed").sum())})
    print(f"  seed {r} done ({time.time() - t0:.0f}s)", flush=True)

# Bootstrap and decisions
conds = sorted({c for _, _, c in store})
STATS = ["mmk_recall", "mixed_m_recall", "mixed_m_recall_pooled", "fpr_all", "mm2_recall"]


def boot(fn, ci) -> dict:
    """Evaluate fn(r,s,w) with structure-group weights and a common aggregation rule for estimates and intervals."""
    reps = aggregate({(r, s): fn(r, s, cnt) for r in LM_SEEDS for s in SAMPLE_SEEDS})
    pt = float(aggregate({(r, s): fn(r, s, ones) for r in LM_SEEDS for s in SAMPLE_SEEDS})[0])
    x = summarize(pt, reps, cfg.evaluation.min_valid_bootstrap_fraction, ci)
    f = (lambda v: None if v is None else round(100 * v, 4))
    return {"estimate": f(x["estimate"]), "ci": [f(x["ci_low"]), f(x["ci_high"])], "ci_status": x["ci_status"],
            "ci_level": ci}


def ci_for(*cs) -> float:
    return PRIMARY_CI if all(c in PRIMARY_CONDITIONS for c in cs) else SECONDARY_CI


per_cond = {c: {st: boot(lambda r, s, w, c=c, st=st: rep(store[(r, s, c)][st], w), ci_for(c)) for st in STATS}
            for c in conds}
contr = {}
for fam in ([""] + (["mlp:"] if MLP != "off" else [])):
    A, C = f"{fam}A", f"{fam}C"
    contr[f"{fam}D_K(A)"] = boot(lambda r, s, w, A=A: rep(store[(r, s, A)]["mmk_recall"], w)
                                 - rep(store[(r, s, A)]["mixed_m_recall"], w), ci_for(A))
    his = [c for c in conds if c.startswith(fam) and c != A and (fam or ":" not in c)]
    for hi in his:
        for lo in ([A, C] if hi.startswith("rho_") else [A]):   # Compare additional ρ conditions with A and C.
            for st in ("mmk_recall", "fpr_all", "mixed_m_recall"):
                contr[f"{st}:{hi}-{lo}"] = boot(lambda r, s, w, hi=hi, lo=lo, st=st: rep(store[(r, s, hi)][st], w)
                                               - rep(store[(r, s, lo)][st], w), ci_for(hi, lo))


def ok(e, edge):
    return e["ci_status"] == "ok" and e["ci"][edge] is not None


def h5(dk, dd, df_) -> dict:
    a = 'Indeterminate' if not ok(dk, 1) else ('Supported' if dk["ci"][1] < 0 else 'Unsupported')
    b = 'Indeterminate' if not (ok(dd, 0) and ok(df_, 1)) else \
        ('Supported' if dd["ci"][0] > 0 and df_["ci"][1] <= FPR_MARGIN_PP else 'Unsupported')
    return {"H5a": {"status": a, "D_K_A": dk}, "H5b": {"status": b, "delta_mmk_C_minus_A": dd, "delta_fpr_C_minus_A": df_}}


hyp = h5(contr["D_K(A)"], contr["mmk_recall:C-A"], contr["fpr_all:C-A"])
if not count["power_ok"]:
    for h in hyp.values():
        h["status_criteria"] = h["status"]
        h["status"] = 'Insufficient power (no confirmatory claim, R3)'
hyp["role"] = f"confirmatory, linear, {PRIMARY_CI}"
secondary = {}
if MLP != "off":
    secondary["mlp"] = {**h5(contr["mlp:D_K(A)"], contr["mmk_recall:mlp:C-mlp:A"], contr["fpr_all:mlp:C-mlp:A"]),
                        "role": f'secondary, {SECONDARY_CI}, unadjusted (R2)'}

pd.concat(labels_out, ignore_index=True).to_csv(OUT / "labels.csv", index=False)  # Pair the two-order and K-order evaluations.
pd.DataFrame(results).to_csv(OUT / "results.csv", index=False)
pd.DataFrame(retention).fillna(0).to_csv(OUT / "retention_table.csv", index=False)
mm2_kept = {str(r): float((g["type_K"] == "MM-K").mean()) if len(g) else None
            for r, g in lab_df[lab_df["type_2"] == "MM"].groupby("lm_seed")}
summary = {
    "created": now(), "classification": "confirmatory (H5a, H5b)" if not args.rerun else "re-evaluation (exploratory)",
    "K": K, "n_problems": len(prob), "n_groups": G, "units": "percent / percentage points",
    "plan": PLAN, "r3_mmk_count": count, "hypotheses": hyp, "secondary": secondary,
    "per_condition": per_cond, "contrasts": contr, "mm2_retained_as_mmK": mm2_kept,
    "extra_conditions": {"conditions": EXTRA, "rho_star": extra_info or None, "mlp": MLP},
    "definitions": '§7: problem averages for MM-K and mixed cases, FPR over all G and O inputs, two orders = 0 and 1. Confirmatory 97.5%, secondary 95%',
}
write_json(OUT / "summary.json", summary)
prereg.log(ROOT, "A4", "evaluation_finished", H5a=hyp["H5a"]["status"], H5b=hyp["H5b"]["status"])
print("A4 done", hyp["H5a"]["status"], hyp["H5b"]["status"], round(time.time() - t0, 1), "s", flush=True)
