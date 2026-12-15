"""Post hoc breakdown of the A-to-C composition effect by color-presence condition.

Implements analysis/presence_breakdown_plan.md, whose SHA-256 is checked before any test file is read.
Reads only stored test predictions, pair scores, and bootstrap tables of the linear activation probes;
it never rescores, refits, or changes thresholds, and it does not read metrics.json.

usage: python presence_breakdown.py [project_root] [out_dir] [rerun_reason]
  project_root defaults to two levels above this file; out_dir defaults to this file's folder.
Writes presence_breakdown.json and presence_breakdown_access.json in out_dir. An existing access record is
never overwritten: a rerun into the same folder requires a reason and is appended under "later_runs".
Stops before any subgroup estimate if the unsplit results do not reproduce the stored tables.
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from memprobe.bootstrap import ProbeObs, aggregate, contrast_table, group_counts, point_stat, rep_stat, summarize  # noqa: E402

OUT_DIR = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else HERE
RERUN_REASON = sys.argv[3] if len(sys.argv) > 3 else None
PLAN = HERE / "presence_breakdown_plan.md"
PLAN_SHA256 = "85965943d9a66f33f91bbf68d5bb9af1c8345e742c5417d54e41ec91fa759ca8"
OUT = OUT_DIR / "presence_breakdown.json"
ACCESS = OUT_DIR / "presence_breakdown_access.json"
PURPOSE = "read-only post hoc breakdown of stored test predictions; no rescoring, refitting, or threshold change"

N_REP, SEED, MIN_VALID, CI = 5000, 9001, 0.95, 0.95
CONDS = ["A", "C"]
STATS = ["mm_recall", "transition_m_recall", "fpr_all"]
SUBGROUPS = {"P": {"present"}, "N": {"absent", "not_applicable"},
             "absent": {"absent"}, "not_applicable": {"not_applicable"}}
MIN_MM_PAIRS, MIN_MM_GROUPS = 60, 10   # six-order registration rule (R3), reused

# Values printed in the manuscript (percent): Tables C1, C4, C5 (A and C MM recall) and Table 3 (C - A).
MODELS = {
    "Pythia-1.4B": {
        "dir": "runs/confirmatory_v1/pythia-1-4b__58c11a73c6/r0.3_e1/eval_probe_test/activation", "ci": 0.975,
        "printed": {("mm_recall", "A"): (8.42, 6.95, 10.05), ("mm_recall", "C"): (36.21, 31.66, 40.15),
                    ("mm_recall", "C-A"): (27.78, 23.78, 31.51), ("fpr_all", "C-A"): (0.50, -0.25, 1.30)}},
    "OLMo-2": {
        "dir": "reports/A1_olmo/eval_probe_test/activation", "ci": 1 - 0.05 / 3,
        "printed": {("mm_recall", "A"): (14.97, 10.43, 19.90), ("mm_recall", "C"): (36.13, 31.66, 41.88),
                    ("mm_recall", "C-A"): (21.16, 16.54, 27.45), ("fpr_all", "C-A"): (0.59, -0.08, 1.19)}},
    "Pythia-410M": {
        "dir": "reports/A1b_pythia410m/eval_probe_test/activation", "ci": 1 - 0.05 / 3,
        "printed": {("mm_recall", "A"): (6.63, 4.56, 9.26), ("mm_recall", "C"): (13.29, 8.42, 22.78),
                    ("mm_recall", "C-A"): (6.65, 2.77, 13.90), ("fpr_all", "C-A"): (0.66, -0.85, 2.78)}},
}
INPUT_COLS = ["group_id", "pair_id", "behavior_label", "presence_condition", "predicted_M",
              "lm_seed", "selection_seed", "condition"]
PAIR_COLS = ["group_id", "pair_id", "presence_condition", "pair_type", "det0", "det1", "a", "a_minus_t_over_s",
             "lm_seed", "selection_seed", "condition"]


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def pct(v):
    """Percent, unrounded, so that tables can be rounded once from this file."""
    return None if v is None or not np.isfinite(v) else 100 * float(v)


def entry(s):
    return {"estimate": pct(s["estimate"]), "ci": [pct(s["ci_low"]), pct(s["ci_high"])],
            "ci_status": s["ci_status"], "valid_fraction": s["valid_fraction"]}


def to_obs(inp, ps, gpos):
    return ProbeObs(pair_gidx=ps["group_id"].map(gpos).to_numpy(), pair_type=ps["pair_type"].to_numpy(),
                    det0=ps["det0"].to_numpy(bool), det1=ps["det1"].to_numpy(bool),
                    a=ps["a"].to_numpy(float), a_minus_t_over_s=ps["a_minus_t_over_s"].to_numpy(float),
                    inp_gidx=inp["group_id"].map(gpos).to_numpy(), inp_label=inp["behavior_label"].to_numpy(),
                    inp_pred=inp["predicted_M"].to_numpy(bool))


def load(model):
    d = ROOT / MODELS[model]["dir"]
    inp = pd.read_parquet(d / "predictions.parquet", columns=INPUT_COLS)
    ps = pd.read_parquet(d / "pair_scores.parquet", columns=PAIR_COLS)
    inp, ps = inp[inp["condition"].isin(CONDS)], ps[ps["condition"].isin(CONDS)]
    groups = sorted(set(inp["group_id"]))
    assert len(groups) == 19, (model, len(groups))
    assert set(inp["presence_condition"]) <= set(SUBGROUPS["P"] | SUBGROUPS["N"]), model
    # Both inputs of a pair must share the pair's presence condition (plan section 4).
    per_pair = inp.groupby(["lm_seed", "pair_id"])["presence_condition"].agg(["nunique", "first"])
    assert (per_pair["nunique"] == 1).all(), f"{model}: inputs of one pair differ in presence condition"
    pair_pres = ps.groupby(["lm_seed", "pair_id"])["presence_condition"].agg(["nunique", "first"])
    assert (pair_pres["nunique"] == 1).all(), f"{model}: pair rows differ in presence condition"
    assert pair_pres.index.equals(per_pair.index) and (pair_pres["first"] == per_pair["first"]).all(), model
    return inp, ps, groups


def build_obs(inp, ps, groups, keep=None):
    gpos = {g: i for i, g in enumerate(groups)}
    if keep is not None:
        inp, ps = inp[inp["presence_condition"].isin(keep)], ps[ps["presence_condition"].isin(keep)]
    obs = {}
    for (r, s, c), part in inp.groupby(["lm_seed", "selection_seed", "condition"]):
        pp = ps[(ps["lm_seed"] == r) & (ps["selection_seed"] == s) & (ps["condition"] == c)]
        obs[(int(r), int(s), c)] = to_obs(part, pp, gpos)
    return obs


def reproduce(model, inp, ps, groups):
    """Unsplit results must match the stored bootstrap table (1e-9) and the printed tables (2 decimals)."""
    spec = MODELS[model]
    stored = pd.read_csv(ROOT / spec["dir"] / "bootstrap.csv")
    boot = contrast_table(build_obs(inp, ps, groups), groups, [("C", "A")], STATS, N_REP, SEED, MIN_VALID,
                          ci_level=spec["ci"])
    failures, worst = [], 0.0
    for _, row in boot.iterrows():
        m = stored[(stored["stat"] == row["stat"]) & (stored["contrast"] == row["contrast"])]
        if len(m) != 1:
            failures.append(f"stored row missing: {row['stat']} {row['contrast']}")
            continue
        ref = m.iloc[0]
        if int(ref["n_replicates"]) != N_REP or abs(float(ref["ci_level"]) - spec["ci"]) > 1e-9:
            failures.append(f"stored settings differ: {row['stat']} {row['contrast']}")
        for k in ("estimate", "ci_low", "ci_high"):
            diff = abs(float(row[k]) - float(ref[k]))
            worst = max(worst, diff)
            if not diff <= 1e-9:
                failures.append(f"{row['stat']} {row['contrast']} {k}: {row[k]} vs stored {ref[k]}")
    for (st, con), printed in spec["printed"].items():
        row = boot[(boot["stat"] == st) & (boot["contrast"] == con)].iloc[0]
        for k, p in zip(("estimate", "ci_low", "ci_high"), printed):
            if abs(round(100 * float(row[k]), 2) - p) > 1e-9:
                failures.append(f"printed {st} {con} {k}: {100 * float(row[k]):.4f} vs {p}")
    return {"ci_level": spec["ci"], "max_abs_diff_vs_stored": worst, "printed_values_checked": len(spec["printed"]) * 3,
            "passed": not failures, "failures": failures}


def counts(ps, keep):
    """MM and switching pairs per LM seed (pair types do not depend on sampling seed or condition)."""
    first = ps[(ps["condition"] == "A") & (ps["selection_seed"] == ps["selection_seed"].min())]
    sub = first[first["presence_condition"].isin(keep)]
    mm = sub[sub["pair_type"] == "MM"]
    return {"mm_pairs_by_lm_seed": {str(int(r)): int(n) for r, n in mm.groupby("lm_seed").size().items()},
            "mm_pairs_total": int(len(mm)), "mm_groups_union": int(mm["group_id"].nunique()),
            "switching_pairs_total": int(sub["pair_type"].isin(["MG", "GM"]).sum())}


def subgroup_estimates(model, inp, ps, groups):
    res = {"counts": {k: counts(ps, v) for k, v in SUBGROUPS.items()}}
    for k in ("P", "N"):
        c = res["counts"][k]
        c["adequate"] = bool(c["mm_pairs_total"] >= MIN_MM_PAIRS and c["mm_groups_union"] >= MIN_MM_GROUPS)
    obs = {k: build_obs(inp, ps, groups, SUBGROUPS[k]) for k in ("P", "N")}
    cnt = group_counts(groups, N_REP, SEED)
    G = len(groups)
    keys = sorted({(r, s) for r, s, _ in obs["P"]})
    assert keys == sorted({(r, s) for r, s, _ in obs["N"]})

    def reps(k, r, s, c, st):
        return rep_stat(obs[k][(r, s, c)], cnt, st)

    def point(k, r, s, c, st):
        return point_stat(obs[k][(r, s, c)], st, G)

    est = {}
    for k in ("P", "N"):
        est[k] = {}
        for st in STATS:
            if st == "mm_recall" and not res["counts"][k]["adequate"]:
                est[k][st] = {"status": "not estimated: below adequacy rule (counts only)"}
                continue
            out = {}
            for c in CONDS:
                out[c] = entry(summarize(float(aggregate({(r, s): np.array([point(k, r, s, c, st)]) for r, s in keys})[0]),
                                         aggregate({(r, s): reps(k, r, s, c, st) for r, s in keys}), MIN_VALID, CI))
            out["C-A"] = entry(summarize(
                float(aggregate({(r, s): np.array([point(k, r, s, "C", st) - point(k, r, s, "A", st)])
                                 for r, s in keys})[0]),
                aggregate({(r, s): reps(k, r, s, "C", st) - reps(k, r, s, "A", st) for r, s in keys}), MIN_VALID, CI))
            est[k][st] = out
    diff = {}
    for st in ("mm_recall", "fpr_all"):
        if st == "mm_recall" and not (res["counts"]["P"]["adequate"] and res["counts"]["N"]["adequate"]):
            diff[st] = {"status": "not estimated: a subgroup is below the adequacy rule"}
            continue

        def d_point(r, s):
            return ((point("P", r, s, "C", st) - point("P", r, s, "A", st))
                    - (point("N", r, s, "C", st) - point("N", r, s, "A", st)))

        def d_reps(r, s):
            return ((reps("P", r, s, "C", st) - reps("P", r, s, "A", st))
                    - (reps("N", r, s, "C", st) - reps("N", r, s, "A", st)))

        diff[st] = entry(summarize(float(aggregate({(r, s): np.array([d_point(r, s)]) for r, s in keys})[0]),
                                   aggregate({(r, s): d_reps(r, s) for r, s in keys}), MIN_VALID, CI))
    res["estimates"] = est
    res["subgroup_difference_P_minus_N"] = diff
    return res


def main():
    if sha256(PLAN) != PLAN_SHA256:
        sys.exit("Plan file changed after it was fixed; stopping before reading test files.")
    files = []
    for m, spec in MODELS.items():
        for name in ("predictions.parquet", "pair_scores.parquet", "bootstrap.csv"):
            p = ROOT / spec["dir"] / name
            files.append({"model": m, "path": p.relative_to(ROOT).as_posix(), "sha256": sha256(p)})
    events = [{"ts": now(), "event": "opened"}]
    if ACCESS.exists():
        if not RERUN_REASON:
            sys.exit(f"{ACCESS.name} already exists; give a rerun reason as the third argument.")
        access = json.loads(ACCESS.read_text(encoding="utf-8"))
        access.setdefault("later_runs", []).append({"reason": RERUN_REASON, "files": files, "events": events})
    else:
        access = {"purpose": PURPOSE, "plan": PLAN.name, "plan_sha256": PLAN_SHA256, "files": files,
                  "not_read": "metrics.json (stored per-presence point estimates)", "events": events}
    write_json(ACCESS, access)

    data = {m: load(m) for m in MODELS}
    repro = {m: reproduce(m, *data[m]) for m in MODELS}
    for m, r in repro.items():
        print(f"reproduction {m}: passed={r['passed']} max|diff|={r['max_abs_diff_vs_stored']:.2e}")
        for f in r["failures"]:
            print("   ", f)
    if not all(r["passed"] for r in repro.values()):
        events.append({"ts": now(), "event": "stopped", "reason": "reproduction check failed"})
        write_json(ACCESS, access)
        sys.exit(1)
    events.append({"ts": now(), "event": "reproduction_passed"})
    write_json(ACCESS, access)

    result = {"created": now(), "status": "post hoc, non-preregistered descriptive analysis",
              "plan_sha256": PLAN_SHA256, "inputs": files,
              "settings": {"n_replicates": N_REP, "bootstrap_seed": SEED, "min_valid_fraction": MIN_VALID,
                           "ci_level": CI, "units": "percent; differences in percentage points",
                           "subgroups": {k: sorted(v) for k, v in SUBGROUPS.items()},
                           "adequacy_rule": f"MM pairs summed over LM seeds >= {MIN_MM_PAIRS} and "
                                            f"groups with an MM pair (union) >= {MIN_MM_GROUPS}"},
              "reproduction": repro,
              "models": {m: subgroup_estimates(m, *data[m]) for m in MODELS}}
    write_json(OUT, result)
    events.append({"ts": now(), "event": "completed", "output": OUT.name, "output_sha256": sha256(OUT)})
    write_json(ACCESS, access)
    print(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
