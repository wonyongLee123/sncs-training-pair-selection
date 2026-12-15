"""Exploratory retained-share (rho) sweep on the pilot split — implements rho_sweep_analysis_spec.md (E1–E4).

- Never reads probe_test. Evaluation split is `pilot` (preregistration: exploratory_eval_split).
- Reuses src/memprobe functions read-only (selection draw, tune_and_fit, calibrate, pair_scores, probe_metrics, bootstrap).
- rho in {0, 0.125, 0.25, 0.5} and condition B reuse the frozen confirmatory probes and thresholds (no refit).
- Writes only under reports/exploratory_rho_sweep/.

Usage: python -I scripts/exploratory_rho_sweep.py <project_root>
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT / "src"))

from memprobe.bootstrap import ProbeObs, contrast_table, group_counts  # noqa: E402
from memprobe.calibration import calibrate  # noqa: E402
from memprobe.config import load_config  # noqa: E402
from memprobe.dataset import load_split  # noqa: E402
from memprobe.formulas import FormulaSet  # noqa: E402
from memprobe.labels import y_binary  # noqa: E402
from memprobe.manifest import derive_seed  # noqa: E402
from memprobe.metrics import probe_metrics  # noqa: E402
from memprobe.paths import LMPaths  # noqa: E402
from memprobe.probe import FittedProbe, tune_and_fit  # noqa: E402
from memprobe.score_pairs import pair_scores  # noqa: E402
from memprobe.selection import _take, candidate_pools  # noqa: E402

SPEC = ROOT / "rho_sweep_analysis_spec.md"
OUT = ROOT / "reports" / "exploratory_rho_sweep"
EVAL_SPLIT = "pilot"
N = 512
RHOS = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.82, 0.875, 1.0]
FROZEN = {0.0: "A", 0.125: "C_0.125", 0.25: "C_0.25", 0.5: "C"}
STATS = ["mm_recall", "transition_m_recall", "fpr_all", "m_recall_all", "mm_both_recall", "retained_pair_auroc"]
N_BOOT, CI = 5000, 0.95
N_STAB = 200


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cname(rho: float) -> str:
    return f"rho_{rho:.3f}"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


OUT.mkdir(parents=True, exist_ok=True)
record = {"started": now(), "spec": str(SPEC.relative_to(ROOT)), "spec_sha256": sha(SPEC),
          "script": str(Path(__file__).resolve().relative_to(ROOT)), "script_sha256": sha(Path(__file__).resolve()),
          "eval_split": EVAL_SPLIT, "classification": "exploratory", "ci_level": CI, "n_boot": N_BOOT}
(OUT / "run_record.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
with open(OUT / "pilot_access_log.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps({"ts": now(), "event": "pilot_evaluation_started", "spec_sha256": record["spec_sha256"],
                        "script_sha256": record["script_sha256"]}) + "\n")

cfg = load_config(ROOT / "configs" / "confirmatory.yaml")
F = FormulaSet(cfg.formulas.overrides)
assert cfg.model_key() == "pythia-1-4b__58c11a73c6", cfg.model_key()
LM_SEEDS, SAMPLE_SEEDS = list(cfg.seeds.lm), list(cfg.seeds.selection)
lm_tag = LMPaths(cfg, LM_SEEDS[0]).lm_tag
conf = ROOT / "runs" / "confirmatory_v1" / cfg.model_key() / lm_tag
print("model", cfg.model_key(), lm_tag, "seeds", LM_SEEDS, SAMPLE_SEEDS, flush=True)


def eval_on(sd, z, thr):
    pred = F.decide_positive(z, thr["threshold_kind"], thr["threshold_value"])
    inp = sd.rows[["row_uid", "pair_id", "group_id", "variant_id", "behavior_label", "presence_condition"]].copy()
    ptype = sd.pairs.set_index("pair_id")["pair_type"]
    inp["pair_type"] = ptype.loc[inp["pair_id"]].to_numpy()
    inp["z"], inp["p"], inp["predicted_M"] = z, F.probability(z), pred
    ps = pair_scores(inp, sd.pairs, thr, F, thr.get("negative_score_sd"))
    vals, _ = probe_metrics(inp, ps, F)
    return inp, ps, vals


rows, obs, val_store, pool_info, groups_pilot = [], {}, {}, {}, set()
t0 = time.time()
for r in LM_SEEDS:
    lp = LMPaths(cfg, r)
    pool = load_split(cfg, lp, "probe_pool")
    tune = load_split(cfg, lp, "probe_tune")
    cal = load_split(cfg, lp, "probe_calibration")
    pil = load_split(cfg, lp, EVAL_SPLIT)
    groups_pilot |= set(pil.rows["group_id"])
    pools = candidate_pools(pool.pairs)
    counts = {k: int(len(v)) for k, v in pools.items()}
    feas = {cname(rho): (N - 2 * round(rho * N / 2) <= counts["T"] and round(rho * N / 2) <= min(counts["MM"], counts["GG"]))
            for rho in RHOS}
    pool_info[r] = {"pool_counts": counts, "feasible": feas,
                    "val_MM_pairs": {"tune": int((tune.pairs["pair_type"] == "MM").sum()),
                                     "calibration": int((cal.pairs["pair_type"] == "MM").sum())},
                    "val_M_inputs": {"tune": int((tune.rows["behavior_label"] == "M").sum()),
                                     "calibration": int((cal.rows["behavior_label"] == "M").sum())}}
    print(f"seed {r}: pool {counts}; feasible {sum(feas.values())}/{len(feas)}; val {pool_info[r]['val_MM_pairs']}", flush=True)
    tune_is_m = (tune.rows["behavior_label"] == "M").to_numpy()
    val_lab = np.concatenate([tune.rows["behavior_label"].to_numpy(), cal.rows["behavior_label"].to_numpy()])
    val_gid = np.concatenate([tune.rows["group_id"].to_numpy(), cal.rows["group_id"].to_numpy()])
    val_mm_mask_tune = tune.rows["pair_id"].isin(set(tune.pairs.loc[tune.pairs["pair_type"] == "MM", "pair_id"])).to_numpy()
    val_mm_mask_cal = cal.rows["pair_id"].isin(set(cal.pairs.loc[cal.pairs["pair_type"] == "MM", "pair_id"])).to_numpy()
    val_mm_mask = np.concatenate([val_mm_mask_tune, val_mm_mask_cal])

    for s in SAMPLE_SEEDS:
        conds = [(cname(rho), rho) for rho in RHOS if feas[cname(rho)]] + [("B", None)]
        for cn, rho in conds:
            if rho is None or rho in FROZEN:
                d = conf / f"seed_{r}" / f"sel_{s}" / "activation" / ("B" if rho is None else FROZEN[rho])
                probe = FittedProbe.load(d)
                thr = json.loads((d / "thresholds.json").read_text(encoding="utf-8"))
                sel = pd.read_parquet(conf / f"seed_{r}" / f"sel_{s}" / "selection" / d.name / "selection.parquet")
                source = f"frozen:{d.name}"
            else:
                n = round(rho * N / 2)
                rng = np.random.default_rng(derive_seed("selection", r, s, cn))
                sel = pd.concat([_take(pools["T"], N - 2 * n, rng, f"{cn} switching"), _take(pools["MM"], n, rng, f"{cn} MM"),
                                 _take(pools["GG"], n, rng, f"{cn} GG")]).sort_values("pair_id")
                idx = np.nonzero(pool.rows["pair_id"].isin(set(sel["pair_id"])).to_numpy())[0]
                labs = pool.rows["behavior_label"].to_numpy()[idx]
                assert not np.any(labs == "O")
                y = np.array([y_binary(x) for x in labs])
                assert int(y.sum()) == N and len(y) == 2 * N, (cn, int(y.sum()), len(y))
                probe, _ = tune_and_fit(pool.X[idx], y, tune.X, tune_is_m, cfg.probe, F)
                thr = calibrate(probe.score(cal.X, F), cal.rows["behavior_label"].to_numpy(), cfg.calibration, F)
                source = "new"
            tc = sel["pair_type"].value_counts()
            n_mm, n_gg = int(tc.get("MM", 0)), int(tc.get("GG", 0))
            n_s = int(tc.get("MG", 0) + tc.get("GM", 0))
            # validation (U ∪ V) recall for Algorithm 1
            zv = np.concatenate([probe.score(tune.X, F), probe.score(cal.X, F)])
            pv = F.decide_positive(zv, thr["threshold_kind"], thr["threshold_value"])
            val_store[(r, s, cn)] = {"pred": pv}
            val_recall_all = float(pv[val_lab == "M"].mean())
            val_mm_recall = float(pv[(val_lab == "M") & val_mm_mask].mean())
            # pilot evaluation
            inp, ps, vals = eval_on(pil, probe.score(pil.X, F), thr)
            obs[(r, s, cn)] = (inp, ps)
            rows.append({"lm_seed": r, "sample_seed": s, "condition": cn, "rho_nominal": rho,
                         "rho_actual": (n_mm + n_gg) / N, "n_MM": n_mm, "n_GG": n_gg, "n_S": n_s, "source": source,
                         "C_reg": probe.c_reg, "threshold": thr["threshold_value"],
                         "val_recall_all": val_recall_all, "val_mm_recall": val_mm_recall,
                         "mm_recall": vals.get("mm_recall"), "sw_recall": vals.get("transition_m_recall"),
                         "fpr": vals.get("fpr_all"), "auroc": vals.get("auroc_all"),
                         "mm_both_rate": vals.get("mm_both_recall"), "m_recall_all": vals.get("m_recall_all"),
                         "retained_pair_auroc": vals.get("retained_pair_auroc")})
        print(f"  seed {r} sel {s} done ({time.time() - t0:.0f}s)", flush=True)
    val_store[("meta", r)] = {"lab": val_lab, "gid": val_gid}

df = pd.DataFrame(rows)
df.to_csv(OUT / "rho_sweep.csv", index=False)

# ---------------------------------------------------------------- E3: Algorithm 1 (per LM seed)
alg = {}
for r in LM_SEEDS:
    cands = [cname(rho) for rho in RHOS if pool_info[r]["feasible"][cname(rho)]]
    sub = df[(df["lm_seed"] == r) & (df["condition"].isin(cands))]
    curve = sub.groupby("condition")["val_recall_all"].mean()
    curve_mm = sub.groupby("condition")["val_mm_recall"].mean()
    best = curve.max()
    star = min((c for c in cands if best - curve[c] <= 1e-12), key=lambda c: float(c[4:]))
    # selection stability: resample U ∪ V structure groups
    meta = val_store[("meta", r)]
    gids = sorted(set(meta["gid"]))
    gidx = pd.Series(range(len(gids)), index=gids).loc[meta["gid"]].to_numpy()
    cnt = group_counts(gids, N_STAB, int(cfg.seeds.bootstrap) + r)
    is_m = meta["lab"] == "M"
    den = cnt @ np.bincount(gidx[is_m], minlength=len(gids))
    stab_scores = {}
    for c in cands:
        per_s = []
        for s in SAMPLE_SEEDS:
            pv = val_store[(r, s, c)]["pred"]
            num = cnt @ np.bincount(gidx[is_m], weights=pv[is_m].astype(float), minlength=len(gids))
            per_s.append(num / den)
        stab_scores[c] = np.mean(per_s, axis=0)
    mat = np.stack([stab_scores[c] for c in cands])
    picks = [cands[int(np.argmax(mat[:, b]))] for b in range(N_STAB)]
    alg[r] = {"rho_star": float(star[4:]), "rho_star_condition": star,
              "curve_val_recall_all": {c: float(curve[c]) for c in cands},
              "curve_val_mm_recall": {c: float(curve_mm[c]) for c in cands},
              "stability_rho_star_counts": {c: picks.count(c) for c in cands if picks.count(c)},
              "val_counts": {"MM_pairs": pool_info[r]["val_MM_pairs"], "M_inputs": pool_info[r]["val_M_inputs"]}}
    print(f"Algorithm 1 seed {r}: rho* = {star}; stability {alg[r]['stability_rho_star_counts']}", flush=True)

# ---------------------------------------------------------------- bootstrap on pilot groups (paired)
groups = sorted(groups_pilot)
gpos = {g: i for i, g in enumerate(groups)}
pobs = {}
for (r, s, cn), (inp, ps) in obs.items():
    pobs[(r, s, cn)] = ProbeObs(pair_gidx=ps["group_id"].map(gpos).to_numpy(), pair_type=ps["pair_type"].to_numpy(),
                                det0=ps["det0"].to_numpy(bool), det1=ps["det1"].to_numpy(bool),
                                a=ps["a"].to_numpy(float), a_minus_t_over_s=ps["a_minus_t_over_s"].to_numpy(float),
                                inp_gidx=inp["group_id"].map(gpos).to_numpy(), inp_label=inp["behavior_label"].to_numpy(),
                                inp_pred=inp["predicted_M"].to_numpy(bool))
for r in LM_SEEDS:
    for s in SAMPLE_SEEDS:
        pobs[(r, s, "rho_star")] = pobs[(r, s, alg[r]["rho_star_condition"])]
all_conds = sorted({c for _, _, c in pobs})
for c in all_conds:  # contrast_table needs every (r, s) present for each condition
    missing = [(r, s) for r in LM_SEEDS for s in SAMPLE_SEEDS if (r, s, c) not in pobs]
    assert not missing, (c, missing)
contrasts = [(cname(rho), cname(0.0)) for rho in RHOS if rho > 0] + [(cname(0.82), "B"), ("rho_star", cname(0.0)),
                                                                       ("rho_star", cname(0.5)), ("B", cname(0.0))]
boot = contrast_table(pobs, groups, contrasts, STATS, N_BOOT, int(cfg.seeds.bootstrap),
                      cfg.evaluation.min_valid_bootstrap_fraction, ci_level=CI)
boot.to_csv(OUT / "bootstrap_pilot.csv", index=False)


def get(stat, contrast):
    m = boot[(boot["stat"] == stat) & (boot["contrast"] == contrast)]
    if m.empty:
        return None
    x = m.iloc[0]
    f = (lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else round(100 * float(v), 2)
         if stat != "retained_pair_auroc" else round(float(v), 4))
    return {"estimate": f(x["estimate"]), "ci": [f(x["ci_low"]), f(x["ci_high"])], "ci_status": x["ci_status"]}


auroc_mean = df.groupby(["condition", "lm_seed"])["auroc"].mean().groupby("condition").mean()
summary = {
    "classification": "exploratory (pilot split; pilot was used earlier to set N and estimate CI widths)",
    "eval_split": EVAL_SPLIT, "n_pilot_groups": len(groups), "ci_level": CI, "n_boot": N_BOOT,
    "units": "percent / percentage points; retained_pair_auroc as AUROC",
    "pool": {str(r): pool_info[r] for r in LM_SEEDS},
    "E1_per_rho": {c: {st: get(st, c) for st in STATS} |
                   {"auroc_M_vs_GO_mean": round(float(auroc_mean[c]), 4) if c in auroc_mean.index else None}
                   for c in all_conds},
    "E1_vs_A": {f"{a}-{b}": {st: get(st, f"{a}-{b}") for st in STATS} for a, b in contrasts if b == cname(0.0)},
    "E2_rho0.82_minus_B": {st: get(st, f"{cname(0.82)}-B") for st in STATS},
    "E3_algorithm1": {str(r): alg[r] for r in LM_SEEDS} | {
        "rho_star_pilot": {st: get(st, "rho_star") for st in STATS},
        "rho_star_minus_A": {st: get(st, f"rho_star-{cname(0.0)}") for st in STATS},
        "rho_star_minus_C": {st: get(st, f"rho_star-{cname(0.5)}") for st in STATS}},
    "E4_retained_pair_auroc_by_rho": {c: get("retained_pair_auroc", c) for c in all_conds},
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
record.update({"finished": now(), "elapsed_s": round(time.time() - t0, 1), "n_probe_rows": len(df),
               "n_new_fits": int((df["source"] == "new").sum())})
(OUT / "run_record.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
with open(OUT / "pilot_access_log.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps({"ts": now(), "event": "pilot_evaluation_finished", "n_probes": len(df)}) + "\n")
print("done", record["elapsed_s"], "s", flush=True)
