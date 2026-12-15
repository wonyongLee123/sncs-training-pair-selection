"""A3 exploratory MLP comparison on the pilot split. Reuse frozen training selections for the five conditions, standardize on selected inputs and compare with linear probes on the same evaluation split. See §A3 for early stopping and decision criteria."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--config", default="configs/confirmatory.yaml")
ap.add_argument("--device", default="auto")
ap.add_argument("--init-variation", action="store_true", help='Optionally add three initialization seeds for the first LM seed')
ap.add_argument("--out", default=None)
ap.add_argument("--probe-out", default=None)
ap.add_argument("--no-prereg", action="store_true", help='Simulation or small-model checks only. Disabled for full models.')
args = ap.parse_args()
ROOT = Path(args.root).resolve()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from memprobe.bootstrap import contrast_table  # noqa: E402
from memprobe.config import load_config  # noqa: E402
from memprobe.dataset import load_split  # noqa: E402
from memprobe.formulas import FormulaSet  # noqa: E402
from memprobe.manifest import MemprobeError, read_json  # noqa: E402
from memprobe.paths import LMPaths, run_dir  # noqa: E402
from memprobe.probe import FittedProbe, ProbeFitError  # noqa: E402
from memprobe_journal import prereg  # noqa: E402
from memprobe_journal.common import (PRIMARY_CONDITIONS, ci_entry, load_frozen_selection, lower_above,  # noqa: E402
                                     now, score_inputs, to_obs, upper_at_most, upper_below, write_json)
from memprobe_journal.decisions import M3P  # noqa: E402
from memprobe_journal.mlp import MLP_PARAMS, fit_calibrated_mlp, init_seed, resolve_device  # noqa: E402

SCRIPT = Path(__file__).resolve()
CI, N_BOOT = 0.95, 5000                      # Exploratory analysis under §0.4
FPR_MARGIN_PP = 2.0                          # §A3-2
M4_CHANCE_AUROC = 0.55                       # Decision 9: chance level if mean tuning AUROC across 15 MLPs is at or below this threshold.
M3P_DELTA_PP = 5.0                           # R1: assign M3′ if replication fails but the point estimate reaches 5 pp.
STATS = ["mm_recall", "transition_m_recall", "generalization_gap", "fpr_all", "m_recall_all", "mm_both_recall",
         "retained_pair_auroc"]
FAMS = ["mlp", "linear"]

cfg = load_config(ROOT / args.config)
F = FormulaSet(cfg.formulas.overrides)
check = prereg.a3_0_check(ROOT)
if check["listed_for_test"]:
    raise MemprobeError('§A3-0: The existing registration specifies test evaluation for the MLP. This script covers '
                        'only the pilot. Obtain separate approval and preregister before a single test evaluation.')
EVAL_SPLIT = check["eval_split"]
if args.no_prereg:
    if cfg.model.source == "huggingface":
        raise MemprobeError('Use --no-prereg only with a simulation or small model.')
    reg = None
else:
    reg = prereg.verify(ROOT, "A3", [SCRIPT])
device = resolve_device(args.device)
LM_SEEDS, SAMPLE_SEEDS = list(cfg.seeds.lm), list(cfg.seeds.selection)
N = cfg.selection.n_pairs
lm_tag = LMPaths(cfg, LM_SEEDS[0]).lm_tag
FROZEN = run_dir(cfg, lm_tag)
OUT = Path(args.out) if args.out else ROOT / "reports" / "A3_mlp"
PROBES = Path(args.probe_out) if args.probe_out else ROOT / "runs" / "journal_a3_mlp" / cfg.model_key() / lm_tag
OUT.mkdir(parents=True, exist_ok=True)
record = {"started": now(), "experiment": "A3", "classification": "exploratory", "eval_split": EVAL_SPLIT,
          "a3_0_check": check, "frozen_run": str(FROZEN), "probe_out": str(PROBES), "device": str(device),
          "mlp_params": MLP_PARAMS, "ci_level": CI, "n_boot": N_BOOT,
          "prereg_registered": reg["registered"] if reg else None}
write_json(OUT / "run_record.json", record)
prereg.log(ROOT, "A3", "evaluation_started", split=EVAL_SPLIT, device=str(device),
           code_sha256=prereg.code_hashes(ROOT, [SCRIPT]))
print("A3", cfg.model_key(), lm_tag, "eval", EVAL_SPLIT, "device", device, flush=True)


def mlp_probe(r, s, cond, pool, tune, cal, seed, sub="mlp"):
    """Fit and calibrate the MLP or reuse a matching lineage."""
    d = PROBES / f"seed_{r}" / f"sel_{s}" / sub / cond
    sel = load_frozen_selection(FROZEN, r, s, cond)
    return fit_calibrated_mlp(d, sel, pool, tune, cal, N, cfg, F, seed, device)


rows, obs, failures, groups_eval = [], {}, [], set()
t0 = time.time()
for r in LM_SEEDS:
    lp = LMPaths(cfg, r)
    pool, tune, cal = (load_split(cfg, lp, sp) for sp in ("probe_pool", "probe_tune", "probe_calibration"))
    ev = load_split(cfg, lp, EVAL_SPLIT)
    groups_eval |= set(ev.rows["group_id"])
    for s in SAMPLE_SEEDS:
        for cond in PRIMARY_CONDITIONS:
            for fam in FAMS:
                try:
                    if fam == "mlp":
                        probe, thr = mlp_probe(r, s, cond, pool, tune, cal, init_seed(s))
                    else:
                        d = FROZEN / f"seed_{r}" / f"sel_{s}" / "activation" / cond
                        probe, thr = FittedProbe.load(d), read_json(d / "thresholds.json")
                except ProbeFitError as e:
                    failures.append({"lm_seed": r, "sample_seed": s, "condition": cond, "family": fam,
                                     "error": str(e)})
                    print("  FAIL", r, s, cond, fam, e, flush=True)
                    continue
                inp, ps, vals = score_inputs(ev.rows, ev.pairs, probe.score(ev.X, F), thr, F)
                obs[(r, s, f"{fam}:{cond}")] = (inp, ps)
                fit = probe.meta.get("fit", {})
                rows.append({"lm_seed": r, "sample_seed": s, "condition": cond, "family": fam,
                             "eval_split": EVAL_SPLIT,
                             "weight_decay": probe.meta.get("chosen_weight_decay"),
                             "epochs_trained": fit.get("epochs_trained"), "best_epoch": fit.get("best_epoch"),
                             "C_reg": probe.c_reg, "threshold": thr["threshold_value"],
                             "tune_auroc": max((t["tune_auroc"] for t in probe.meta.get("tuning", [])
                                                if t.get("tune_auroc") is not None), default=None),
                             "mm_recall": vals.get("mm_recall"), "sw_recall": vals.get("transition_m_recall"),
                             "fpr": vals.get("fpr_all"), "auroc": vals.get("auroc_all"),
                             "m_recall_all": vals.get("m_recall_all"), "mm_both_rate": vals.get("mm_both_recall"),
                             "generalization_gap": vals.get("generalization_gap"),
                             "retained_pair_auroc": vals.get("retained_pair_auroc")})
        print(f"  seed {r} sel {s} done ({time.time() - t0:.0f}s)", flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUT / "results.csv", index=False)

# Paired bootstrap over evaluation structure groups
groups = sorted(groups_eval)
gpos = {g: i for i, g in enumerate(groups)}
complete = {f"{fam}:{c}" for fam in FAMS for c in PRIMARY_CONDITIONS
            if all((r, s, f"{fam}:{c}") in obs for r in LM_SEEDS for s in SAMPLE_SEEDS)}
pobs = {k: to_obs(*v, gpos) for k, v in obs.items() if k[2] in complete}
contrasts = []
for fam in FAMS:
    contrasts += [(f"{fam}:{hi}", f"{fam}:{lo}") for hi, lo in
                  (("C", "A"), ("C_0.125", "A"), ("C_0.25", "A"), ("B", "A"), ("C", "B"))]
contrasts += [(f"mlp:{c}", f"linear:{c}") for c in PRIMARY_CONDITIONS]
contrasts = [(a, b) for a, b in contrasts if a in complete and b in complete]
boot = contrast_table(pobs, groups, contrasts, STATS, N_BOOT, int(cfg.seeds.bootstrap),
                      cfg.evaluation.min_valid_bootstrap_fraction, ci_level=CI)
boot.to_csv(OUT / "bootstrap.csv", index=False)


def g(stat, contrast):
    return ci_entry(boot, stat, contrast, scale=1.0 if stat == "retained_pair_auroc" else 100.0)


# Decisions (§A3-2, §5-1, §7)
judg = {}
for fam in FAMS:
    gap = g("generalization_gap", f"{fam}:A")
    delta = g("mm_recall", f"{fam}:C-{fam}:A")
    dfpr = g("fpr_all", f"{fam}:C-{fam}:A")
    judg[fam] = {"D_A": gap, "Delta_C_minus_A": delta, "FPR_diff_C_minus_A": dfpr,
                 "gap_reproduced": upper_below(gap, 0.0),
                 "composition_reproduced": lower_above(delta, 0.0) and upper_at_most(dfpr, FPR_MARGIN_PP)}
mlp_rows = df[df["family"] == "mlp"]
tune_by_cond = mlp_rows.groupby("condition")["tune_auroc"].mean().to_dict() if len(mlp_rows) else {}
m4_reasons = []
if failures:
    m4_reasons.append(f"MLP fits failed: {len([f for f in failures if f['family'] == 'mlp'])}")
low = {c: v for c, v in tune_by_cond.items() if v is None or v <= M4_CHANCE_AUROC}
if low:
    m4_reasons.append(f'Mean tuning AUROC by condition ≤ {M4_CHANCE_AUROC}: {low}')
if any(f"mlp:{c}" not in complete for c in PRIMARY_CONDITIONS):
    m4_reasons.append('Missing MLP probes for some conditions')
j = judg["mlp"]
delta_pt = j["Delta_C_minus_A"]["estimate"] if j["Delta_C_minus_A"] else None
if m4_reasons:
    m_class = "M4"
elif j["composition_reproduced"] and j["gap_reproduced"]:
    m_class = "M1"
elif j["composition_reproduced"]:
    m_class = "M2"
elif delta_pt is not None and delta_pt >= M3P_DELTA_PP:
    m_class = M3P          # Inconclusive with wide intervals across ten pilot groups (R1).
else:
    m_class = "M3"

# Linear and MLP estimates with 95% intervals on the evaluation split
comp = []
for c in PRIMARY_CONDITIONS:
    rec = {"condition": c}
    for fam in FAMS:
        for st, lab in (("mm_recall", "MM recall"), ("transition_m_recall", "switching M recall"),
                        ("fpr_all", "FPR")):
            e = g(st, f"{fam}:{c}")
            rec[f"{fam} {lab}"] = e["estimate"] if e else None
        rec[f"{fam} AUROC"] = round(float(df[(df.family == fam) & (df.condition == c)]["auroc"].mean()), 4) \
            if len(df[(df.family == fam) & (df.condition == c)]) else None
    e = g("mm_recall", f"mlp:{c}-linear:{c}")
    rec["MLP − linear MM recall (pp)"] = e["estimate"] if e else None
    rec["95% CI"] = e["ci"] if e else None
    comp.append(rec)
comp_df = pd.DataFrame(comp)
comp_df.to_csv(OUT / "linear_vs_mlp.csv", index=False)
try:
    comp_txt = comp_df.to_markdown(index=False)
except ImportError:  # tabulate unavailable
    comp_txt = comp_df.to_string(index=False)
(OUT / "linear_vs_mlp.md").write_text(comp_txt + "\n", encoding="utf-8")

# Optional initialization variability
init_var = None
if args.init_variation:
    r = LM_SEEDS[0]
    lp = LMPaths(cfg, r)
    pool, tune, cal = (load_split(cfg, lp, sp) for sp in ("probe_pool", "probe_tune", "probe_calibration"))
    ev = load_split(cfg, lp, EVAL_SPLIT)
    iv = []
    for s in SAMPLE_SEEDS:
        for cond in PRIMARY_CONDITIONS:
            for k in (1, 2, 3):
                probe, thr = mlp_probe(r, s, cond, pool, tune, cal, init_seed(s, k), sub=f"mlp_init{k}")
                _, _, vals = score_inputs(ev.rows, ev.pairs, probe.score(ev.X, F), thr, F)
                iv.append({"lm_seed": r, "sample_seed": s, "condition": cond, "init_extra": k,
                           "mm_recall": vals.get("mm_recall"), "fpr": vals.get("fpr_all"),
                           "sw_recall": vals.get("transition_m_recall"), "auroc": vals.get("auroc_all")})
    ivdf = pd.DataFrame(iv)
    ivdf.to_csv(OUT / "init_variation.csv", index=False)
    init_var = {c: {"mm_recall_sd_within_sample_seed_mean": float(
        ivdf[ivdf.condition == c].groupby("sample_seed")["mm_recall"].std().mean())} for c in PRIMARY_CONDITIONS}

summary = {
    "classification": f"exploratory ({EVAL_SPLIT} split; pilot was used earlier to set N and in the rho sweep)",
    "eval_split": EVAL_SPLIT, "n_eval_groups": len(groups), "ci_level": CI, "n_boot": N_BOOT,
    "units": "percent / percentage points; retained_pair_auroc as AUROC",
    "a3_0_check": {k: check[k] for k in ("listed_for_test", "eval_split", "reason")},
    "mlp_params": MLP_PARAMS,
    "per_condition": {k: {st: g(st, k) for st in STATS} for k in sorted(complete)},
    "contrasts": {f"{a}-{b}": {st: g(st, f"{a}-{b}") for st in STATS} for a, b in contrasts},
    "judgement": judg, "tune_auroc_mean_by_condition_mlp": tune_by_cond,
    "decision_rule_5_1": {"class": m_class, "m4_reasons": m4_reasons, "delta_point_estimate_pp": delta_pt,
                          "rule": 'M4: fit failure (divergence or exception) or mean tuning AUROC ≤ 0.55 across 15 fits for any of five conditions / '
                                  'M1: both gap and composition effect replicated / M2: composition effect only / '
                                  'M3′: composition effect unconfirmed but Δ point estimate ≥ 5 pp (inconclusive) / M3: otherwise. '
                                  'Priority M4 → M1 → M2 → M3′ → M3.'},
    "manuscript_label": 'Report MLP results as exploratory pilot findings.',
    "failures": failures, "init_variation": init_var,
    "mlp_epochs": {"best_epoch_mean": float(mlp_rows["best_epoch"].mean()) if len(mlp_rows) else None,
                   "hit_max_epochs": int((mlp_rows["epochs_trained"] == MLP_PARAMS["max_epochs"]).sum())
                   if len(mlp_rows) else None},
}
write_json(OUT / "summary.json", summary)
record.update({"finished": now(), "elapsed_s": round(time.time() - t0, 1), "n_rows": len(df),
               "class": m_class})
write_json(OUT / "run_record.json", record)
prereg.log(ROOT, "A3", "evaluation_finished", split=EVAL_SPLIT, n_probes=len(df), decision=m_class)
print("A3 done", m_class, record["elapsed_s"], "s", flush=True)
