"""A1-6 to A1-8. Run the independent OLMo replication and secondary Pythia-410M comparison. The registered §5 plan sets MLP role, interval level 1 − 0.05/k and optional fixed ρ=0.75. Check the pool budget, fit and calibrate probes, and run the label control before test access. Use --prepare-only to stop here. Log each family once. Resume interruptions with the same command. Reopening requires --reopen and yields exploratory results. Compute H4a/H4b with 5,000 paired draws over 19 groups, then compare with the selected output baseline and report yields."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--config", default="configs/journal_olmo2.yaml")
ap.add_argument("--reason", default=None)
ap.add_argument("--reopen", default=None, help='Reason for reassessing a probe family (exploratory)')
ap.add_argument("--mlp", default=None, choices=["off", "secondary", "h4a", "coprimary"], help='Simulation checks only')
ap.add_argument("--ci", type=float, default=None, help='Simulation checks only (use the registered value if available)')
ap.add_argument("--extra-rho", type=float, default=None, help='Simulation checks only (use the registered value if available)')
ap.add_argument("--prepare-only", action="store_true", help='Run stages 1–4 before accessing the test split')
ap.add_argument("--skip-logit-baseline", action="store_true")
ap.add_argument("--device", default="auto")
ap.add_argument("--out", default=None)
ap.add_argument("--reference-config", default="configs/confirmatory.yaml")
ap.add_argument("--no-prereg", action="store_true", help='Small-model or simulation checks only')
args = ap.parse_args()
ROOT = Path(args.root).resolve()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from memprobe.bootstrap import contrast_table, per_seed_table  # noqa: E402
from memprobe.calibration import calibrate  # noqa: E402
from memprobe.config import load_config  # noqa: E402
from memprobe.dataset import load_split  # noqa: E402
from memprobe.manifest import MemprobeError, read_json  # noqa: E402
from memprobe.paths import LMPaths, run_dir  # noqa: E402
from memprobe.pipeline import (DesignCache, _encode_for, _judge_claims_retained, stage_calibrate,  # noqa: E402
                               stage_fit, stage_label_permutation, stage_select)
from memprobe.probe import FittedProbe, tune_and_fit  # noqa: E402
from memprobe.runctx import RunContext  # noqa: E402
from memprobe_journal import prereg  # noqa: E402
from memprobe_journal.common import (PRIMARY_CONDITIONS, a1_out, ci_entry, load_frozen_selection, now,  # noqa: E402
                                     rho_name, score_inputs, selection_for, to_obs, train_xy, write_json)
from memprobe_journal.decisions import SECONDARY_CI, plan  # noqa: E402

SCRIPT = Path(__file__).resolve()
TEST = "probe_test"
STATS = ["mm_recall", "transition_m_recall", "generalization_gap", "fpr_all", "fpr_G", "fpr_O", "m_recall_all",
         "mm_both_recall", "retained_pair_auroc"]
PLANNED = (("C", "A"), ("B", "A"), ("C", "B"), ("C_0.125", "A"), ("C_0.25", "A"))
SURFACES = ["surface_prompt_only", "surface_prompt_plus_mapping", "surface_generator_info"]
RETAINED_SHARE = {"A": 0.0, "C_0.125": 12.5, "C_0.25": 25.0, "C": 50.0}

cfg = load_config(ROOT / args.config)
if args.no_prereg:
    if cfg.model.source == "huggingface":
        raise MemprobeError('Use --no-prereg only for small-model or simulation checks.')
    reg = None
else:
    reg = prereg.verify(ROOT, "A1", [SCRIPT])
OUT_DEFAULT, ROLE = a1_out(ROOT, cfg)
OUT = Path(args.out) if args.out else OUT_DEFAULT
if reg is not None:
    PLAN = plan(reg["section5_inputs"])["A1"]
    if any(v is not None for v in (args.mlp, args.ci, args.extra_rho)):
        raise MemprobeError('Omit --mlp/--ci/--extra-rho for registered runs. Section 5 determines the plan.')
    MLP_ROLE, CI = PLAN["mlp_role"], PLAN["ci_level"]
    EXTRA = PLAN["extra_rho_secondary"]
else:
    PLAN = None
    MLP_ROLE, CI = args.mlp or "off", args.ci or 0.975
    EXTRA = [args.extra_rho] if args.extra_rho is not None else []
if ROLE not in ("independent_replication", "size_axis_secondary") and reg is not None:
    raise MemprobeError(f'Run not registered for A1: {cfg.run_name}')
CONFIRMATORY = ROLE == "independent_replication"   # 410M uses the same criteria as a secondary analysis (§6).
conds = list(cfg.selection.conditions)
if sorted(conds) != sorted(PRIMARY_CONDITIONS):
    raise MemprobeError(f'Conditions differ from the main experiment: {conds}')
pool_check = OUT / "pool_check.json"
if not pool_check.exists():
    raise MemprobeError('Missing §A1-5 pool_check.json. Run a1_pool_check.py first.')
if read_json(pool_check)["decided_N"] != cfg.selection.n_pairs:
    raise MemprobeError('Configured N differs from the §A1-5 decision.')
precheck = read_json(OUT / "precheck_tokenizer.json") if (OUT / "precheck_tokenizer.json").exists() else None
logit_method = precheck["decision"]["logit_baseline"] if precheck else "first_token"
ctx = RunContext(cfg, echo=False)
dc = DesignCache(ctx)
t0 = time.time()

# Steps 1–4 before test access
families = ["activation", *SURFACES] + (["mlp_journal"] if MLP_ROLE != "off" else [])
for r in cfg.seeds.lm:
    for s in cfg.seeds.selection:
        stage_select(ctx, r, s, conds, dc)
        for fam in ["activation", *SURFACES]:
            stage_fit(ctx, r, s, fam, conds, dc)
            stage_calibrate(ctx, r, s, fam, conds, dc)
    print(f"  probes ready seed {r} ({time.time() - t0:.0f}s)", flush=True)
if MLP_ROLE != "off" or EXTRA:
    from memprobe.manifest import guard_existing, sha256_json, write_lineage

    from memprobe_journal.mlp import fit_calibrated_mlp, init_seed, resolve_device
    device = resolve_device(args.device)
    for r in cfg.seeds.lm:
        lp = LMPaths(cfg, r)
        pool, tune, cal = (load_split(cfg, lp, sp) for sp in ("probe_pool", "probe_tune", "probe_calibration"))
        tune_is_m = (tune.rows["behavior_label"] == "M").to_numpy()
        for s in cfg.seeds.selection:
            if MLP_ROLE != "off":
                for c in conds:
                    fit_calibrated_mlp(ctx.probe_dir(r, s, "mlp_journal", c), load_frozen_selection(ctx.dir, r, s, c),
                                       pool, tune, cal, cfg.selection.n_pairs, cfg, ctx.F, init_seed(s), device)
            for rho in EXTRA:  # §5-2 S: secondary fixed-ρ linear probes with the main fitting and calibration functions.
                d = ctx.probe_dir(r, s, "activation_extra", rho_name(rho))
                sel = selection_for(rho, pool.pairs, ctx.dir, cfg.selection.n_pairs, r, s)
                lin = {"stage": "journal_extra_rho", "rho": rho, "selection_sha256": sha256_json(sel["pair_id"].tolist()),
                       "probe": cfg.probe.model_dump(mode="json"), "calibration": cfg.calibration.model_dump(mode="json")}
                if guard_existing(d, lin, f"extra {rho}") and (d / "thresholds.json").exists():
                    continue
                _, Xtr, y = train_xy(pool, sel, cfg.selection.n_pairs)
                p, _ = tune_and_fit(Xtr, y, tune.X, tune_is_m, cfg.probe, ctx.F)
                p.save(d)
                write_json(d / "thresholds.json", calibrate(p.score(cal.X, ctx.F), cal.rows["behavior_label"].to_numpy(),
                                                            cfg.calibration, ctx.F))
                write_lineage(d, lin)
        print(f"  MLP/extra ready seed {r} ({time.time() - t0:.0f}s)", flush=True)
if not (ctx.dir / "controls" / "label_permutation.csv").exists():
    stage_label_permutation(ctx, conds, dc)
perm = pd.read_csv(ctx.dir / "controls" / "label_permutation.csv")
if args.prepare_only:
    print('prepare-only: finished without accessing the test split', flush=True)
    sys.exit(0)
if not args.reason:
    raise MemprobeError('Test evaluation requires --reason for the access log.')

# Step 5. Access log
access_path = OUT / "test_access_log.jsonl"


def _append_access(rec: dict) -> None:
    access_path.parent.mkdir(parents=True, exist_ok=True)
    with open(access_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def open_test(family: str) -> str:
    prev = [json.loads(x) for x in access_path.read_text(encoding="utf-8").splitlines() if x.strip()] \
        if access_path.exists() else []
    mine = [e for e in prev if e["family"] == family and e["model_key"] == cfg.model_key()]
    n_prev = sum(1 for e in mine if e["event"] == "probe_test_opened")
    n_done = sum(1 for e in mine if e["event"] == "probe_test_completed")
    if n_prev and not n_done and not args.reopen:
        # If the initial evaluation stops before writing all results, reuse the same probes, verified code and bootstrap seed.
        # Record the deterministic restart as a continuation of the initial evaluation.
        cls, event, number = "first evaluation", "probe_test_resumed", n_prev
    elif n_prev and not args.reopen:
        raise MemprobeError(f'{family} test was accessed {n_prev} times. Supply a reason with --reopen.')
    else:
        cls = "first evaluation" if n_prev == 0 else "re-evaluation (exploratory)"
        event, number = "probe_test_opened", n_prev + 1
    _append_access({"ts": now(), "event": event, "model_key": cfg.model_key(), "family": family,
                    "reason": args.reopen if args.reopen and n_prev else args.reason, "access_number": number,
                    "classification": cls, "prereg_registered": reg["registered"] if reg else None})
    prereg.log(ROOT, "A1", event, family=family, access_number=number,
               code_sha256=prereg.code_hashes(ROOT, [SCRIPT]))
    return cls


def close_test(family: str) -> None:
    """Write after all results. Without this marker an interrupted initial evaluation can resume."""
    _append_access({"ts": now(), "event": "probe_test_completed", "model_key": cfg.model_key(), "family": family})
    prereg.log(ROOT, "A1", "probe_test_completed", family=family)


# Step 6. Evaluate by family
def reuse_family(fam: str):
    """Restore completed families from saved predictions without new test access."""
    d = OUT / "eval_probe_test" / fam
    if args.reopen or not (d / "claims.json").exists():
        return None
    inp_all = pd.read_parquet(d / "predictions.parquet")
    ps_all = pd.read_parquet(d / "pair_scores.parquet")
    gl = sorted(set(inp_all["group_id"]))
    gpos = {g: i for i, g in enumerate(gl)}
    pobs = {}
    for (r, s, c), inp in inp_all.groupby(["lm_seed", "selection_seed", "condition"]):
        ps = ps_all[(ps_all.lm_seed == r) & (ps_all.selection_seed == s) & (ps_all.condition == c)]
        pobs[(int(r), int(s), c)] = to_obs(inp, ps, gpos)
    prereg.log(ROOT, "A1", "test_results_reused", family=fam)
    return (pd.read_csv(d / "metrics_table.csv"), pd.read_csv(d / "bootstrap.csv"), read_json(d / "claims.json"),
            pobs, gl)


def family_role(fam: str) -> tuple[str, float, dict]:
    """Return role, confidence level and roles by hypothesis. Decision 8 assigns 1 − 0.05/k for confirmatory tests and unadjusted 95% otherwise."""
    if fam == "activation":
        r = {"H4a": "confirmatory", "H4b": "confirmatory"} if CONFIRMATORY else {"H4a": "secondary", "H4b": "secondary"}
        return ("primary" if CONFIRMATORY else "size-axis secondary (410M)"), CI, r
    if fam == "mlp_journal":
        if CONFIRMATORY and MLP_ROLE in ("h4a", "coprimary"):
            return f"MLP {MLP_ROLE}", CI, {"H4a": "confirmatory",
                                           "H4b": "confirmatory" if MLP_ROLE == "coprimary" else "descriptive"}
        return "MLP secondary", SECONDARY_CI, {"H4a": "secondary", "H4b": "secondary"}
    if fam == "activation_extra":
        return "fixed rho secondary (S)", SECONDARY_CI, {}
    return "control (surface features)", CI, {"H4a": "control", "H4b": "control"}


def evaluate_family(fam: str, fam_conds: list[str], judge: bool = True):
    cached = reuse_family(fam)
    if cached is not None:
        return cached
    feat_fam = fam if fam.startswith("surface_") else "activation"
    role, ci_level, hyp_roles = family_role(fam)
    cls = open_test(fam)
    rows, obs, groups = [], {}, set()
    for r in cfg.seeds.lm:
        sd, raw = dc.features(r, feat_fam, TEST, allow_test=True)
        groups |= set(sd.rows["group_id"])
        for s in cfg.seeds.selection:
            for c in fam_conds:
                d = ctx.probe_dir(r, s, fam, c)
                probe, thr = FittedProbe.load(d), read_json(d / "thresholds.json")
                inp, ps, vals = score_inputs(sd.rows, sd.pairs, probe.score(_encode_for(probe, raw), ctx.F), thr,
                                             ctx.F)
                obs[(r, s, c)] = (inp, ps)
                rows.append({"model": cfg.model_key(), "family": fam, "lm_seed": r, "selection_seed": s,
                             "condition": c, "split": TEST, "threshold": thr["threshold_value"],
                             "C_reg": probe.c_reg, "weight_decay": probe.meta.get("chosen_weight_decay"), **vals})
    gl = sorted(groups)
    gpos = {g: i for i, g in enumerate(gl)}
    pobs = {k: to_obs(*v, gpos) for k, v in obs.items()}
    contrasts = [(a, b) for a, b in PLANNED] if judge else []
    boot = contrast_table(pobs, gl, contrasts, STATS, cfg.evaluation.bootstrap_replicates, cfg.seeds.bootstrap,
                          cfg.evaluation.min_valid_bootstrap_fraction, ci_level=ci_level)
    mt = pd.DataFrame(rows)
    claims = {"role": role, "ci_level": ci_level, "access": cls}
    if judge:
        j = _judge_claims_retained(boot, mt, cfg)   # Keep the criteria and use ci_level above.
        claims.update({"H4a": {**j["H1"], "role": hyp_roles["H4a"]}, "H4b": {**j["H2"], "role": hyp_roles["H4b"]},
                       "auxiliary": j["auxiliary"]})
    seeds_tbl = pd.concat([per_seed_table(pobs, gl, st, hi, lo) for st in ("mm_recall", "fpr_all")
                           for hi, lo in contrasts], ignore_index=True) if contrasts else pd.DataFrame()
    d = OUT / "eval_probe_test" / fam
    d.mkdir(parents=True, exist_ok=True)
    keyed = [(k, v) for k, v in sorted(obs.items(), key=lambda x: str(x[0]))]
    pd.concat([v[0].assign(lm_seed=k[0], selection_seed=k[1], condition=k[2]) for k, v in keyed],
              ignore_index=True).to_parquet(d / "predictions.parquet", index=False)
    pd.concat([v[1].assign(lm_seed=k[0], selection_seed=k[1], condition=k[2]) for k, v in keyed],
              ignore_index=True).to_parquet(d / "pair_scores.parquet", index=False)
    mt.to_csv(d / "metrics_table.csv", index=False)
    boot.to_csv(d / "bootstrap.csv", index=False)
    seeds_tbl.to_csv(d / "per_seed_contrasts.csv", index=False)
    write_json(d / "claims.json", claims)
    close_test(fam)
    return mt, boot, claims, pobs, gl


results, claims_all, boots, main_obs = [], {}, {}, None
for fam in families:
    mt, boot, cl, pobs, gl = evaluate_family(fam, conds)
    results.append(mt)
    claims_all[fam] = cl
    boots[fam] = boot
    if fam == "activation":
        main_obs, groups = pobs, gl
    print(f"  {fam} [{cl['role']}, {cl['ci_level']:.4f}]: H4a={cl['H4a']['status']} H4b={cl['H4b']['status']} "
          f"({time.time() - t0:.0f}s)", flush=True)
extra_summary = None
if EXTRA:  # §5-2 S: compare fixed ρ with A and C (linear, secondary 95%).
    names = [rho_name(x) for x in EXTRA]
    mt_x, _, _, pobs_x, _ = evaluate_family("activation_extra", names, judge=False)
    results.append(mt_x)
    xboot = contrast_table({**main_obs, **pobs_x}, groups, [(n, b) for n in names for b in ("A", "C")],
                           ["mm_recall", "transition_m_recall", "fpr_all"], cfg.evaluation.bootstrap_replicates,
                           cfg.seeds.bootstrap, cfg.evaluation.min_valid_bootstrap_fraction, ci_level=SECONDARY_CI)
    xboot.to_csv(OUT / "eval_probe_test" / "activation_extra" / "contrasts.csv", index=False)
    extra_summary = {f"{n}-{b}": {st: ci_entry(xboot, st, f"{n}-{b}") for st in ("mm_recall", "fpr_all")}
                     for n in names for b in ("A", "C")} | {"role": "secondary (S), 95%"}

# Step 7. Output logit baseline
baseline = None
bdir = OUT / "eval_probe_test" / "output_logit"
if not args.skip_logit_baseline and (bdir / "summary.json").exists() and not args.reopen:
    baseline = read_json(bdir / "summary.json")
    prereg.log(ROOT, "A1", "test_results_reused", family="output_logit")
elif not args.skip_logit_baseline:
    from memprobe_journal.logit_baseline import baseline_scores
    open_test(f"output_logit_{logit_method}")
    gpos = {g: i for i, g in enumerate(groups)}
    per_seed, bobs = {}, {}
    for r in cfg.seeds.lm:
        sc = baseline_scores(cfg, r, ["probe_calibration", TEST], logit_method)
        sd_c, z_c, _ = sc["probe_calibration"]
        thr = calibrate(z_c, sd_c.rows["behavior_label"].to_numpy(), cfg.calibration, ctx.F)
        sd_t, z_t, extra = sc[TEST]
        inp, ps, vals = score_inputs(sd_t.rows, sd_t.pairs, z_t, thr, ctx.F)
        per_seed[str(r)] = {"values": vals, "threshold": thr,
                            "tokenization": {k: v for k, v in extra.items() if k != "z_first_token"}}
        for s in cfg.seeds.selection:
            bobs[(r, s, "output_logit")] = to_obs(inp, ps, gpos)
            for c in conds:
                bobs[(r, s, c)] = main_obs[(r, s, c)]
    bboot = contrast_table(bobs, groups, [(c, "output_logit") for c in conds],
                           ["mm_recall", "transition_m_recall", "fpr_all", "m_recall_all"],
                           cfg.evaluation.bootstrap_replicates, cfg.seeds.bootstrap,
                           cfg.evaluation.min_valid_bootstrap_fraction, ci_level=CI)
    bdir.mkdir(parents=True, exist_ok=True)
    bboot.to_csv(bdir / "bootstrap.csv", index=False)
    baseline = {"method": logit_method, "per_seed": per_seed,
                "mean": {k: float(np.mean([v["values"][k] for v in per_seed.values()
                                           if v["values"].get(k) is not None]))
                         for k in ("mm_recall", "transition_m_recall", "fpr_all", "auroc_all")},
                "condition_minus_baseline": {f"{c}-output_logit": {st: ci_entry(bboot, st, f"{c}-output_logit")
                                                                   for st in ("mm_recall", "fpr_all")}
                                             for c in conds}}
    write_json(bdir / "summary.json", baseline)
    close_test(f"output_logit_{logit_method}")
if baseline is not None:
    results.append(pd.DataFrame([{"model": cfg.model_key(), "family": f"output_logit_{baseline['method']}",
                                  "lm_seed": int(r), "selection_seed": None, "condition": None, "split": TEST,
                                  "threshold": v["threshold"]["threshold_value"], **v["values"]}
                                 for r, v in baseline["per_seed"].items()]))

# Step 8. Yields, results, summary and plots
yields = []
for r in cfg.seeds.lm:
    for sp in ("probe_pool", "probe_tune", "probe_calibration", "pilot", TEST):
        sd = load_split(cfg, LMPaths(cfg, r), sp, with_activations=False, _allow_test=sp == TEST)
        lab = sd.rows["behavior_label"].value_counts(normalize=True)
        pt = sd.pairs["pair_type"]
        yields.append({"model": cfg.model_key(), "lm_seed": r, "split": sp, "n_inputs": len(sd.rows),
                       "M": float(lab.get("M", 0)), "G": float(lab.get("G", 0)), "O": float(lab.get("O", 0)),
                       "MM_pairs": float((pt == "MM").mean()), "GG_pairs": float((pt == "GG").mean()),
                       "switching_pairs": float(pt.isin(["MG", "GM"]).mean()),
                       "O_containing_pairs": float((~sd.pairs["mg_only"]).mean())})
pd.DataFrame(yields).to_csv(OUT / "yields.csv", index=False)
pd.concat(results, ignore_index=True).to_csv(OUT / "results.csv", index=False)


def g(fam, stat, contrast):
    return ci_entry(boots[fam], stat, contrast, scale=1.0 if stat == "retained_pair_auroc" else 100.0)


summary = {
    "created": now(), "model_key": cfg.model_key(), "model_id": cfg.model.id, "revision": cfg.model.revision,
    "setting": {"ratio": cfg.training.selected_memory_target_ratio, "epoch": cfg.training.selected_epoch,
                "N": cfg.selection.n_pairs}, "model_role": ROLE, "confirmatory_ci_level": CI,
    "n_test_groups": len(groups), "plan": PLAN, "primary": "activation (linear)", "mlp_role": MLP_ROLE,
    "hypotheses": {fam: {k: claims_all[fam][k] for k in ("role", "ci_level", "H4a", "H4b")} for fam in families},
    "fixed_rho_secondary": extra_summary,
    "h4c_note": 'Assess H4c using a2_nested_cv.py --experiment A1 at the same confidence level.' if PLAN and PLAN["h4c_registered"]
    else None,
    "per_condition": {fam: {c: {st: g(fam, st, c) for st in ("mm_recall", "transition_m_recall", "fpr_all")}
                            for c in conds} for fam in families},
    "contrasts": {fam: {f"{a}-{b}": {st: g(fam, st, f"{a}-{b}") for st in ("mm_recall", "fpr_all")}
                        for a, b in PLANNED} for fam in families},
    "output_logit_baseline": baseline,
    "label_permutation": perm.groupby("condition")["tune_auroc"].mean().to_dict(),
    "cross_model_note": 'Report between-model effect differences descriptively without testing them (§A1-7).',
}
write_json(OUT / "summary.json", summary)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def fig1(ax_a, ax_b, getter, label, color, dx):
        xs = [RETAINED_SHARE[c] for c in ("A", "C_0.125", "C_0.25", "C")]
        for st, mk, face, lab in (("mm_recall", "o", color, "MM"), ("transition_m_recall", "s", "white", "switching M")):
            es = [getter(st, c) for c in ("A", "C_0.125", "C_0.25", "C")]
            e = [x["estimate"] for x in es]
            ax_a.errorbar([x + dx for x in xs], e, yerr=[[a - x["ci"][0] for a, x in zip(e, es)],
                                                         [x["ci"][1] - a for a, x in zip(e, es)]],
                          fmt=mk + "-", mfc=face, mec=color, color=color, capsize=1.5, ms=3.5,
                          label=f"{label} {lab}")
        es = [getter("fpr_all", c) for c in ("A", "C_0.125", "C_0.25", "C")]
        e = [x["estimate"] for x in es]
        ax_b.errorbar([x + dx for x in xs], e, yerr=[[a - x["ci"][0] for a, x in zip(e, es)],
                                                     [x["ci"][1] - a for a, x in zip(e, es)]],
                      fmt="^-", color=color, capsize=1.5, ms=3.5, label=label)

    mname = cfg.model.id.split("/")[-1]
    tag = "olmo" if ROLE == "independent_replication" else cfg.active_model.replace(".", "p")
    for name, models in ((f"fig1_{tag}.png", [(mname, lambda st, c: g("activation", st, c), "#2a78d6", 0)]),
                         (f"fig_pythia1p4b_vs_{tag}.png", None)):
        if models is None:
            if not (ROOT / args.reference_config).exists():
                continue
            ref = load_config(ROOT / args.reference_config)
            rp = run_dir(ref, LMPaths(ref, ref.seeds.lm[0]).lm_tag) / "eval_probe_test" / "activation" / "bootstrap.csv"
            if not rp.exists():
                continue
            pb = pd.read_csv(rp)  # Read existing main results without accessing the test split again.
            models = [(f"Pythia-1.4B ({round(100 * float(pb['ci_level'].iloc[0]), 2)}% CI)",
                       lambda st, c: ci_entry(pb, st, c), "#eb6834", -0.8),
                      (f"{mname} ({round(100 * CI, 2)}% CI)", lambda st, c: g("activation", st, c), "#2a78d6", 0.8)]
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.5, 4.4), gridspec_kw={"height_ratios": [2, 1.2]})
        for lab_, getter, col, dx in models:
            fig1(a1, a2, getter, lab_, col, dx)
        a1.set_ylabel("Recall (%)")
        a2.set_ylabel("FPR (%)")
        a2.axhline(5, ls=":", color="#52514e", lw=0.7)
        for ax, t in ((a1, "(a)"), (a2, "(b)")):
            ax.set_xlabel("Retained share of training pairs (%)")
            ax.text(-0.16, 1.02, t, transform=ax.transAxes, fontsize=8)
        a1.legend(frameon=False, fontsize=6)
        a1.set_title(f"test split, {round(100 * CI, 2)}% CI", fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / name, dpi=300)
except Exception as e:  # noqa: BLE001 — plotting failures leave results intact
    print("figure skipped:", e, flush=True)
prereg.log(ROOT, "A1", "evaluation_finished", families=families,
           decisions={f: {k: claims_all[f][k]["status"] for k in ("H4a", "H4b")} for f in families})
print("A1 done", round(time.time() - t0, 1), "s", flush=True)
