"""Select training pairs, fit probe families on shared selections, calibrate, evaluate and analyze pairs (SRS §§11–14)."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from .bootstrap import ProbeObs, contrast_table, per_seed_table
from .calibration import calibrate
from .dataset import SplitData, load_split
from .data.splits import load_prompts
from .labels import y_binary
from .manifest import (EventLog, MemprobeError, Stage, atomic_write_json, atomic_write_parquet, atomic_write_text,
                       derive_seed, guard_existing, now_iso, read_json, sha256_file, sha256_json, write_lineage)
from .metrics import metrics_by_presence, probe_metrics
from .probe import FittedProbe, SurfaceEncoder, auroc_or_none, fit_mlp, tune_and_fit
from .runctx import RunContext
from .score_pairs import PAIR_FORMULAS, WEIGHT_FORMULAS, pair_scores, weight_level_analysis
from .selection import distribution_audit, select_all
from .tasks import get_task

MAIN = "activation"
TRAIN_SPLIT, TUNE_SPLIT, CAL_SPLIT = "probe_pool", "probe_tune", "probe_calibration"


# ----------------------------------------------------------------------------- design matrices
class DesignCache:
    """Cache split data and family-specific features."""

    def __init__(self, ctx: RunContext):
        self.ctx = ctx
        self._split: dict = {}
        self._prompts: dict = {}

    def split(self, lm_seed: int, split: str, layer: str | None = None, allow_test: bool = False) -> SplitData:
        k = (lm_seed, split, layer)
        if k not in self._split:
            self._split[k] = load_split(self.ctx.cfg, self.ctx.lp(lm_seed), split, layer=layer,
                                        _allow_test=allow_test)
            lp = self.ctx.lp(lm_seed)
            self.ctx.record_inputs(f"seed{lm_seed}:{split}:{layer or 'main'}", [lp.labels(split)])
        return self._split[k]

    def prompt_rows(self, split: str) -> dict[str, dict]:
        if split not in self._prompts:
            self._prompts[split] = {r["row_uid"]: r for r in load_prompts(self.ctx.cfg, split)}
        return self._prompts[split]

    def features(self, lm_seed: int, family: str, split: str, allow_test: bool = False):
        """Return SplitData and raw activation arrays or surface feature dictionaries."""
        if family.startswith("surface_"):
            level = family[len("surface_"):]
            sd = self.split_noact(lm_seed, split, allow_test)
            task = get_task(self.ctx.cfg.data.task)
            from .data.splits import DataPaths
            vocab = read_json(DataPaths(self.ctx.cfg).vocab)
            pr = self.prompt_rows(split)
            return sd, [task.surface_features(pr[u], vocab, level) for u in sd.rows["row_uid"]]
        layer = family[len("layer_"):] if family.startswith("layer_") else None
        sd = self.split(lm_seed, split, layer=layer, allow_test=allow_test)
        return sd, sd.X

    def split_noact(self, lm_seed: int, split: str, allow_test: bool = False) -> SplitData:
        k = (lm_seed, split, "__noact__")
        if k not in self._split:
            self._split[k] = load_split(self.ctx.cfg, self.ctx.lp(lm_seed), split, with_activations=False,
                                        _allow_test=allow_test)
        return self._split[k]


def _rows_of(sd: SplitData, pair_ids) -> np.ndarray:
    return np.nonzero(sd.rows["pair_id"].isin(set(pair_ids)).to_numpy())[0]


# ----------------------------------------------------------------------------- select
def stage_select(ctx: RunContext, lm_seed: int, sel_seed: int, conditions: list[str], dc: DesignCache) -> dict:
    cfg = ctx.cfg
    out_dir = ctx.sel_dir(lm_seed, sel_seed) / "selection"
    lineage_base = {"stage": "select", "labels_sha256": sha256_file(ctx.lp(lm_seed).labels(TRAIN_SPLIT)),
                    "n_pairs": cfg.selection.n_pairs, "c_fractions": cfg.selection.c_fractions,
                    "allow_twins": cfg.selection.allow_presence_twins_in_same_condition,
                    "formula_b": ctx.F.specs["balanced_subset_log_weight"].source_sha256()}
    todo = []
    for c in conditions:
        d = out_dir / c
        if guard_existing(d, {**lineage_base, "condition": c}, f"select {c}") and (d / "selection.parquet").exists():
            continue
        todo.append(c)
    if not todo:
        return {"skipped": conditions}
    with Stage(ctx.tracker, f"select:seed{lm_seed}:sel{sel_seed}", conditions=todo):
        sd = dc.split_noact(lm_seed, TRAIN_SPLIT)
        man, audit = select_all(sd.pairs, todo, cfg.selection.n_pairs, lm_seed, sel_seed, ctx.F,
                                cfg.selection.c_fractions, cfg.selection.allow_presence_twins_in_same_condition)
        for c in todo:
            d = out_dir / c
            atomic_write_parquet(d / "selection.parquet", man[man["condition"] == c])
            write_lineage(d, {**lineage_base, "condition": c})
        prev = read_json(out_dir / "selection_audit.json") if (out_dir / "selection_audit.json").exists() else {}
        prev.update({"pool": {k: audit[k] for k in ("pool_counts", "n_pairs_total", "o_excluded_pairs",
                                                  "o_excluded_fraction")},
                     **{f"condition_{c}": audit["conditions"][c] for c in todo},
                     f"overlap_{'_'.join(todo)}": audit["overlap"],
                     f"presence_twins_{'_'.join(todo)}": audit["presence_twins_within_condition"]})
        atomic_write_json(out_dir / "selection_audit.json", prev)
        atomic_write_parquet(out_dir / f"distribution_audit_{'_'.join(todo)}.parquet",
                             distribution_audit(man, sd.rows))
        # Combined selection_manifest.parquet for all conditions (SRS §21.1)
        all_sel = pd.concat([pd.read_parquet(p) for p in sorted(out_dir.glob("*/selection.parquet"))])
        atomic_write_parquet(ctx.sel_dir(lm_seed, sel_seed) / "selection_manifest.parquet", all_sel)
        ctx.log.log("select_done", lm_seed=lm_seed, selection_seed=sel_seed, conditions=",".join(todo),
                    pool=str(audit["pool_counts"]))
    return audit


def load_selection(ctx: RunContext, lm_seed: int, sel_seed: int, cond: str) -> pd.DataFrame:
    p = ctx.sel_dir(lm_seed, sel_seed) / "selection" / cond / "selection.parquet"
    if not p.exists():
        raise MemprobeError(f'Missing selection {p}. Run select first.')
    return pd.read_parquet(p)


# ----------------------------------------------------------------------------- fit
def _train_xy(sd: SplitData, raw, sel: pd.DataFrame):
    idx = _rows_of(sd, sel["pair_id"])
    labs = sd.rows["behavior_label"].to_numpy()[idx]
    if np.any(labs == "O"):
        raise MemprobeError('Selection error: O in training sample')
    y = np.array([y_binary(x) for x in labs])
    Xtr = raw[idx] if isinstance(raw, np.ndarray) else [raw[i] for i in idx]
    return idx, Xtr, y


def stage_fit(ctx: RunContext, lm_seed: int, sel_seed: int, family: str, conditions: list[str],
              dc: DesignCache) -> dict:
    cfg = ctx.cfg
    results = {}
    pool_sd, pool_raw = dc.features(lm_seed, family, TRAIN_SPLIT)
    tune_sd, tune_raw = dc.features(lm_seed, family, TUNE_SPLIT)
    tune_is_m = (tune_sd.rows["behavior_label"] == "M").to_numpy()
    common = None
    if family == "common_scaler":
        common = _common_scaler_setup(ctx, lm_seed, sel_seed, pool_raw, tune_raw, tune_is_m, conditions, pool_sd)
    for cond in conditions:
        d = ctx.probe_dir(lm_seed, sel_seed, family, cond)
        sel = load_selection(ctx, lm_seed, sel_seed, cond)
        lineage = {"stage": "fit", "family": family, "condition": cond, "selection_sha256": sha256_json(
            sel["pair_id"].tolist()), "probe": cfg.probe.model_dump(mode="json"),
            "formulas": [s["source_sha256"] for s in ctx.F.manifest()],
            "ext": cfg.extensions.mlp_probe.params if family == "mlp" else None}
        if guard_existing(d, lineage, f"fit {family}/{cond}") and (d / "probe_metadata.json").exists():
            results[cond] = "exists"
            continue
        with Stage(ctx.tracker, f"fit:{family}:seed{lm_seed}:sel{sel_seed}:{cond}"):
            idx, Xtr, y = _train_xy(pool_sd, pool_raw, sel)
            encoder = None
            if family.startswith("surface_"):
                encoder = SurfaceEncoder().fit(Xtr)
                Xtr, _ = encoder.transform(Xtr)
                Xtu, unseen_frac = encoder.transform(tune_raw)
            else:
                Xtu, unseen_frac = tune_raw, None
            if family == "mlp":
                probe, table = _fit_mlp_tuned(ctx, Xtr, y, Xtu, tune_is_m, lm_seed, sel_seed, cond)
            elif family == "common_scaler":
                probe, table = tune_and_fit(Xtr, y, Xtu, tune_is_m, cfg.probe, ctx.F, grid=[common["C"]],
                                            scaler=common["scaler"])
                probe.meta["common_C_table"] = common["table"]
            else:
                kind = "surface_logistic" if family.startswith("surface_") else None
                probe, table = tune_and_fit(Xtr, y, Xtu, tune_is_m, cfg.probe, ctx.F, kind=kind)
            probe.meta.update({"family": family, "condition": cond, "lm_seed": lm_seed, "selection_seed": sel_seed,
                               "n_train_inputs": int(len(y)), "n_train_M": int(y.sum()), "created": now_iso(),
                               "scaler_fit_scope": "common_probe_pool" if family == "common_scaler"
                               else "selected_train_only"})
            if encoder is not None:
                probe.meta["surface_encoder"] = encoder.to_json()
                probe.meta["tune_unseen_category_fraction"] = unseen_frac
            probe.save(d)
            atomic_write_json(d / "tuning.json", table)
            write_lineage(d, lineage)
            results[cond] = {"C": probe.meta.get("chosen_C"), "tune": table}
            ctx.log.log("fit_done", family=family, lm_seed=lm_seed, selection_seed=sel_seed, condition=cond,
                        chosen_C=probe.meta.get("chosen_C"))
    return results


def _fit_mlp_tuned(ctx, Xtr, y, Xtu, tune_is_m, lm_seed, sel_seed, cond):
    params = ctx.cfg.extensions.mlp_probe.params
    table, best = [], None
    for alpha in sorted(params.get("alpha_grid", [1e-4])):
        p = fit_mlp(Xtr, y, alpha, params, derive_seed("mlp", lm_seed, sel_seed, cond), ctx.F)
        au = auroc_or_none(tune_is_m, p.score(Xtu, ctx.F))
        table.append({"alpha": alpha, "tune_auroc": au, "converged": p.meta["fit"]["converged"]})
        if au is not None and (best is None or au > best[0] + ctx.cfg.probe.tie_tolerance):
            best = (au, p)
    if best is None:
        raise MemprobeError('MLP: all candidates failed')
    best[1].meta["tuning"] = table
    return best[1], table


def _common_scaler_setup(ctx, lm_seed, sel_seed, pool_raw, tune_raw, tune_is_m, conditions, pool_sd):
    """Use one unlabeled pool scaler per LM seed and a common C from mean tuning AUROC across three conditions."""
    scaler = ctx.F.fit_scaler(pool_raw)
    table = []
    for C in sorted(ctx.cfg.probe.c_grid):
        aus = []
        for cond in conditions:
            sel = load_selection(ctx, lm_seed, sel_seed, cond)
            _, Xtr, y = _train_xy(pool_sd, pool_raw, sel)
            p, _ = tune_and_fit(Xtr, y, tune_raw, tune_is_m, ctx.cfg.probe, ctx.F, grid=[C], scaler=scaler)
            aus.append(auroc_or_none(tune_is_m, p.score(tune_raw, ctx.F)))
        table.append({"C": C, "mean_tune_auroc": float(np.mean(aus)), "per_condition": aus})
    best = max(r["mean_tune_auroc"] for r in table)
    C = min(r["C"] for r in table if best - r["mean_tune_auroc"] <= ctx.cfg.probe.tie_tolerance)
    ctx.log.log("common_scaler_C", lm_seed=lm_seed, C=C,
                note='Shared scaler uses the unlabeled distribution of unselected training candidates')
    return {"scaler": scaler, "C": C, "table": table}


def load_probe(ctx: RunContext, lm_seed: int, sel_seed: int, family: str, cond: str) -> FittedProbe:
    d = ctx.probe_dir(lm_seed, sel_seed, family, cond)
    if not (d / "probe_metadata.json").exists():
        raise MemprobeError(f'Missing probe {d}. Run fit-probes first.')
    return FittedProbe.load(d)


def _encode_for(probe: FittedProbe, raw):
    if isinstance(raw, np.ndarray):
        return raw
    import json
    enc = SurfaceEncoder()
    spec = json.loads(probe.meta["surface_encoder"])
    enc.nums, enc.cats = spec["nums"], spec["cats"]
    X, _ = enc.transform(raw)
    return X


# ----------------------------------------------------------------------------- calibrate
def stage_calibrate(ctx: RunContext, lm_seed: int, sel_seed: int, family: str, conditions: list[str],
                    dc: DesignCache) -> dict:
    cal_sd, cal_raw = dc.features(lm_seed, family, CAL_SPLIT)
    out = {}
    for cond in conditions:
        d = ctx.probe_dir(lm_seed, sel_seed, family, cond)
        probe = load_probe(ctx, lm_seed, sel_seed, family, cond)
        lineage = {"stage": "calibrate", "probe_sha256": sha256_file(d / "probe_coefficients.npz"),
                   "calibration": ctx.cfg.calibration.model_dump(mode="json"),
                   "formula": ctx.F.specs["threshold_at_fpr"].source_sha256()}
        cal_dir = d / "calibration"
        if guard_existing(cal_dir, lineage, f"calibrate {family}/{cond}") and (d / "thresholds.json").exists():
            out[cond] = read_json(d / "thresholds.json")
            continue
        with Stage(ctx.tracker, f"calibrate:{family}:seed{lm_seed}:sel{sel_seed}:{cond}"):
            z = probe.score(_encode_for(probe, cal_raw), ctx.F)
            labs = cal_sd.rows["behavior_label"].to_numpy()
            thr = calibrate(z, labs, ctx.cfg.calibration, ctx.F)
            atomic_write_json(d / "thresholds.json", thr)
            atomic_write_parquet(cal_dir / "calibration_scores.parquet",
                                 pd.DataFrame({"row_uid": cal_sd.rows["row_uid"], "behavior_label": labs, "z": z}))
            write_lineage(cal_dir, lineage)
            for w in thr["warnings"]:
                ctx.log.log("calibration_warning", level="WARN", family=family, condition=cond, warning=w)
            out[cond] = thr
    return out


# ----------------------------------------------------------------------------- evaluate
def verify_freeze(ctx: RunContext) -> dict:
    cfg = ctx.cfg
    from .data.splits import SPLITS, DataPaths, load_prompts
    pre = cfg.root / "docs" / "preregistration.json"
    if not pre.exists():
        raise MemprobeError('Missing docs/preregistration.json. Run freeze first (SRS §8.2).')
    problems = []
    if sha256_file(pre) != cfg.freeze.preregistration_sha256:
        problems.append('preregistration_sha256 mismatch')
    if sha256_file(DataPaths(cfg).split_manifest) != cfg.freeze.split_manifest_sha256:
        problems.append('split_manifest_sha256 mismatch')
    lock = cfg.root / "env" / "requirements.lock.txt"
    if not lock.exists() or sha256_file(lock) != cfg.freeze.environment_lock_sha256:
        problems.append('environment_lock_sha256 mismatch or missing lock')
    prereg = read_json(pre)
    if prereg.get("config_sha256") != cfg.config_hash():
        problems.append('Configuration changed after registration (config_sha256 mismatch)')
    for rel, expected in prereg.get("implementation", {}).items():
        path = cfg.root / rel
        if not path.exists() or sha256_file(path) != expected:
            problems.append(f'Implementation changed after registration: {rel}')
    if problems:
        raise MemprobeError('Freeze verification failed: ' + "; ".join(problems))
    for split in SPLITS:
        load_prompts(cfg, split)
    return prereg


def eval_split_for(ctx: RunContext, split: str | None) -> str:
    cfg = ctx.cfg
    if split in (None, "auto"):
        split = "probe_test" if cfg.phase == "confirmatory" else cfg.evaluation.exploratory_eval_split
    if split == "probe_test" and cfg.phase != "confirmatory":
        raise MemprobeError('Evaluate probe_test only after freezing in confirmatory mode. For exploration use '
                            f'evaluation.exploratory_eval_split ({cfg.evaluation.exploratory_eval_split}).')
    if split in (TRAIN_SPLIT, TUNE_SPLIT, CAL_SPLIT):
        raise MemprobeError(f'{split} is reserved for training, tuning or calibration.')
    return split


def open_test(ctx: RunContext, reason: str | None, family: str) -> None:
    verify_freeze(ctx)
    if not reason:
        raise MemprobeError('probe_test evaluation requires --reason for access logging.')
    import json as _json
    log_path = ctx.cfg.root / "docs" / "test_access_log.jsonl"
    prev = []
    if log_path.exists():
        prev = [_json.loads(x) for x in log_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    n_prev = sum(1 for e in prev if e.get("run") == ctx.cfg.run_name and e.get("family") == family
                 and e.get("model_key") == ctx.cfg.model_key())
    EventLog(log_path, echo=False).log("probe_test_opened", run=ctx.cfg.run_name, model_key=ctx.cfg.model_key(),
                                       family=family, reason=reason, access_number=n_prev + 1,
                                       preregistration_sha256=ctx.cfg.freeze.preregistration_sha256,
                                       classification="confirmatory" if n_prev == 0 else "re-evaluation")
    if n_prev:
        ctx.log.log("probe_test_reopened", level="WARN", previous_accesses=n_prev,
                    note='Report the number and reasons for repeat evaluations (SRS §18.5)')


def stage_evaluate(ctx: RunContext, family: str, conditions: list[str], split: str | None, reason: str | None,
                   dc: DesignCache, primary: bool) -> dict:
    cfg = ctx.cfg
    split = eval_split_for(ctx, split)
    allow_test = split == "probe_test"
    main_set = list(conditions) == list(cfg.selection.conditions)
    fam_dir = family if main_set else f"{family}__{'-'.join(conditions)}"
    primary = primary and main_set
    out_dir = ctx.dir / f"eval_{split}" / fam_dir
    lineage = {"stage": "evaluate", "split": split, "family": family, "conditions": list(conditions),
               "thresholds": {f"{r}:{s}:{c}": sha256_file(ctx.probe_dir(r, s, family, c) / "thresholds.json")
                              for r in cfg.seeds.lm for s in cfg.seeds.selection for c in conditions
                              if (ctx.probe_dir(r, s, family, c) / "thresholds.json").exists()},
               "labels": {r: sha256_file(ctx.lp(r).labels(split)) for r in cfg.seeds.lm
                          if ctx.lp(r).labels(split).exists()},
               "evaluation": cfg.evaluation.model_dump(mode="json"),
               "formulas": {m["name"]: m["source_sha256"] for m in ctx.F.manifest()}}
    if guard_existing(out_dir, lineage, f"evaluate {fam_dir}") and (out_dir / "claims.json").exists():
        if allow_test:
            verify_freeze(ctx)
        else:
            load_prompts(cfg, split)
        ctx.log.log("evaluate_skip_existing", dir=str(out_dir))
        return {"dir": str(out_dir), "claims": read_json(out_dir / "claims.json")}
    if allow_test:
        open_test(ctx, reason, fam_dir)
    with Stage(ctx.tracker, f"evaluate:{fam_dir}:{split}"):
        preds_all, pairs_all, metric_rows, thr_rows = [], [], [], []
        obs: dict[tuple[int, int, str], ProbeObs] = {}
        groups_all: set[str] = set()
        per_probe_metrics: dict = {}
        for r in cfg.seeds.lm:
            sd, raw = dc.features(r, family, split, allow_test=allow_test)
            groups_all |= set(sd.rows["group_id"])
            for s in cfg.seeds.selection:
                for c in conditions:
                    probe = load_probe(ctx, r, s, family, c)
                    thr = read_json(ctx.probe_dir(r, s, family, c) / "thresholds.json")
                    z = probe.score(_encode_for(probe, raw), ctx.F)
                    pred = ctx.F.decide_positive(z, thr["threshold_kind"], thr["threshold_value"])
                    inp = sd.rows[["row_uid", "pair_id", "group_id", "variant_id", "behavior_label",
                                   "presence_condition"]].copy()
                    ptype = sd.pairs.set_index("pair_id")["pair_type"]
                    inp["pair_type"] = ptype.loc[inp["pair_id"]].to_numpy()
                    inp["z"] = z
                    inp["p"] = ctx.F.probability(z)
                    inp["predicted_M"] = pred
                    ps = pair_scores(inp, sd.pairs, thr, ctx.F, thr.get("negative_score_sd"))
                    vals, na = probe_metrics(inp, ps, ctx.F)
                    by_pres = metrics_by_presence(inp, ps, ctx.F)
                    pid = f"{family}:{r}:{s}:{c}"
                    per_probe_metrics[pid] = {"values": vals, "na_reasons": na, "by_presence": by_pres,
                                              "threshold": thr}
                    meta = {"run_id": cfg.run_name, "probe_id": pid, "family": family, "condition": c,
                            "lm_seed": r, "selection_seed": s, "split": split}
                    preds_all.append(inp.assign(**meta, threshold_kind=thr["threshold_kind"],
                                                threshold_value=thr["threshold_value"]))
                    pairs_all.append(ps.assign(**meta))
                    metric_rows.append({**meta, **vals})
                    thr_rows.append({**meta, **{k: v for k, v in thr.items() if k != "warnings"},
                                     "warnings": "; ".join(thr["warnings"])})
                    obs[(r, s, c)] = ps  # Temporary storage before group indexing
        groups = sorted(groups_all)
        gpos = {g: i for i, g in enumerate(groups)}
        preds_df = pd.concat(preds_all, ignore_index=True)
        pairs_df = pd.concat(pairs_all, ignore_index=True)
        for key, ps in list(obs.items()):
            r, s, c = key
            inp = preds_df[(preds_df["lm_seed"] == r) & (preds_df["selection_seed"] == s)
                           & (preds_df["condition"] == c)]
            obs[key] = ProbeObs(pair_gidx=ps["group_id"].map(gpos).to_numpy(), pair_type=ps["pair_type"].to_numpy(),
                                det0=ps["det0"].to_numpy(bool), det1=ps["det1"].to_numpy(bool),
                                a=ps["a"].to_numpy(float), a_minus_t_over_s=ps["a_minus_t_over_s"].to_numpy(float),
                                inp_gidx=inp["group_id"].map(gpos).to_numpy(),
                                inp_label=inp["behavior_label"].to_numpy(), inp_pred=inp["predicted_M"].to_numpy(bool))
        # Use the prediction schema in SRS §16.4.
        preds_out = preds_df.rename(columns={"z": "score_logit", "p": "score_probability"})
        atomic_write_parquet(out_dir / "predictions.parquet", preds_out)
        atomic_write_parquet(out_dir / "pair_scores.parquet", pairs_df)
        mt = pd.DataFrame(metric_rows)
        atomic_write_parquet(out_dir / "metrics_table.parquet", mt)
        atomic_write_text(out_dir / "metrics_table.csv", mt.to_csv(index=False))
        atomic_write_json(out_dir / "metrics.json", {"split": split, "family": family, "exploratory": not primary or
                                                     cfg.phase != "confirmatory", "probes": per_probe_metrics})
        planned = (("C", "A"), ("B", "A"), ("C", "B"), ("C_0.125", "A"), ("C_0.25", "A"))
        contrasts = [(a, b) for a, b in planned if a in conditions and b in conditions]
        if not contrasts and len(conditions) >= 2:
            base = conditions[0]
            contrasts = [(c, base) for c in conditions[1:]]
        stats = ["mm_recall", "transition_m_recall", "generalization_gap", "fpr_all", "fpr_G", "fpr_O",
                 "mm_both_recall", "m_recall_all", "retained_pair_auroc", "h3_mm", "h3_gg"]
        boot = contrast_table(obs, groups, contrasts, stats, cfg.evaluation.bootstrap_replicates,
                              cfg.seeds.bootstrap, cfg.evaluation.min_valid_bootstrap_fraction,
                              ci_level=0.975 if cfg.evaluation.interval == "percentile_97_5" else 0.95)
        atomic_write_parquet(out_dir / "bootstrap.parquet", boot)
        atomic_write_text(out_dir / "bootstrap.csv", boot.to_csv(index=False))
        _check_bootstrap_consistency(ctx, boot, mt, obs, groups)
        seeds_tbl = pd.concat([per_seed_table(obs, groups, st, hi, lo) for st in ("mm_recall", "fpr_all")
                               for hi, lo in contrasts], ignore_index=True) if contrasts else pd.DataFrame()
        atomic_write_text(out_dir / "per_seed_contrasts.csv", seeds_tbl.to_csv(index=False))
        claims = judge_claims(boot, mt, cfg) if (primary and ("C", "A") in contrasts) else {"note": 'Secondary family'}
        if (primary and family == "activation" and
                cfg.evaluation.hypothesis_scheme == "retained_2026_10_04"):
            from .alignment import alignment_summary
            alignment, alignment_meta = alignment_summary(ctx, dc, conditions)
            atomic_write_text(out_dir / "alignment.csv", alignment.to_csv(index=False))
            atomic_write_json(out_dir / "alignment_meta.json", alignment_meta)
            valid = alignment[alignment["contrast"].isin(["A", "C-A"])]
            claims["H3"] = {
                "status": 'Secondary diagnostic' if len(valid) == 2 and valid["ci_status"].eq("ok").all() else 'Indeterminate',
                "alignment": alignment.to_dict(orient="records"), "reference": alignment_meta,
                "note": 'cos(w, tuning MM−GG direction) under shared scaling, 95% tuning group CI. '
                        'Increased alignment cannot establish causation',
            }
        claims["exploratory"] = cfg.phase != "confirmatory" or not primary
        claims["simulated"] = cfg.model.source == "simulated"
        atomic_write_json(out_dir / "claims.json", claims)
        _record_eval_formulas(ctx, fam_dir, split, pairs_df, pd.DataFrame(thr_rows), mt, conditions)
        write_lineage(out_dir, lineage)
        ctx.log.log("evaluate_done", family=fam_dir, split=split, n_probes=len(metric_rows), n_groups=len(groups))
    return {"dir": str(out_dir), "claims": claims}


def _check_bootstrap_consistency(ctx, boot, mt, obs, groups) -> None:
    """Compare vectorized bootstrap point estimates with formula overrides and warn if recall or aggregated differences diverge."""
    from .bootstrap import point_stat
    G = len(groups)
    worst = 0.0
    worst_stat = None
    for (r, s, c), o in obs.items():
        row = mt[(mt["lm_seed"] == r) & (mt["selection_seed"] == s) & (mt["condition"] == c)]
        for stat in ("mm_recall", "transition_m_recall", "generalization_gap"):
            v = row[stat].iloc[0] if len(row) and stat in row else None
            p = point_stat(o, stat, G)
            if v is not None and not pd.isna(v) and np.isfinite(p):
                diff = abs(float(v) - p)
                if diff > worst:
                    worst, worst_stat = diff, stat
    if worst > 1e-9:
        ctx.log.log("bootstrap_formula_mismatch", level="WARN", max_abs_diff=worst, stat=worst_stat,
                    note="FormulaSet point estimate differs from bootstrap vectorized calculation; "
                         "update bootstrap.py rep_stat to match the formula override before interpreting CIs.")
        ctx.add_failure("evaluate", "bootstrap_consistency", f"{worst_stat} max diff {worst}")


def _record_eval_formulas(ctx, family, split, pairs_df, thr_df, mt, conditions):
    R = ctx.recorder
    tag = f"{split}__{family}"
    cols = ["probe_id", "condition", "lm_seed", "selection_seed", "pair_id", "group_id", "presence_condition",
            "pair_type", "label0", "label1", "z0", "z1", "a", "b", "t", "a_minus_t", "min_margin", "max_margin",
            "both_positive", "both_negative", "a_minus_t_over_s", "b_over_s", "score_sd_s", "y0_signed", "y1_signed",
            "u", "v", "pair_loss", "pair_loss_direct", "loss_P", "loss_Q", "loss_identity_error", "cost_term",
            "common_reward_term", "diff_reward_term", "g_a", "g_b", "det0", "det1"]
    R.save(f"pair_level__{tag}", pairs_df[cols], PAIR_FORMULAS,
           note='Pair formulas (0922 Eqs. 11–17a, 21–22 and 0921 Eqs. 3–5). Loss unavailable for pairs containing O')
    R.save(f"thresholds__{tag}", thr_df, ["threshold_at_fpr", "fpr_at_threshold", "score_spread"],
           note='Threshold (0922 Eq. 24 / 0921 Eq. 9)')
    # Eqs. 25–27: recall, primary contrasts and aggregation
    rows = []
    agg = defaultdict(dict)
    for (r, s), g in mt.groupby(["lm_seed", "selection_seed"]):
        byc = g.set_index("condition")
        for hi, lo in (("C", "A"), ("B", "A"), ("C", "B"),
                       ("C_0.125", "A"), ("C_0.25", "A")):
            if hi in byc.index and lo in byc.index:
                pc = ctx.F.primary_contrast(_nan(byc.loc[hi, "mm_recall"]), _nan(byc.loc[lo, "mm_recall"]),
                                            _nan(byc.loc[hi, "fpr_all"]), _nan(byc.loc[lo, "fpr_all"]))
                rows.append({"lm_seed": r, "selection_seed": s, "contrast": f"{hi}-{lo}", **pc,
                             "recall_hi": byc.loc[hi, "mm_recall"], "recall_lo": byc.loc[lo, "mm_recall"],
                             "fpr_hi": byc.loc[hi, "fpr_all"], "fpr_lo": byc.loc[lo, "fpr_all"]})
                agg[f"{hi}-{lo}"][(r, s)] = pc
    if rows:
        R.save(f"contrasts__{tag}", pd.DataFrame(rows), ["mm_recall", "primary_contrast"],
               note='Δ_R and Δ_F by (r,s) (0922 Eqs. 25–26)')
        arows = []
        for name, d in agg.items():
            seeds = sorted({k[0] for k in d})
            sels = sorted({k[1] for k in d})
            for key in ("delta_recall", "delta_fpr"):
                M = np.array([[d.get((r, s), {}).get(key, np.nan) for s in sels] for r in seeds], float)
                arows.append({"contrast": name, "quantity": key, "aggregate": ctx.F.aggregate_delta(M),
                              "R": len(seeds), "S": len(sels), "matrix": M.tolist()})
        R.save(f"aggregate__{tag}", pd.DataFrame(arows).astype({"matrix": str}), ["aggregate_delta"],
               note='Δ̂ = (1/R)Σ_r (1/S)Σ_s Δ(r,s) (0922 Eq. 27 / 0921 Eq. 10)')


def _nan(x) -> float:
    return float("nan") if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


# Claim decisions
def _get(boot: pd.DataFrame, stat: str, contrast: str) -> dict:
    m = boot[(boot["stat"] == stat) & (boot["contrast"] == contrast)]
    return m.iloc[0].to_dict() if len(m) else {}


def judge_claims(boot: pd.DataFrame, mt: pd.DataFrame, cfg) -> dict:
    if cfg.evaluation.hypothesis_scheme == "retained_2026_10_04":
        return _judge_claims_retained(boot, mt, cfg)
    ev = cfg.evaluation
    d = _get(boot, "mm_recall", "C-A")
    f = _get(boot, "fpr_all", "C-A")
    out: dict = {"H1": {"delta_recall": d, "delta_fpr": f}}
    stmts = []
    status = 'Indeterminate'
    if d and d.get("ci_status") == "ok" and d.get("ci_low") is not None:
        if d["ci_low"] > ev.practical_delta:
            stmts.append('Lower bound > 5 pp supports exceeding the minimum practical effect')
        elif d["ci_low"] > 0 and d["estimate"] >= ev.practical_delta:
            stmts.append('Lower bound > 0 and point estimate ≥ 5 pp. Only the estimate reaches the practical criterion.')
        elif d["ci_low"] > 0:
            stmts.append('Lower bound > 0 supports improvement')
        else:
            stmts.append('CI includes zero. Evidence for improvement is insufficient to establish a positive or null effect.')
        recall_ok = d["ci_low"] > 0
    else:
        stmts.append('Δ decision deferred (NA or too few valid replicates)')
        recall_ok = None
    if f and f.get("ci_status") == "ok" and f.get("ci_high") is not None:
        fpr_ok = f["ci_high"] <= ev.fpr_increase_margin
        stmts.append('FPR difference upper bound ≤ 2 pp supports noninferiority within the margin. An increase remains possible.' if fpr_ok
                     else 'FPR difference upper bound > 2 pp exceeds the margin. Avoid claiming simple improvement.')
    else:
        fpr_ok = None
        stmts.append('FPR difference decision deferred')
    if recall_ok is True and fpr_ok is True:
        status = 'Supported'
    elif recall_ok is False or fpr_ok is False:
        status = 'Unsupported'
    abs_fpr = {c: _get(boot, "fpr_all", c).get("estimate") for c in ("A", "B", "C")}
    out["H1"].update({"status": status, "statements": stmts, "absolute_test_fpr": abs_fpr})
    h2 = _get(boot, "retained_pair_auroc", "C-A")
    out["H2"] = {"delta_retained_auroc": h2, "status": (
        'Supported' if h2.get("ci_status") == "ok" and h2.get("ci_low") is not None and h2["ci_low"] > 0 else
        'Indeterminate' if not h2 or h2.get("ci_status") != "ok" else 'Unsupported'),
        "note": 'Secondary hypotheses use CIs without p-values. Interpret multiple secondary decisions as exploratory.'}
    mm, gg = _get(boot, "h3_mm", "C-A"), _get(boot, "h3_gg", "C-A")
    ok_mm = mm.get("ci_status") == "ok" and mm.get("ci_low") is not None and mm["ci_low"] > 0
    ok_gg = gg.get("ci_status") == "ok" and gg.get("ci_high") is not None and gg["ci_high"] < 0
    na3 = not mm or not gg or mm.get("ci_status") != "ok" or gg.get("ci_status") != "ok"
    out["H3"] = {"mm_(a-t)/s": mm, "gg_(a-t)/s": gg,
                 "status": 'Indeterminate' if na3 else ('Supported' if ok_mm and ok_gg else 'Unsupported'),
                 "note": 'Normalize by calibration non-M score SD. Avoid causal mediation claims.'}
    # Secondary predictions (point estimates only)
    aux = {}
    for c in ("A", "C"):
        sub = mt[mt["condition"] == c]
        if len(sub):
            aux[c] = {"fpr_GG_inputs_mean": _mean(sub["fpr_GG_inputs"]), "fpr_all_mean": _mean(sub["fpr_all"]),
                      "transition_m_recall_mean": _mean(sub["transition_m_recall"])}
    out["auxiliary_predictions"] = aux
    out["reminder"] = ('The link between a−|b|≥t and misses restates the decision rule. Assess performance (H1) and explanation (H2, H3) '
                       'separately (SRS §§3.2, 14.5).')
    return out


def _judge_claims_retained(boot: pd.DataFrame, mt: pd.DataFrame, cfg) -> dict:
    """Evaluate the H1 generalization gap and H2 composition effect under the 2026-10-04 design."""
    ev = cfg.evaluation
    gap = _get(boot, "generalization_gap", "A")
    delta = _get(boot, "mm_recall", "C-A")
    fpr = _get(boot, "fpr_all", "C-A")
    if ev.interval != "percentile_97_5":
        raise MemprobeError('retained_2026_10_04 primary hypotheses require 97.5% CIs')

    def ok(row, edge):
        return row.get("ci_status") == "ok" and row.get(edge) is not None

    h1 = 'Indeterminate' if not ok(gap, "ci_high") else ('Supported' if gap["ci_high"] < 0 else 'Unsupported')
    if not ok(delta, "ci_low") or not ok(fpr, "ci_high"):
        h2 = 'Indeterminate'
    else:
        h2 = 'Supported' if delta["ci_low"] > 0 and fpr["ci_high"] <= ev.fpr_increase_margin else 'Unsupported'

    # Separate practical and statistical H1/H2 decisions. Average selections within LM seed.
    seed_gaps, seed_deltas = {}, {}
    if not mt.empty and {"lm_seed", "condition", "mm_recall", "transition_m_recall"}.issubset(mt.columns):
        means = mt.groupby(["lm_seed", "condition"])[["mm_recall", "transition_m_recall"]].mean()
        for r in sorted(mt.lm_seed.unique()):
            if (r, "A") in means.index:
                a = means.loc[(r, "A")]
                seed_gaps[int(r)] = _nan(a.mm_recall - a.transition_m_recall)
                if (r, "C") in means.index:
                    seed_deltas[int(r)] = _nan(means.loc[(r, "C"), "mm_recall"] - a.mm_recall)
    expected = set(cfg.seeds.lm) if hasattr(cfg, "seeds") else set(seed_gaps)

    def same_sign(values, negative=False):
        if not expected or set(values) != expected or any(not np.isfinite(v) for v in values.values()):
            return None
        return all(v < 0 if negative else v > 0 for v in values.values())

    consistent_h1, consistent_h2 = same_sign(seed_gaps, True), same_sign(seed_deltas)
    practical_h1 = 'Indeterminate'
    if ok(gap, "ci_high") and consistent_h1 is not None:
        practical_h1 = 'Practical gap' if gap["ci_high"] < -ev.practical_delta and consistent_h1 else 'Criterion unmet'
    equivalence = 'Indeterminate' if not ok(gap, "ci_low") or not ok(gap, "ci_high") else (
        'Within bounds' if gap["ci_low"] > -ev.equivalence_margin and gap["ci_high"] < ev.equivalence_margin
        else 'Criterion unmet')
    practical_h2 = 'Indeterminate'
    if ok(delta, "ci_low") and ok(fpr, "ci_high") and consistent_h2 is not None:
        practical_h2 = 'Practical improvement' if (delta["ci_low"] > ev.practical_delta and
                                        fpr["ci_high"] <= ev.fpr_increase_margin and consistent_h2) else 'Criterion unmet'
    return {
        "H1": {"status": h1, "generalization_gap_A": gap,
               "practical": {"status": practical_h1, "minimum_effect": ev.practical_delta,
                             "per_lm_seed": seed_gaps, "all_seeds_negative": consistent_h1},
               "equivalence": {"status": equivalence, "margin": ev.equivalence_margin,
                               "note": 'CI containment alone cannot establish absolute MM performance or applicability'},
               "mm_recall_A": _get(boot, "mm_recall", "A"),
               "transition_m_recall_A": _get(boot, "transition_m_recall", "A"),
               "note": 'G_A=MM recall(A)-transition M recall(A), upper 97.5% bound < 0'},
        "H2": {"status": h2, "delta_mm_C_minus_A": delta, "delta_fpr_C_minus_A": fpr,
               "practical": {"status": practical_h2, "minimum_effect": ev.practical_delta,
                             "per_lm_seed": seed_deltas, "all_seeds_positive": consistent_h2},
               "absolute_test_fpr": {c: _get(boot, "fpr_all", c).get("estimate") for c in cfg.selection.conditions},
               "note": 'Δ lower 97.5% bound > 0 and FPR difference upper 97.5% bound ≤ margin'},
        "H3": {"status": 'Indeterminate', "note": 'Directional alignment awaits separate implementation and verification'},
        "H4": {"status": 'Future work' if ev.independent_model_scope == "future_work" else 'Indeterminate',
               "note": 'Independent replication outside this registration'
                       if ev.independent_model_scope == "future_work" else 'Independent replication required'},
        "auxiliary": {"retained_pair_auroc_C_minus_A": _get(boot, "retained_pair_auroc", "C-A"),
                      "ratio_curve": {c: _get(boot, "mm_recall", f"{c}-A") for c in
                                      ("C_0.125", "C_0.25", "C") if c in cfg.selection.conditions}},
    }


def _mean(s: pd.Series):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return float(s.mean()) if len(s) else None


# ----------------------------------------------------------------------------- analyze-pairs
def stage_analyze_pairs(ctx: RunContext, family: str, split: str | None, dc: DesignCache) -> dict:
    split = eval_split_for(ctx, split)
    if split == "probe_test":
        verify_freeze(ctx)
    else:
        load_prompts(ctx.cfg, split)
    src = ctx.dir / f"eval_{split}" / family / "pair_scores.parquet"
    if not src.exists():
        raise MemprobeError(f'Missing {src}. Run evaluate first.')
    ps = pd.read_parquet(src)
    out_dir = ctx.dir / f"eval_{split}" / family / "pair_analysis"
    with Stage(ctx.tracker, f"analyze-pairs:{family}:{split}"):
        qcols = ["a", "b", "a_minus_t", "min_margin", "max_margin", "a_minus_t_over_s", "b_over_s"]
        recs = []
        for (cond, pt), g in ps.groupby(["condition", "pair_type"]):
            for col in qcols:
                x = pd.to_numeric(g[col], errors="coerce").dropna()
                if len(x) == 0:
                    continue
                recs.append({"condition": cond, "pair_type": pt, "quantity": col, "n": len(x), "mean": x.mean(),
                             "sd": x.std(ddof=1) if len(x) > 1 else np.nan, "q05": x.quantile(.05),
                             "q25": x.quantile(.25), "median": x.median(), "q75": x.quantile(.75),
                             "q95": x.quantile(.95)})
        dist = pd.DataFrame(recs)
        atomic_write_parquet(out_dir / "score_distributions.parquet", dist)
        atomic_write_text(out_dir / "score_distributions.csv", dist.to_csv(index=False))
        ctx.recorder.save(f"score_distributions__{split}__{family}", dist, ["score_mean_halfdiff", "pair_margins",
                                                                           "normalized_scores"],
                          note='Distributions of a, b, margin and normalized scores by type and condition (SRS §14.1). Raw a differences are scale-dependent.')
        # Weight-level formulas on training data
        wrows = []
        if family in ("activation", "common_scaler") or family.startswith("layer_"):
            for r in ctx.cfg.seeds.lm:
                pool_sd, pool_raw = dc.features(r, family, TRAIN_SPLIT)
                for s in ctx.cfg.seeds.selection:
                    for cond in sorted(ps["condition"].unique()):
                        probe = load_probe(ctx, r, s, family, cond)
                        sel = load_selection(ctx, r, s, cond)
                        idx = _rows_of(pool_sd, sel["pair_id"])
                        rows_tr = pool_sd.rows.iloc[idx].reset_index(drop=True)
                        pairs_tr = pool_sd.pairs[pool_sd.pairs["pair_id"].isin(set(sel["pair_id"]))]
                        summ, vecs = weight_level_analysis(probe, pool_raw[idx], rows_tr, pairs_tr, ctx.F)
                        wrows.append({"family": family, "lm_seed": r, "selection_seed": s, "condition": cond, **summ})
                        if vecs:
                            from .manifest import atomic_save_npz
                            atomic_save_npz(ctx.probe_dir(r, s, family, cond) / "weight_level_vectors.npz", **vecs)
        if wrows:
            wl = pd.DataFrame(wrows)
            atomic_write_text(out_dir / "weight_level.csv", wl.to_csv(index=False))
            ctx.recorder.save(f"weight_level__{family}", wl, WEIGHT_FORMULAS,
                              note='Weight-level formulas on training samples (0922 Eqs. 6, 9–10, 17b and §12.4). '
                                   'See weight_level_vectors.npz in each probe directory')
    return {"dir": str(out_dir)}


# ----------------------------------------------------------------------------- controls
def stage_label_permutation(ctx: RunContext, conditions: list[str], dc: DesignCache) -> pd.DataFrame:
    """Permute label pairs across training pairs and independently swap within each pair by fair coin. Retain the tuning protocol."""
    cfg = ctx.cfg
    recs = []
    with Stage(ctx.tracker, "controls:label_permutation"):
        for r in cfg.seeds.lm:
            s = cfg.seeds.selection[0]
            pool_sd, pool_raw = dc.features(r, MAIN, TRAIN_SPLIT)
            tune_sd, tune_raw = dc.features(r, MAIN, TUNE_SPLIT)
            tune_is_m = (tune_sd.rows["behavior_label"] == "M").to_numpy()
            for cond in conditions:
                sel = load_selection(ctx, r, s, cond)
                real = load_probe(ctx, r, s, MAIN, cond)
                pairs = pool_sd.pairs.set_index("pair_id").loc[sel["pair_id"]]
                pos = pd.Series(np.arange(len(pool_sd.rows)), index=pool_sd.rows["row_uid"])
                i0 = pos.loc[pairs["row_uid0"]].to_numpy()
                i1 = pos.loc[pairs["row_uid1"]].to_numpy()
                L = np.stack([pairs["label0"].map({"M": 1, "G": 0}).to_numpy(),
                              pairs["label1"].map({"M": 1, "G": 0}).to_numpy()], axis=1)
                for k in range(cfg.controls.label_permutations):
                    rng = np.random.default_rng(derive_seed("perm", cfg.seeds.control, r, cond, k))
                    Lp = L[rng.permutation(len(L))]
                    flip = rng.random(len(L)) < 0.5
                    Lp[flip] = Lp[flip][:, ::-1]
                    changed = float(np.mean(Lp != L))
                    X = np.concatenate([pool_raw[i0], pool_raw[i1]])
                    y = np.concatenate([Lp[:, 0], Lp[:, 1]])
                    from .probe import fit_linear
                    try:
                        p = fit_linear(X, y, real.c_reg, cfg.probe, ctx.F)
                        au = auroc_or_none(tune_is_m, p.score(tune_raw, ctx.F))
                        err = None
                    except MemprobeError as e:
                        au, err = None, str(e)
                    recs.append({"lm_seed": r, "selection_seed": s, "condition": cond, "replicate": k, "C": real.c_reg,
                                 "fraction_labels_changed": changed, "total_M": int(y.sum()), "tune_auroc": au,
                                 "real_probe_tune_auroc": _chosen_tune_auroc(real), "error": err})
        df = pd.DataFrame(recs)
        out = ctx.dir / "controls"
        atomic_write_parquet(out / "label_permutation.parquet", df)
        atomic_write_text(out / "label_permutation.csv", df.to_csv(index=False))
        summ = df.groupby("condition")["tune_auroc"].describe().reset_index()
        atomic_write_text(out / "label_permutation_summary.csv", summ.to_csv(index=False))
    return df


def _chosen_tune_auroc(probe: FittedProbe):
    for row in probe.meta.get("tuning", []):
        if row.get("C") == probe.meta.get("chosen_C"):
            return row.get("tune_auroc")
    return None
