"""Select feasible adaptation settings on lm_dev, audit pilot yields and interval precision, then freeze hypotheses, baselines and failure rules before test access."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from .config import Config
from .data.splits import DataPaths, split_manifest_hash
from .dataset import build_pairs
from .manifest import (MemprobeError, atomic_write_json, atomic_write_text, now_iso, read_json, read_jsonl,
                       sha256_file)
from .paths import LMPaths, docs_dir


def _rates(labels: list[dict]) -> dict:
    c = Counter(r["behavior_label"] for r in labels)
    n = max(1, len(labels))
    return {"n_inputs": len(labels), "M": c["M"] / n, "G": c["G"] / n, "O": c["O"] / n,
            "o_reasons": dict(Counter(r["o_reason"] for r in labels if r["o_reason"]))}


def _pairs_from_labels(cfg: Config, split: str, labels: list[dict]) -> pd.DataFrame:
    prompts = {r["row_uid"]: r for r in read_jsonl(DataPaths(cfg).prompts(split))}
    rows = pd.DataFrame([{**{k: prompts[lab["row_uid"]][k] for k in ("row_uid", "pair_id", "group_id", "origin_id",
                                                                    "variant_id", "presence_condition")},
                          "behavior_label": lab["behavior_label"]} for lab in labels])
    return build_pairs(rows)


def select_lm_setting(cfg: Config, lm_seed: int, log=print) -> dict:
    """Choose minimum eligible training duration and then lower M ratio within epoch."""
    tr = cfg.training
    table = []
    for ep in sorted(tr.epoch_candidates):
        for ratio in sorted(tr.memory_target_ratio_candidates):
            lp = LMPaths(cfg, lm_seed, ratio, ep)
            p = lp.labels("lm_dev")
            if not p.exists():
                table.append({"epoch": ep, "ratio": ratio, "status": "missing",
                              "hint": f"collect --split lm_dev --lm-seed {lm_seed} --m-ratio {ratio} --epoch {ep}"})
                continue
            labels = read_jsonl(p)
            rt = _rates(labels)
            pairs = _pairs_from_labels(cfg, "lm_dev", labels)
            pt = pairs["pair_type"].value_counts().to_dict()
            feasible = rt["M"] >= 0.05 and rt["G"] >= 0.05 and rt["O"] <= 0.30 and \
                pt.get("MM", 0) > 0 and pt.get("GG", 0) > 0 and (pt.get("MG", 0) + pt.get("GM", 0)) > 0
            table.append({"epoch": ep, "ratio": ratio, "status": "ok", **{k: rt[k] for k in ("M", "G", "O")},
                          "pair_types": pt, "feasible": bool(feasible)})
    chosen = next((r for r in table if r.get("feasible")), None)
    out = {"lm_seed": lm_seed, "rule": 'M≥5%, G≥5%, O≤30%, at least one MM, GG and switching pair. Search by epoch then ratio in ascending order.',
           "candidates": table, "recommended": chosen and {"selected_memory_target_ratio": chosen["ratio"],
                                                           "selected_epoch": chosen["epoch"]},
           "note": 'lm_dev was used for selection. Exclude it from final performance evidence. Report setup failure if no setting qualifies.'}
    d = cfg.root / "reports" / "dev" / cfg.model_key()
    atomic_write_json(d / f"lm_setting_selection_seed{lm_seed}.json", out)
    for r in table:
        log(f"  epoch={r['epoch']} ratio={r['ratio']} {r.get('status')} M={r.get('M')} G={r.get('G')} "
            f"O={r.get('O')} feasible={r.get('feasible')}")
    log(f"Recommended: {out['recommended']} (record under training.selected_*)")
    return out


def pilot_audit(cfg: Config, log=print, n_boot: int = 2000) -> dict:
    """Audit pilot yield, budget and interval width separately from the main experiment."""
    s = cfg.data.sizes
    rep: dict = {"created": now_iso(), "model_key": cfg.model_key(), "seeds": {}}
    for r in cfg.seeds.lm:
        lp = LMPaths(cfg, r)
        p = lp.labels("pilot")
        if not p.exists():
            rep["seeds"][r] = {"status": "missing pilot labels"}
            continue
        labels = read_jsonl(p)
        rt = _rates(labels)
        pairs = _pairs_from_labels(cfg, "pilot", labels)
        n = len(pairs)
        frac = pairs["pair_type"].value_counts(normalize=True).to_dict()
        f_t = frac.get("MG", 0) + frac.get("GM", 0)
        f_mm, f_gg = frac.get("MM", 0), frac.get("GG", 0)
        N = cfg.selection.n_pairs
        proj_pool = {"T": f_t * s.probe_pool_pairs, "MM": f_mm * s.probe_pool_pairs, "GG": f_gg * s.probe_pool_pairs}
        need = {"A_T": N, "C_T": N // 2, "C_MM": N // 4, "C_GG": N // 4}
        candidate_n = {str(k): {"A_and_C_feasible": bool(proj_pool["T"] >= k and
                                                  proj_pool["MM"] >= k // 4 and
                                                  proj_pool["GG"] >= k // 4),
                                "need_T": k, "need_MM": k // 4, "need_GG": k // 4}
                       for k in (256, 512, 1024)}
        proj_cal_neg = (1 - rt["M"]) * 2 * s.probe_calibration_pairs
        proj_test_mm = f_mm * s.probe_test_pairs
        # Group bootstrap SE for the MM share reflects clustering.
        groups = pairs["group_id"].unique()
        rng = np.random.default_rng(cfg.seeds.bootstrap)
        by_g = pairs.groupby("group_id")["pair_type"].apply(lambda x: ((x == "MM").sum(), len(x)))
        vals = []
        for _ in range(n_boot):
            pick = rng.choice(groups, size=len(groups), replace=True)
            mm = sum(by_g[g][0] for g in pick)
            tot = sum(by_g[g][1] for g in pick)
            vals.append(mm / tot if tot else np.nan)
        se_cluster = float(np.nanstd(vals))
        se_iid = float(np.sqrt(f_mm * (1 - f_mm) / n)) if n else None
        rep["seeds"][r] = {
            "rates": rt, "pair_type_fraction": frac, "n_pairs": n, "n_groups": int(len(groups)),
            "group_size": {"min": int(pairs.groupby("group_id").size().min()),
                           "max": int(pairs.groupby("group_id").size().max())},
            "projected_pool_counts": proj_pool, "requirements": need,
            "candidate_n": candidate_n,
            "abc_feasible": bool(proj_pool["T"] >= N and proj_pool["MM"] >= N // 4 and proj_pool["GG"] >= N // 4),
            "projected_calibration_negatives": proj_cal_neg,
            "calibration_negative_gate": "OK" if proj_cal_neg >= cfg.calibration.min_negatives_warning
            else 'WARN (<200): redesign gate',
            "projected_test_MM_pairs": proj_test_mm,
            "mm_fraction_se_cluster": se_cluster, "mm_fraction_se_iid": se_iid,
            "design_effect": (se_cluster / se_iid) ** 2 if se_iid else None,
            "recall_halfwidth_iid_worstcase": float(1.96 * np.sqrt(0.25 / max(1, 2 * proj_test_mm))),
            "note": 'Approximate half-width omits pairing, clustering and training variation (SRS §8.3)',
        }
    feasible_all = [k for k in (256, 512, 1024) if all(
        v.get("candidate_n", {}).get(str(k), {}).get("A_and_C_feasible", False)
        for v in rep["seeds"].values())]
    rep["recommended_n_from_projected_yields"] = max(feasible_all) if feasible_all else None
    rep["recommended_n_note"] = 'Projected from pilot yields. Check actual pool availability separately.'
    d = cfg.root / "reports" / "pilot" / cfg.model_key()
    atomic_write_json(d / "pilot_audit.json", rep)
    for r, v in rep["seeds"].items():
        if "rates" in v:
            log(f"  seed {r}: M={v['rates']['M']:.3f} G={v['rates']['G']:.3f} O={v['rates']['O']:.3f} "
                f"types={ {k: round(x, 3) for k, x in v['pair_type_fraction'].items()}} A/B/C feasible={v['abc_feasible']} "
                f"calibration negatives={v['projected_calibration_negatives']:.0f} deff={v['design_effect']}")
    log(f"pilot audit → {d / 'pilot_audit.json'}")
    return rep


FREEZE_ITEMS = [
    'Model/tokenizer revision, adapter settings, training budget and checkpoint selection',
    'Environment lock, precision, hook, token position and generation configuration',
    "vocabulary·mapping·generator·family/near-duplicate policy·split hashes",
    'N, pool size, primary conditions, stable fractions, seeds and B sampling policy',
    'Probe architecture, C grid, tie rules and scaler fitting scope',
    'Tuning/calibration separation, FPR target and threshold ties',
    'Primary and secondary metrics, effect and FPR margins, bootstrap and multiplicity',
    'Failure, NA, low yield and test reuse policies',
    'Planned optional experiments (later additions are exploratory)',
    'Formula overrides and source hashes',
]


def freeze(cfg: Config, log=print) -> dict:
    from .data.splits import SPLITS, load_prompts
    from .formulas import FormulaSet
    lock = cfg.root / "env" / "requirements.lock.txt"
    if not lock.exists():
        raise MemprobeError('Missing env/requirements.lock.txt. Run env-check first.')
    if cfg.training.selected_memory_target_ratio is None or cfg.training.selected_epoch is None:
        raise MemprobeError('Set training.selected_* from select-lm-setting first.')
    if cfg.model.source == "huggingface" and (cfg.model.revision in (None, "main", "master")
                                              or cfg.model.tokenizer_revision is None):
        raise MemprobeError('Pin model.revision/tokenizer_revision to a commit SHA before freezing.')
    pre_path = docs_dir(cfg) / "preregistration.json"
    if pre_path.exists():
        raise MemprobeError(f'{pre_path} exists. To revise the frozen record, move it to '
                            'docs/archive/, log the reason in docs/change_log.jsonl and retry.')
    for split in SPLITS:
        load_prompts(cfg, split)
    F = FormulaSet(cfg.formulas.overrides)
    enabled_ext = [k for k, v in cfg.extensions.model_dump().items() if v["enabled"]]
    if cfg.evaluation.hypothesis_scheme == "retained_2026_10_04":
        if cfg.evaluation.interval != "percentile_97_5" or not {
            "A", "B", "C_0.125", "C_0.25", "C"
        }.issubset(cfg.selection.conditions):
            raise MemprobeError('The 2026-10-04 design requires five primary conditions and 97.5% CIs')
        hypotheses = {
            "H1": 'G_A=MM recall(A)-transition M recall(A), upper 97.5% bound < 0',
            "H2": 'MM recall(C)-MM recall(A) lower 97.5% bound > 0 and upper FPR difference bound ≤ margin',
            "H3": 'Alignment of probe direction and tuning MM-GG activation difference under a common scaler (secondary)',
            "H4": ('Future work: independent replication outside this registration'
                   if cfg.evaluation.independent_model_scope == "future_work"
                   else 'Replicate H1/H2 directions and decisions on an independent model'),
        }
    else:
        hypotheses = {"H1": 'C−A MM recall Δ>0 at common calibration FPR target, upper bound on FPR increase ≤ margin',
                      "H2": 'Stable pair AUROC(a) C−A lower bound > 0',
                      "H3": '(a−t)/s: C−A lower bound > 0 for MM and upper bound < 0 for GG'}
    doc = {"created": now_iso(), "run_name": cfg.run_name, "model_profile": cfg.active_model,
           "model_key": cfg.model_key(), "config_sha256": cfg.config_hash(),
           "split_manifest_sha256": split_manifest_hash(cfg), "environment_lock_sha256": sha256_file(lock),
           "frozen_items": FREEZE_ITEMS, "config": cfg.hash_payload(),
           "formulas": F.manifest(), "planned_extensions": enabled_ext,
           "hypotheses": hypotheses,
           "implementation": {p.relative_to(cfg.root).as_posix(): sha256_file(p)
                              for p in sorted((cfg.root / "src" / "memprobe").rglob("*.py"))},
           "analysis_protocol": _analysis_protocol(cfg),
           "novelty_matrix": _novelty_status(cfg)}
    atomic_write_json(pre_path, doc)
    h = sha256_file(pre_path)
    snippet = (f"freeze:\n  environment_lock_sha256: \"{doc['environment_lock_sha256']}\"\n"
               f"  split_manifest_sha256: \"{doc['split_manifest_sha256']}\"\n  preregistration_sha256: \"{h}\"\n")
    atomic_write_text(docs_dir(cfg) / "freeze_snippet.yaml", snippet)
    log('Created preregistration.json. Add the following to the confirmatory configuration:\n' + snippet)
    return {"preregistration_sha256": h, **{k: doc[k] for k in ("split_manifest_sha256", "environment_lock_sha256")}}


def _novelty_status(cfg: Config) -> dict:
    p = docs_dir(cfg) / "novelty_matrix.csv"
    if not p.exists():
        return {"status": "missing", "note": 'NOV-001 incomplete. Cannot record a completed novelty check (SRS §4.2)'}
    df = pd.read_csv(p)
    statuses = df.get("status", pd.Series(dtype=str)).fillna("missing_status")
    unresolved = df.loc[statuses != "paper_checked", ["paper_id", "status"]].to_dict(orient="records")
    return {"status": "present", "rows": len(df), "sha256": sha256_file(p),
            "not_checked_rows": int((statuses == "not_checked").sum()),
            "status_counts": statuses.value_counts().to_dict(), "unresolved": unresolved,
            "review_complete": bool(len(df) and statuses.eq("paper_checked").all()),
            "claim_scope": 'Compare selection composition and MM transfer at fixed N and M/G balance in synthetic order pairs without claiming priority'}


def _analysis_protocol(cfg: Config) -> dict:
    """Freeze decision, baseline and failure rules before inspecting test behavior."""
    ev = cfg.evaluation
    protocol = {
        "H3_scope": 'Secondary alignment diagnostic with tuning group 95% CI. No causal inference.',
        "H4_scope": ev.independent_model_scope,
        "practical_delta": ev.practical_delta,
        "equivalence_margin": ev.equivalence_margin,
        "H1_practical": 'Upper bound < -practical_delta and all LM seed mean gaps < 0',
        "H1_equivalence": 'Entire 97.5% CI inside ±equivalence_margin. No guarantee of absolute MM performance or applicability.',
        "H2_practical": 'Lower bound > practical_delta, FPR difference upper bound ≤ margin, mean C-A > 0 for every LM seed',
        "seed_unit": 'Average over selection seeds then equally over LM seeds. Report signs by LM seed.',
        "uncertainty": 'Paired group_id cluster bootstrap. Intervals condition on training and calibration.',
        "failure_policy": {
            "pool": 'Stop for INSUFFICIENT_POOL. No N reduction, replacement sampling or test borrowing.',
            "denominator": 'Use NA for zero MM/GG/switching/negative denominators.',
            "minimum_count": 'Require ≥1 relevant pair or negative. Counts alone cannot guarantee precision.',
            "bootstrap": f'Indeterminate when valid fraction < {ev.min_valid_bootstrap_fraction}',
            "calibration": f'Warn and report limitations for fewer than {cfg.calibration.min_negatives_warning} negatives',
            "precision": 'Defer judgment for wide intervals. Keep samples, margins and criteria fixed after test access.',
            "test_reuse": 'Only the first analysis is confirmatory. Log reopening and label changed analyses exploratory.',
        },
    }
    if cfg.controls.output_logit_baseline:
        from .output_logits import PROTOCOL
        protocol["output_logit_baseline"] = PROTOCOL
    supporting = ["experiment_characteristics_2026-10-09.md", "related_work_comparison_2026-10-09.md",
                  "literature_evidence_2026-10-09.json"]
    protocol["supporting_documents"] = {name: sha256_file(docs_dir(cfg) / name)
                                         for name in supporting if (docs_dir(cfg) / name).exists()}
    return protocol


def data_summary(cfg: Config) -> dict:
    return read_json(DataPaths(cfg).split_manifest)
