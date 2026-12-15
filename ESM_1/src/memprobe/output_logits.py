"""Untrained first-answer-token logit baseline, using cached final residuals.

The score is logit(first token of ' '+M) - logit(first token of ' '+G).
Only the calibration split sets the threshold; G and O are negatives.
There is one baseline per LM seed, shared across selection seeds/conditions.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .bootstrap import ProbeObs, contrast_table
from .calibration import calibrate
from .data.splits import load_prompts, split_manifest_hash
from .dataset import load_split, main_layer_tag
from .manifest import (
    MemprobeError,
    Stage,
    atomic_write_json,
    atomic_write_parquet,
    atomic_write_text,
    guard_existing,
    read_json,
    sha256_file,
    write_lineage,
)
from .metrics import metrics_by_presence, probe_metrics
from .score_pairs import pair_scores

BASELINE = "output_logit"
PROTOCOL = {
    "version": "1.0",
    "score": "logit(first token of ' '+memorized_answer) - logit(first token of ' '+context_answer)",
    "multi_token": "Keep all inputs; use the first token, and report answer/row token counts.",
    "same_first_token": "Keep inputs with score zero; report their frequency.",
    "O": "Negative in calibration and evaluation; no claim of detecting formatting failure.",
    "threshold": "Calibration G+O only, same FPR target and tie rule as the probes.",
    "selection": "No fitting or tuning; one baseline per LM seed, not per selection condition.",
    "audit_tolerance": {"float32": 1e-4, "float16": 0.03125, "bfloat16": 0.25},
    "head_batch_size": 64,
}


def answer_tokens(tokenizer, rows: pd.DataFrame) -> pd.DataFrame:
    """Match the leading-space answer format in task.lm_training_text."""
    answers = sorted(set(rows["memorized_answer"]) | set(rows["context_answer"]))
    ids = {a: tokenizer.encode(" " + a, add_special_tokens=False) for a in answers}
    if any(not value for value in ids.values()):
        raise MemprobeError('Output logit baseline: empty answer token sequence')
    out = rows[["row_uid"]].copy()
    for side, column in [("M", "memorized_answer"), ("G", "context_answer")]:
        out[f"{side}_first_token_id"] = [ids[a][0] for a in rows[column]]
        out[f"{side}_n_tokens"] = [len(ids[a]) for a in rows[column]]
    out["same_first_token"] = out.M_first_token_id == out.G_first_token_id
    return out


def logits_from_residual(model, norm, raw: np.ndarray, token_info: pd.DataFrame) -> np.ndarray:
    import torch

    head = model.get_output_embeddings()
    param = next(norm.parameters())
    scores = []
    with torch.inference_mode():
        for start in range(0, len(raw), PROTOCOL["head_batch_size"]):
            stop = min(start + PROTOCOL["head_batch_size"], len(raw))
            values = np.array(raw[start:stop], copy=True)
            h = torch.as_tensor(values, device=param.device, dtype=param.dtype)
            # Cached float32 values must be a lossless copy of the original LM dtype.
            if not np.array_equal(h.float().cpu().numpy(), values.astype(np.float32)):
                raise MemprobeError('Cannot restore saved activations at original LM precision without loss')
            logits = head(norm(h)).float()
            info = token_info.iloc[start:stop]
            m = torch.as_tensor(info.M_first_token_id.to_numpy(), device=param.device)
            g = torch.as_tensor(info.G_first_token_id.to_numpy(), device=param.device)
            index = torch.arange(stop - start, device=param.device)
            scores.append((logits[index, m] - logits[index, g]).cpu().numpy())
    result = np.concatenate(scores).astype(float)
    if not np.isfinite(result).all():
        raise MemprobeError('Output logit baseline: nonfinite score')
    return result


def audit_cached_logits(cfg, model, tokenizer, norm, sd, raw, info, scores) -> dict:
    """Check fixed rows against a full adapted-model prompt forward."""
    import torch

    from .lm.collect import ActivationHook
    from .lm.models import get_blocks

    blocks, *_ = get_blocks(cfg, model)
    hook = ActivationHook(blocks[-1], "output-logit-audit")
    prompts = {r["row_uid"]: r for r in load_prompts(cfg, sd.split)}
    audit_indices = sorted({0, len(sd.rows) // 2, len(sd.rows) - 1})
    multi = np.flatnonzero((info.M_n_tokens > 1) | (info.G_n_tokens > 1))
    if len(multi):
        audit_indices = sorted(set(audit_indices) | {int(multi[0])})
    hidden_diff, score_diff = 0.0, 0.0
    dev = next(norm.parameters()).device
    try:
        with torch.inference_mode():
            for index in audit_indices:
                prompt = prompts[sd.rows.iloc[index].row_uid]["prompt"]
                enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
                att = enc["attention_mask"].to(dev)
                pos = (att.cumsum(dim=1) - 1).clamp(min=0)
                out = model(
                    input_ids=enc["input_ids"].to(dev), attention_mask=att, position_ids=pos, use_cache=False
                )
                fresh = hook.value[0, -1].float().cpu().numpy()
                hidden_diff = max(hidden_diff, float(np.max(np.abs(fresh - raw[index]))))
                row = info.iloc[index]
                logits = out.logits[0, -1].float()
                direct = float(logits[int(row.M_first_token_id)] - logits[int(row.G_first_token_id)])
                score_diff = max(score_diff, abs(direct - scores[index]))
                hook.value = None
    finally:
        hook.remove()
    tolerance = PROTOCOL["audit_tolerance"][cfg.model.dtype]
    if hidden_diff > tolerance or score_diff > tolerance:
        raise MemprobeError(
            f'Activation/direct forward mismatch: hidden={hidden_diff}, score={score_diff}, tol={tolerance}'
        )
    return {
        "row_uids": sd.rows.iloc[audit_indices].row_uid.tolist(),
        "max_hidden_abs_difference": hidden_diff,
        "max_score_abs_difference": score_diff,
        "tolerance": tolerance,
        "passed": True,
    }


def _source(cfg, lp, split):
    tag = main_layer_tag(lp, split)
    directory = lp.act_dir(split, tag)
    manifest = read_json(directory / "manifest.json")
    if (
        manifest["stage"] != "block_output_pre_final_norm"
        or manifest["layer_index"] != manifest["model_identity"]["n_layers"] - 1
        or manifest["storage_dtype"] != "float32"
    ):
        raise MemprobeError('Output logit baseline requires pre-generation float32 activations from the last block')
    key = manifest["cache_key"]
    from .lm.models import adapter_hash

    if (
        key["adapter_sha256"] != adapter_hash(lp.adapter())
        or key["split_manifest_sha256"] != split_manifest_hash(cfg)
        or key["inference_dtype"] != cfg.model.dtype
    ):
        raise MemprobeError('Output logit baseline and activations differ in adapter, split or precision')
    files = [
        lp.labels(split),
        directory / "manifest.json",
        directory / "index.parquet",
        *sorted(directory.glob("*.npy")),
    ]
    return manifest, {str(p): sha256_file(p) for p in files}


def _obs(inp, pairs, groups):
    gpos = {g: i for i, g in enumerate(groups)}
    return ProbeObs(
        pair_gidx=pairs.group_id.map(gpos).to_numpy(),
        pair_type=pairs.pair_type.to_numpy(),
        det0=pairs.det0.to_numpy(bool),
        det1=pairs.det1.to_numpy(bool),
        a=pairs.a.to_numpy(float),
        a_minus_t_over_s=pairs.a_minus_t_over_s.to_numpy(float),
        inp_gidx=inp.group_id.map(gpos).to_numpy(),
        inp_label=inp.behavior_label.to_numpy(),
        inp_pred=inp.predicted_M.to_numpy(bool),
    )


def evaluate_output_logits(cfg, split=None, reason=None, dry_run=False, echo=True):
    from types import SimpleNamespace

    from .pipeline import eval_split_for, open_test, verify_freeze
    from .runctx import RunContext

    split = eval_split_for(SimpleNamespace(cfg=cfg), split)
    plan = {
        "command": "output-logit-baseline",
        "split": split,
        "calibration_split": "probe_calibration",
        "seeds": list(cfg.seeds.lm),
        "model_key": cfg.model_key(),
        "protocol": PROTOCOL,
    }
    if dry_run:
        return plan
    if cfg.model.source == "simulated":
        raise MemprobeError('Simulated activations cannot yield actual LM logits')
    ctx = RunContext(cfg, echo=echo)
    main = ctx.dir / f"eval_{split}" / "activation"
    if not (main / "predictions.parquet").exists():
        raise MemprobeError('Complete primary probe evaluation first')
    if split == "probe_test":
        verify_freeze(ctx)
        if not reason:
            raise MemprobeError('Output logit evaluation on probe_test requires --reason')
    directory = ctx.dir / "controls" / BASELINE / split
    sources = {}
    manifests = {}
    for seed in cfg.seeds.lm:
        for sp in ["probe_calibration", split]:
            manifests[(seed, sp)], hashes = _source(cfg, ctx.lp(seed), sp)
            sources.update(hashes)
    lineage = {
        "protocol": PROTOCOL,
        "source_sha256": sha256_file(Path(__file__)),
        "inputs": sources,
        "main_predictions_sha256": sha256_file(main / "predictions.parquet"),
        "formula_sources": {name: spec.source_sha256() for name, spec in ctx.F.specs.items()},
        "calibration": cfg.calibration.model_dump(mode="json"),
        "evaluation": cfg.evaluation.model_dump(mode="json"),
    }
    exists = guard_existing(directory, lineage, "output logit baseline")
    if exists and (directory / "summary.json").exists():
        return {"dir": str(directory), "summary": read_json(directory / "summary.json"), "cached": True}
    if split == "probe_test":
        open_test(ctx, reason, BASELINE)
    from .lm.models import get_blocks, load_adapted, load_tokenizer, model_identity

    token_tables, audits, per_seed, rows_out = [], {}, {}, []
    baseline_obs = {}
    main_preds = pd.read_parquet(main / "predictions.parquet")
    groups = sorted(set(main_preds.group_id))
    with Stage(ctx.tracker, f"controls:output_logit:{split}"):
        for seed in cfg.seeds.lm:
            lp = ctx.lp(seed)
            model = tokenizer = norm = None
            loaded = {}
            try:
                for sp in ["probe_calibration", split]:
                    sd = load_split(cfg, lp, sp, _allow_test=sp == "probe_test")
                    loaded[sp] = sd
                    cache_dir = directory / f"seed_{seed}" / sp
                    cache_key = {
                        "source": manifests[(seed, sp)]["cache_key"],
                        "inputs": sources,
                        "protocol": PROTOCOL,
                        "source_sha256": lineage["source_sha256"],
                    }
                    cached = guard_existing(cache_dir, cache_key, f"output logits seed {seed}/{sp}")
                    if (
                        cached
                        and (cache_dir / "scores.parquet").exists()
                        and (cache_dir / "audit.json").exists()
                    ):
                        scored = pd.read_parquet(cache_dir / "scores.parquet")
                        audit = read_json(cache_dir / "audit.json")
                    else:
                        if model is None:
                            tokenizer = load_tokenizer(cfg)
                            model = load_adapted(cfg, lp.adapter())
                            _, norm, *_ = get_blocks(cfg, model)
                        ident = model_identity(cfg, model, tokenizer)
                        key = manifests[(seed, sp)]["cache_key"]
                        if (
                            ident["resolved_revision"] != key["model_revision"]
                            or ident["tokenizer_sha256"] != key["tokenizer_sha256"]
                        ):
                            raise MemprobeError('Current model/tokenizer identity differs from saved activations')
                        info = answer_tokens(tokenizer, sd.rows)
                        scores = logits_from_residual(model, norm, sd.X, info)
                        audit = audit_cached_logits(cfg, model, tokenizer, norm, sd, sd.X, info, scores)
                        scored = info.assign(score_logit=scores)
                        atomic_write_parquet(cache_dir / "scores.parquet", scored)
                        atomic_write_json(cache_dir / "audit.json", audit)
                        write_lineage(cache_dir, cache_key)
                    merged = sd.rows.merge(scored, on="row_uid", validate="one_to_one", how="left")
                    if len(scored) != len(sd.rows) or not np.isfinite(merged.score_logit).all():
                        raise MemprobeError('Output logit row_uid join or score mismatch')
                    loaded[sp] = (sd, merged)
                    audits[f"{seed}:{sp}"] = audit
                    token_tables.append(
                        {
                            "lm_seed": seed,
                            "split": sp,
                            "n_inputs": len(merged),
                            "M_multi_token_fraction": float((merged.M_n_tokens > 1).mean()),
                            "G_multi_token_fraction": float((merged.G_n_tokens > 1).mean()),
                            "either_multi_token_fraction": float(
                                ((merged.M_n_tokens > 1) | (merged.G_n_tokens > 1)).mean()
                            ),
                            "same_first_token_fraction": float(merged.same_first_token.mean()),
                        }
                    )
                    ctx.log.log("output_logit_scores_done", lm_seed=seed, split=sp, rows=len(merged))
                _, cal = loaded["probe_calibration"]
                thr = calibrate(
                    cal.score_logit.to_numpy(), cal.behavior_label.to_numpy(), cfg.calibration, ctx.F
                )
                sd, inp = loaded[split]
                inp = inp.rename(columns={"score_logit": "z"})
                inp["predicted_M"] = ctx.F.decide_positive(
                    inp.z.to_numpy(), thr["threshold_kind"], thr["threshold_value"]
                )
                ptypes = sd.pairs.set_index("pair_id").pair_type
                inp["pair_type"] = ptypes.loc[inp.pair_id].to_numpy()
                pairs = pair_scores(inp, sd.pairs, thr, ctx.F, thr["negative_score_sd"])
                values, na = probe_metrics(inp, pairs, ctx.F)
                per_seed[str(seed)] = {
                    "values": values,
                    "na_reasons": na,
                    "threshold": thr,
                    "by_presence": metrics_by_presence(inp, pairs, ctx.F),
                }
                rows_out.append(inp.assign(lm_seed=seed).rename(columns={"z": "score_logit"}))
                baseline_obs[seed] = _obs(inp, pairs, groups)
                loaded.clear()
            finally:
                del model, norm
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        obs = {}
        # Reuse the one baseline per LM seed for paired comparisons. These are
        # identical references, not independent baseline fits or extra samples.
        for seed in cfg.seeds.lm:
            # Load only prompt/label metadata once per seed for strict comparison joins.
            sd = load_split(
                cfg, ctx.lp(seed), split, with_activations=False, _allow_test=split == "probe_test"
            )
            for sel in cfg.seeds.selection:
                obs[(seed, sel, BASELINE)] = baseline_obs[seed]
                for condition in cfg.selection.conditions:
                    inp = main_preds[
                        (main_preds.lm_seed == seed)
                        & (main_preds.selection_seed == sel)
                        & (main_preds.condition == condition)
                    ].copy()
                    inp = inp.rename(columns={"score_logit": "z"})
                    expected = sd.rows.set_index("row_uid")
                    if inp.row_uid.duplicated().any() or set(inp.row_uid) != set(expected.index):
                        raise MemprobeError('Primary probe and baseline evaluation inputs differ')
                    reference = expected.loc[inp.row_uid]
                    for column in [
                        "behavior_label",
                        "pair_id",
                        "group_id",
                        "variant_id",
                        "presence_condition",
                    ]:
                        if not np.array_equal(inp[column].to_numpy(), reference[column].to_numpy()):
                            raise MemprobeError(f'Primary probe/baseline mismatch in {column}')
                    thr = read_json(ctx.probe_dir(seed, sel, "activation", condition) / "thresholds.json")
                    pairs = pair_scores(inp, sd.pairs, thr, ctx.F, thr["negative_score_sd"])
                    obs[(seed, sel, condition)] = _obs(inp, pairs, groups)
        stats = [
            "mm_recall",
            "transition_m_recall",
            "generalization_gap",
            "fpr_all",
            "m_recall_all",
            "retained_pair_auroc",
        ]
        boot = contrast_table(
            obs,
            groups,
            [(c, BASELINE) for c in cfg.selection.conditions],
            stats,
            cfg.evaluation.bootstrap_replicates,
            cfg.seeds.bootstrap,
            cfg.evaluation.min_valid_bootstrap_fraction,
            ci_level=0.975 if cfg.evaluation.interval == "percentile_97_5" else 0.95,
        )
        summary = {
            "split": split,
            "exploratory": cfg.phase != "confirmatory",
            "protocol": PROTOCOL,
            "n_unique_baselines": len(cfg.seeds.lm),
            "n_groups": len(groups),
            "per_seed": per_seed,
            "mean_metrics": {
                name: _strict_seed_mean(per_seed, name)
                for name in [
                    "mm_recall",
                    "transition_m_recall",
                    "generalization_gap",
                    "fpr_all",
                    "fpr_G",
                    "fpr_O",
                    "m_recall_all",
                    "auroc_all",
                    "retained_pair_auroc",
                ]
            },
            "audits": audits,
            "tokenization": token_tables,
            "comparison": "condition minus output_logit; identical paired group resamples, selection means then equal LM seed means",
        }
        atomic_write_parquet(directory / "predictions.parquet", pd.concat(rows_out, ignore_index=True))
        atomic_write_text(directory / "bootstrap.csv", boot.to_csv(index=False))
        atomic_write_text(directory / "tokenization.csv", pd.DataFrame(token_tables).to_csv(index=False))
        atomic_write_json(directory / "summary.json", summary)
        write_lineage(directory, lineage)
    return {"dir": str(directory), "summary": summary, "cached": False}


def _strict_seed_mean(per_seed, name):
    values = [d["values"][name] for d in per_seed.values()]
    return None if any(v is None for v in values) else float(np.mean(values))
