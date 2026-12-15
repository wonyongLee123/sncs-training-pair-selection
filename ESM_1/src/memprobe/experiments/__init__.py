"""Register optional experiments separately from the primary analysis. Label all extension outputs exploratory."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from ..manifest import MemprobeError, atomic_write_json, atomic_write_text
from ..pipeline import (MAIN, TRAIN_SPLIT, TUNE_SPLIT, DesignCache, eval_split_for, load_probe, stage_calibrate,
                        stage_evaluate, stage_fit, stage_select)
from ..probe import auroc_or_none, fit_linear
from ..runctx import RunContext

REGISTRY: dict[str, tuple[str, Callable[..., dict]]] = {}


def register(name: str, description: str):
    def deco(fn):
        REGISTRY[name] = (description, fn)
        return fn
    return deco


def run_extension(ctx: RunContext, name: str, args: dict[str, Any] | None = None) -> dict:
    if name not in REGISTRY:
        raise MemprobeError(f'Unknown extension {name}. Options: {sorted(REGISTRY)}')
    toggle = getattr(ctx.cfg.extensions, name, None)
    if toggle is not None and not toggle.enabled:
        raise MemprobeError(f'Extension {name} disabled. Set extensions.{name}.enabled=true. '
                            'Report experiments enabled after the freeze as exploratory.')
    dc = DesignCache(ctx)
    ctx.log.log("extension_start", name=name)
    out = REGISTRY[name][1](ctx, dc, args or {})
    ctx.log.log("extension_done", name=name)
    return out


def _run_family(ctx: RunContext, dc: DesignCache, family: str, conditions: list[str], split: str | None) -> dict:
    cfg = ctx.cfg
    for r in cfg.seeds.lm:
        for s in cfg.seeds.selection:
            stage_select(ctx, r, s, conditions, dc)
            stage_fit(ctx, r, s, family, conditions, dc)
            stage_calibrate(ctx, r, s, family, conditions, dc)
    return stage_evaluate(ctx, family, conditions, split, None, dc, primary=False)


@register("retention_sweep", 'Stable-pair sweep at 0/25/50/75% (prespecified secondary analysis, retain the original primary setting)')
def retention_sweep(ctx: RunContext, dc: DesignCache, args: dict) -> dict:
    fr = ctx.cfg.extensions.retention_sweep.params.get("retained_fractions", [0.0, 0.25, 0.5, 0.75])
    N = ctx.cfg.selection.n_pairs
    conds = []
    for f in fr:
        if abs(N * f / 2 - round(N * f / 2)) > 1e-9:
            raise MemprobeError(f'For N={N}, stable fraction {f} precludes equal integer MM and GG allocations')
        conds.append(f"R{int(round(f * 100)):02d}")
    return _run_family(ctx, dc, MAIN, conds, args.get("split"))


@register("mlp_probe", 'Repeat A/B/C with an MLP to check dependence on linear probes (plan 4.6 ⑥)')
def mlp_probe(ctx: RunContext, dc: DesignCache, args: dict) -> dict:
    return _run_family(ctx, dc, "mlp", list(ctx.cfg.selection.conditions), args.get("split"))


@register("common_scaler", 'Secondary score geometry fit with shared scaler and C (SRS §5.6). Preserve the primary analysis.')
def common_scaler(ctx: RunContext, dc: DesignCache, args: dict) -> dict:
    return _run_family(ctx, dc, "common_scaler", list(ctx.cfg.selection.conditions), args.get("split"))


@register("layer_sweep", 'Repeat A/B/C separately at layers saved via extraction.extra_layers')
def layer_sweep(ctx: RunContext, dc: DesignCache, args: dict) -> dict:
    lp = ctx.lp(ctx.cfg.seeds.lm[0])
    base = lp.act_dir(TRAIN_SPLIT, "x").parent
    import json
    tags = [d.name for d in sorted(base.iterdir()) if (d / "manifest.json").exists()
            and json.loads((d / "manifest.json").read_text(encoding="utf-8")).get("role") == "extra"]
    if not tags:
        raise MemprobeError('Missing additional activations. Set extraction.extra_layers in the model profile '
                            'and rerun collect with a new cache key.')
    return {t: _run_family(ctx, dc, f"layer_{t}", list(ctx.cfg.selection.conditions), args.get("split"))
            for t in tags}


@register("affine_calibration", 'Fit an affine score map on tuning and reset the threshold on calibration to assess calibration alone (SRS §12.4)')
def affine_calibration(ctx: RunContext, dc: DesignCache, args: dict) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    cfg = ctx.cfg
    split = eval_split_for(ctx, args.get("split"))
    recs = []
    for r in cfg.seeds.lm:
        tune_sd, tune_X = dc.features(r, MAIN, TUNE_SPLIT)
        cal_sd, cal_X = dc.features(r, MAIN, "probe_calibration")
        ev_sd, ev_X = dc.features(r, MAIN, split)
        for s in cfg.seeds.selection:
            for c in cfg.selection.conditions:
                p = load_probe(ctx, r, s, MAIN, c)
                zt = p.score(tune_X, ctx.F)
                yt = (tune_sd.rows["behavior_label"] == "M").to_numpy().astype(int)
                lr = LogisticRegression(C=1e6, max_iter=5000).fit(zt[:, None], yt)
                alpha, gamma = float(lr.coef_[0, 0]), float(lr.intercept_[0])
                zc = alpha * p.score(cal_X, ctx.F) + gamma
                neg = zc[cal_sd.rows["behavior_label"].isin(cfg.calibration.negative_labels).to_numpy()]
                thr = ctx.F.threshold_at_fpr(neg, cfg.calibration.target_fpr)
                ze_raw = p.score(ev_X, ctx.F)
                ze = alpha * ze_raw + gamma
                pred = ctx.F.decide_positive(ze, thr["threshold_kind"], thr["threshold_value"])
                ism = (ev_sd.rows["behavior_label"] == "M").to_numpy()
                ptype = ev_sd.pairs.set_index("pair_id")["pair_type"].loc[ev_sd.rows["pair_id"]].to_numpy()
                mm = ptype == "MM"
                recs.append({"lm_seed": r, "selection_seed": s, "condition": c, "alpha": alpha, "gamma": gamma,
                             "alpha_positive": alpha > 0,
                             "auroc_raw": roc_auc_score(ism, ze_raw) if 0 < ism.sum() < len(ism) else None,
                             "auroc_affine": roc_auc_score(ism, ze) if 0 < ism.sum() < len(ism) else None,
                             "mm_input_recall_affine": float(pred[mm].mean()) if mm.any() else None,
                             "fpr_affine": float(pred[~ism].mean()) if (~ism).any() else None})
    df = pd.DataFrame(recs)
    out = ctx.dir / "extensions" / "affine_calibration"
    atomic_write_text(out / "affine_calibration.csv", df.to_csv(index=False))
    atomic_write_json(out / "note.json", {"note": 'Monotone affine transformations (α>0) preserve ranking and cannot improve AUROC. '
                                                  'Calibration alone cannot establish recovery of representation information.',
                                          "split": split, "exploratory": True})
    return {"dir": str(out), "rows": len(df)}


@register("activation_decomposition", 'Pair diagnostics using c only, d only, (c,d) or (h0,h1) (SRS §15.2)')
def activation_decomposition(ctx: RunContext, dc: DesignCache, args: dict) -> dict:
    """Stable-pair diagnostic with MM=1 and GG=0. Check equivalent linear information in (c,d) and (h0,h1)."""
    cfg = ctx.cfg
    recs = []
    for r in cfg.seeds.lm:
        out = {}
        for split in (TRAIN_SPLIT, TUNE_SPLIT):
            sd, X = dc.features(r, MAIN, split)
            pr = sd.pairs[sd.pairs["pair_type"].isin(["MM", "GG"])]
            pos = pd.Series(np.arange(len(sd.rows)), index=sd.rows["row_uid"])
            h0 = X[pos.loc[pr["row_uid0"]].to_numpy()]
            h1 = X[pos.loc[pr["row_uid1"]].to_numpy()]
            out[split] = (h0, h1, (pr["pair_type"] == "MM").to_numpy().astype(int))
        h0, h1, y = out[TRAIN_SPLIT]
        sc = ctx.F.fit_scaler(np.r_[h0, h1])  # Compute c,d only in shared scaling coordinates (SRS §18.3).
        def feats(h0_, h1_):
            cd = ctx.F.center_halfdiff(ctx.F.standardize(h0_, sc["mu"], sc["scale"]),
                                       ctx.F.standardize(h1_, sc["mu"], sc["scale"]))
            return {"c_only": cd["c"], "d_only": cd["d"], "c_and_d": np.c_[cd["c"], cd["d"]],
                    "h0_and_h1": np.c_[ctx.F.standardize(h0_, sc["mu"], sc["scale"]),
                                       ctx.F.standardize(h1_, sc["mu"], sc["scale"])]}
        ftr, ftu = feats(h0, h1), feats(out[TUNE_SPLIT][0], out[TUNE_SPLIT][1])
        yt = out[TUNE_SPLIT][2]
        if len(np.unique(y)) < 2:
            recs.append({"lm_seed": r, "note": 'Missing MM or GG among stable training pairs'})
            continue
        for name in ftr:
            for C in cfg.probe.c_grid:
                p = fit_linear(ftr[name], y, C, cfg.probe, ctx.F)
                recs.append({"lm_seed": r, "features": name, "C": C, "n_train_pairs": len(y),
                             "tune_pair_auroc": auroc_or_none(yt.astype(bool), p.score(ftu[name], ctx.F))})
    df = pd.DataFrame(recs)
    outd = ctx.dir / "extensions" / "activation_decomposition"
    atomic_write_text(outd / "decomposition.csv", df.to_csv(index=False))
    atomic_write_json(outd / "note.json", {"note": 'The invertible map between (c,d) and (h0,h1) implies equivalent performance under matched regularization. '
                                                   'Check scaling, regularization and solver if results differ. Avoid interpreting c as a memory component.'})
    return {"dir": str(outd)}


@register("cross_model_summary", 'Tabulate primary results by model_key under one run_name')
def cross_model_summary(ctx: RunContext, dc: DesignCache, args: dict) -> dict:
    base = ctx.cfg.root / ctx.cfg.run_root / ctx.cfg.run_name
    recs = []
    for bpath in sorted(base.glob("*/*/eval_*/activation/bootstrap.parquet")):
        model_key, lm_tag, ev = bpath.parts[-5], bpath.parts[-4], bpath.parts[-3]
        b = pd.read_parquet(bpath)
        for _, r0 in b.iterrows():
            recs.append({"model_key": model_key, "lm_tag": lm_tag, "eval": ev, **r0.to_dict()})
    df = pd.DataFrame(recs)
    out = ctx.cfg.root / "reports" / ctx.cfg.run_name
    atomic_write_text(out / "cross_model_summary.csv", df.to_csv(index=False))
    atomic_write_json(out / "cross_model_summary_note.json", {
        "note": 'Report models as independent runs without pooling estimates (SRS §6.1, §9.1).',
        "n_rows": len(df)})
    return {"file": str(out / "cross_model_summary.csv"), "rows": len(df)}
