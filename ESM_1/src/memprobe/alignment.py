"""H3. Compare probe directions with the tuning MM minus GG pair-mean direction in common coordinates. Share group resamples across conditions and seeds."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import beta

from .bootstrap import aggregate, group_counts, summarize
from .manifest import MemprobeError


def pair_centers(rows: pd.DataFrame, pairs: pd.DataFrame, X: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return one two-variant mean per MM or GG pair."""
    key = {(str(p), int(v)): i for i, (p, v) in enumerate(zip(rows["pair_id"], rows["variant_id"]))}
    centers, labels, group_ids = [], [], []
    for p in pairs.itertuples(index=False):
        if p.pair_type not in ("MM", "GG"):
            continue
        pid = str(p.pair_id)
        if (pid, 0) not in key or (pid, 1) not in key:
            raise MemprobeError(f'Missing H3 tuning pair variant: {pid}')
        centers.append((X[key[(pid, 0)]] + X[key[(pid, 1)]]) / 2)
        labels.append(p.pair_type)
        group_ids.append(str(p.group_id))
    if not centers:
        return np.empty((0, X.shape[1])), np.array([], dtype=str), np.array([], dtype=str)
    return np.asarray(centers, float), np.asarray(labels), np.asarray(group_ids)


def direction_replicates(centers: np.ndarray, labels: np.ndarray, group_idx: np.ndarray,
                         counts: np.ndarray, common_scale: np.ndarray) -> np.ndarray:
    """Compute (mean_MM−mean_GG)/common_scale per tuning group resample."""
    n_group = counts.shape[1]
    sums = {}
    ns = {}
    for lab in ("MM", "GG"):
        mask = labels == lab
        by_group = np.zeros((n_group, centers.shape[1]), float)
        by_count = np.zeros(n_group, float)
        np.add.at(by_group, group_idx[mask], centers[mask])
        np.add.at(by_count, group_idx[mask], 1)
        sums[lab] = counts @ by_group
        ns[lab] = counts @ by_count
    with np.errstate(divide="ignore", invalid="ignore"):
        return (sums["MM"] / ns["MM"][:, None] - sums["GG"] / ns["GG"][:, None]) / common_scale


def cosine_rows(directions: np.ndarray, weights: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(directions, axis=1) * np.linalg.norm(weights)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (directions @ weights) / denom


def random_direction_band(dim: int) -> tuple[float, float]:
    """Central 95% cosine range for a fixed axis and an isotropic unit vector."""
    if dim < 2:
        raise ValueError('Alignment requires at least two dimensions')
    shape = (dim - 1) / 2
    return tuple(float(2 * beta.ppf(q, shape, shape) - 1) for q in (.025, .975))


def alignment_summary(ctx, dc, conditions: list[str]) -> tuple[pd.DataFrame, dict]:
    """Average sampling replicates then LM seeds equally. CIs reflect tuning group variability."""
    cfg = ctx.cfg
    values: dict[tuple[int, int, str], np.ndarray] = {}
    points: dict[tuple[int, int, str], float] = {}
    dim = None
    for lm_seed in cfg.seeds.lm:
        pool_sd, pool_X = dc.features(lm_seed, "activation", "probe_pool")
        tune_sd, tune_X = dc.features(lm_seed, "activation", "probe_tune")
        del pool_sd
        scale = ctx.F.fit_scaler(pool_X)["scale"]
        centers, labels, group_ids = pair_centers(tune_sd.rows, tune_sd.pairs, tune_X)
        groups = sorted(set(tune_sd.rows["group_id"].astype(str)))
        gpos = {g: i for i, g in enumerate(groups)}
        idx = np.array([gpos[g] for g in group_ids], int)
        counts = group_counts(groups, cfg.evaluation.bootstrap_replicates, cfg.seeds.bootstrap)
        dirs = direction_replicates(centers, labels, idx, counts, scale)
        point_dir = direction_replicates(centers, labels, idx, np.ones((1, len(groups))), scale)
        dim = tune_X.shape[1]
        for selection_seed in cfg.seeds.selection:
            for condition in conditions:
                from .pipeline import load_probe  # Local import avoids a pipeline/alignment cycle.
                probe = load_probe(ctx, lm_seed, selection_seed, "activation", condition)
                if probe.w is None:
                    raise MemprobeError('H3 directional alignment requires a linear activation probe')
                # Express z=wᵀ(h−mu)/probe.scale+beta in shared standardized coordinates.
                w_common = (probe.w / probe.scale) * scale
                key = (lm_seed, selection_seed, condition)
                values[key] = cosine_rows(dirs, w_common)
                points[key] = float(cosine_rows(point_dir, w_common)[0])
    recs = []
    ci_level = .95  # H3 is secondary with an unadjusted 95% CI.
    for condition in conditions:
        reps = aggregate({(r, s): values[(r, s, condition)] for r in cfg.seeds.lm
                          for s in cfg.seeds.selection})
        pt = float(aggregate({(r, s): np.array([points[(r, s, condition)]]) for r in cfg.seeds.lm
                              for s in cfg.seeds.selection})[0])
        recs.append({"contrast": condition, **summarize(pt, reps,
                     cfg.evaluation.min_valid_bootstrap_fraction, ci_level)})
    for condition in ("C_0.125", "C_0.25", "C"):
        if condition not in conditions or "A" not in conditions:
            continue
        reps = aggregate({(r, s): values[(r, s, condition)] - values[(r, s, "A")]
                          for r in cfg.seeds.lm for s in cfg.seeds.selection})
        pt = float(aggregate({(r, s): np.array([points[(r, s, condition)] - points[(r, s, "A")]])
                              for r in cfg.seeds.lm for s in cfg.seeds.selection})[0])
        recs.append({"contrast": f"{condition}-A", **summarize(pt, reps,
                     cfg.evaluation.min_valid_bootstrap_fraction, ci_level)})
    band = random_direction_band(dim)
    return pd.DataFrame(recs), {"null_random_direction_95": list(band), "dimension": dim,
                                "resampling_unit": "probe_tune group_id",
                                "conditional_on": "fixed LM/probe fits and common pool scaler",
                                "note": 'Directional alignment diagnoses consistency with an explanation and does not establish causal mediation'}
