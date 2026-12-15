"""Paired cluster bootstrap over test group_id. Sample groups with replacement and retain all their pairs, variants and seeds. Share draws across conditions and average sampling replicates before LM seeds. Intervals condition on fitted probes and calibration."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .metrics import weighted_auroc


def group_counts(groups: list[str], n_rep: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    G = len(groups)
    draws = rng.integers(0, G, size=(n_rep, G))
    cnt = np.zeros((n_rep, G))
    np.add.at(cnt, (np.repeat(np.arange(n_rep), G), draws.ravel()), 1)
    return cnt


@dataclass
class ProbeObs:
    """Test observations for one LM seed, selection seed and condition."""
    pair_gidx: np.ndarray      # pair → group index
    pair_type: np.ndarray
    det0: np.ndarray
    det1: np.ndarray
    a: np.ndarray
    a_minus_t_over_s: np.ndarray
    inp_gidx: np.ndarray
    inp_label: np.ndarray
    inp_pred: np.ndarray


def _group_sum(gidx: np.ndarray, vals: np.ndarray, G: int) -> np.ndarray:
    out = np.zeros(G)
    np.add.at(out, gidx, vals)
    return out


def rep_stat(obs: ProbeObs, cnt: np.ndarray, stat: str) -> np.ndarray:
    """Return B replicate estimates with NaN for zero denominators."""
    G = cnt.shape[1]
    with np.errstate(invalid="ignore", divide="ignore"):
        if stat == "generalization_gap":
            return rep_stat(obs, cnt, "mm_recall") - rep_stat(obs, cnt, "transition_m_recall")
        if stat == "mm_recall":
            m = obs.pair_type == "MM"
            per = (obs.det0.astype(float) + obs.det1.astype(float)) / 2
            return (cnt @ _group_sum(obs.pair_gidx[m], per[m], G)) / (cnt @ _group_sum(obs.pair_gidx[m],
                                                                                   np.ones(m.sum()), G))
        if stat == "transition_m_recall":
            m = np.isin(obs.pair_type, ["MG", "GM"])
            per = np.where(obs.pair_type == "MG", obs.det0, obs.det1).astype(float)
            return (cnt @ _group_sum(obs.pair_gidx[m], per[m], G)) / (cnt @ _group_sum(obs.pair_gidx[m],
                                                                                   np.ones(m.sum()), G))
        if stat == "mm_both_recall":
            m = obs.pair_type == "MM"
            per = (obs.det0 & obs.det1).astype(float)
            return (cnt @ _group_sum(obs.pair_gidx[m], per[m], G)) / (cnt @ _group_sum(obs.pair_gidx[m],
                                                                                   np.ones(m.sum()), G))
        if stat in ("fpr_all", "fpr_G", "fpr_O", "m_recall_all"):
            if stat == "fpr_all":
                m = obs.inp_label != "M"
            elif stat == "m_recall_all":
                m = obs.inp_label == "M"
            else:
                m = obs.inp_label == stat[-1]
            num = _group_sum(obs.inp_gidx[m], obs.inp_pred[m].astype(float), G)
            den = _group_sum(obs.inp_gidx[m], np.ones(m.sum()), G)
            return (cnt @ num) / (cnt @ den)
        if stat in ("h3_mm", "h3_gg"):
            m = obs.pair_type == ("MM" if stat == "h3_mm" else "GG")
            vals = obs.a_minus_t_over_s[m]
            if np.any(~np.isfinite(vals)):
                return np.full(cnt.shape[0], np.nan)
            return (cnt @ _group_sum(obs.pair_gidx[m], vals, G)) / (cnt @ _group_sum(obs.pair_gidx[m],
                                                                                 np.ones(m.sum()), G))
        if stat == "retained_pair_auroc":
            m = np.isin(obs.pair_type, ["MM", "GG"])
            if not m.any():
                return np.full(cnt.shape[0], np.nan)
            W = cnt[:, obs.pair_gidx[m]]
            return weighted_auroc(obs.a[m], obs.pair_type[m] == "MM", W)
    raise ValueError(stat)


def point_stat(obs: ProbeObs, stat: str, G: int) -> float:
    return float(rep_stat(obs, np.ones((1, G)), stat)[0])


def summarize(point: float, reps: np.ndarray, min_valid: float, ci_level: float = 0.95) -> dict:
    valid = np.isfinite(reps)
    frac = float(valid.mean()) if reps.size else 0.0
    out = {"estimate": point if np.isfinite(point) else None, "valid_fraction": frac, "n_valid": int(valid.sum()),
           "ci_low": None, "ci_high": None, "ci_status": "ok"}
    if valid.sum() >= 2:
        tail = 100 * (1 - ci_level) / 2
        lo, hi = np.percentile(reps[valid], [tail, 100 - tail])
        out["ci_low"], out["ci_high"] = float(lo), float(hi)
    if frac < min_valid:
        out["ci_status"] = "withheld_low_valid_fraction"  # Defer decision (SRS §13.3).
    if not np.isfinite(point):
        out["ci_status"] = "NA"
    return out


def aggregate(values: dict[tuple[int, int], np.ndarray]) -> np.ndarray:
    """Average values[(r,s)] over selections then seeds. Propagate missing cells within each replicate."""
    seeds = sorted({r for r, _ in values})
    per_seed = []
    for r in seeds:
        arr = np.stack([values[(rr, s)] for (rr, s) in sorted(values) if rr == r])
        per_seed.append(arr.mean(axis=0))
    return np.stack(per_seed).mean(axis=0)


def contrast_table(obs: dict[tuple[int, int, str], ProbeObs], groups: list[str], contrasts: list[tuple[str, str]],
                   stats: list[str], n_rep: int, seed: int, min_valid: float, ci_level: float = 0.95) -> pd.DataFrame:
    """Compute paired estimates and intervals from shared group draws."""
    cnt = group_counts(groups, n_rep, seed)
    G = len(groups)
    keys_rs = sorted({(r, s) for r, s, _ in obs})
    recs = []
    cache: dict[tuple, np.ndarray] = {}
    point_cache: dict[tuple, float] = {}

    def get(r, s, c, st):
        k = (r, s, c, st)
        if k not in cache:
            cache[k] = rep_stat(obs[(r, s, c)], cnt, st)
            point_cache[k] = point_stat(obs[(r, s, c)], st, G)
        return cache[k], point_cache[k]

    conds = sorted({c for _, _, c in obs})
    for st in stats:
        for c in conds:  # Absolute values by condition
            reps = aggregate({(r, s): get(r, s, c, st)[0] for r, s in keys_rs})
            pt = float(aggregate({(r, s): np.array([get(r, s, c, st)[1]]) for r, s in keys_rs})[0])
            recs.append({"stat": st, "contrast": c, **summarize(pt, reps, min_valid, ci_level)})
        for hi, lo in contrasts:
            if hi not in conds or lo not in conds:
                continue
            reps = aggregate({(r, s): get(r, s, hi, st)[0] - get(r, s, lo, st)[0] for r, s in keys_rs})
            pt = float(aggregate({(r, s): np.array([get(r, s, hi, st)[1] - get(r, s, lo, st)[1]])
                                  for r, s in keys_rs})[0])
            recs.append({"stat": st, "contrast": f"{hi}-{lo}", **summarize(pt, reps, min_valid, ci_level)})
    df = pd.DataFrame(recs)
    df["ci_level"] = ci_level
    df["n_groups"] = G
    df["n_replicates"] = n_rep
    return df


def per_seed_table(obs: dict[tuple[int, int, str], ProbeObs], groups: list[str], stat: str, hi: str,
                   lo: str) -> pd.DataFrame:
    G = len(groups)
    recs = []
    for (r, s, c) in sorted(obs):
        if c != hi or (r, s, lo) not in obs:
            continue
        d = point_stat(obs[(r, s, hi)], stat, G) - point_stat(obs[(r, s, lo)], stat, G)
        recs.append({"lm_seed": r, "selection_seed": s, "stat": stat, "contrast": f"{hi}-{lo}", "value": d})
    df = pd.DataFrame(recs)
    return df
