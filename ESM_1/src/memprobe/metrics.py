"""Use unit weights for point estimates and group multiplicities for bootstrap draws. Return NA for missing or zero denominators."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .formulas import FormulaSet


def weighted_auroc(scores: np.ndarray, is_pos: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Weighted AUROC for W of shape (B,n). Ties count 0.5. Return NaN for zero positive or negative weight."""
    W = np.atleast_2d(np.asarray(W, float))
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    pos = is_pos[order].astype(float)
    Ws = W[:, order]
    starts = np.r_[0, np.nonzero(np.diff(s))[0] + 1]
    Pg = np.add.reduceat(Ws * pos, starts, axis=1)
    Ng = np.add.reduceat(Ws * (1 - pos), starts, axis=1)
    Ptot, Ntot = Pg.sum(axis=1), Ng.sum(axis=1)
    neg_before = np.cumsum(Ng, axis=1) - Ng
    num = (Pg * (neg_before + 0.5 * Ng)).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / (Ptot * Ntot)
    out[(Ptot <= 0) | (Ntot <= 0)] = np.nan
    return out


def _ratio(num: float, den: float) -> float:
    return num / den if den > 0 else float("nan")


def probe_metrics(inp: pd.DataFrame, pairs: pd.DataFrame, F: FormulaSet,
                  group_weight: dict[str, float] | None = None) -> tuple[dict, dict]:
    """Compute input metrics from labels, pair types, scores, predictions and groups, and pair metrics from paired decisions."""
    gw = (lambda g: 1.0) if group_weight is None else (lambda g: group_weight.get(g, 0.0))
    wi = np.array([gw(g) for g in inp["group_id"]], float)
    wp = np.array([gw(g) for g in pairs["group_id"]], float)
    lab = inp["behavior_label"].to_numpy()
    pred = inp["predicted_M"].to_numpy().astype(bool)
    z = inp["z"].to_numpy(float)
    is_m = lab == "M"
    v: dict = {}
    na: dict = {}

    def put(name, val, reason):
        if val is None or (isinstance(val, float) and np.isnan(val)):
            v[name] = None
            na[name] = reason
        else:
            v[name] = float(val)

    mm = pairs["pair_type"].to_numpy() == "MM"
    put("mm_recall", F.mm_recall(pairs.loc[mm, "det0"].to_numpy(), pairs.loc[mm, "det1"].to_numpy(), wp[mm])
        if mm.any() else None, 'No test MM pairs')
    both = (pairs["det0"] & pairs["det1"]).to_numpy(float)
    put("mm_both_recall", _ratio((wp[mm] * both[mm]).sum(), wp[mm].sum()) if mm.any() else None, 'No MM')
    neg = ~is_m
    put("fpr_all", _ratio((wi * (neg & pred)).sum(), (wi * neg).sum()), 'No non-M inputs')
    for L in ("G", "O"):
        m = lab == L
        put(f"fpr_{L}", _ratio((wi * (m & pred)).sum(), (wi * m).sum()), f'No {L} inputs')
    gg_inputs = (inp["pair_type"].to_numpy() == "GG")
    put("fpr_GG_inputs", _ratio((wi * (gg_inputs & pred)).sum(), (wi * gg_inputs).sum()), 'No GG inputs')
    pair_types = pairs["pair_type"].to_numpy()
    transition = np.isin(pair_types, ["MG", "GM"])
    det_m = np.where(pair_types[transition] == "MG",
                     pairs.loc[transition, "det0"].to_numpy(),
                     pairs.loc[transition, "det1"].to_numpy())
    put("transition_m_recall", F.transition_m_recall(det_m, wp[transition]) if transition.any() else None,
        "no transition M inputs")
    mm_recall_value = v.get("mm_recall")
    transition_recall_value = v.get("transition_m_recall")
    put("generalization_gap", F.generalization_gap(mm_recall_value, transition_recall_value)
        if mm_recall_value is not None and transition_recall_value is not None else None,
        "no MM or transition M inputs")
    put("m_recall_all", _ratio((wi * (is_m & pred)).sum(), (wi * is_m).sum()), 'No M inputs')
    au = weighted_auroc(z, is_m, wi[None, :])[0]
    put("auroc_all", au, 'Missing M or non-M')
    if is_m.any() and neg.any():
        v["auprc"] = float(average_precision_score(is_m.astype(int), z, sample_weight=wi))
        v["positive_rate"] = float(_ratio((wi * is_m).sum(), wi.sum()))
    else:
        put("auprc", None, 'Missing M or non-M')
    ret = pairs["pair_type"].isin(["MM", "GG"]).to_numpy()
    if ret.any():
        au_r = weighted_auroc(pairs.loc[ret, "a"].to_numpy(float), (pairs.loc[ret, "pair_type"] == "MM").to_numpy(),
                              wp[ret][None, :])[0]
        put("retained_pair_auroc", au_r, 'Missing MM or GG')
    else:
        put("retained_pair_auroc", None, 'No stable pairs')
    tpr = v.get("m_recall_all")
    fpr = v.get("fpr_all")
    put("balanced_accuracy", (tpr + (1 - fpr)) / 2 if tpr is not None and fpr is not None else None,
        'Recall/FPR unavailable')
    tp = (wi * (is_m & pred)).sum()
    fp = (wi * (neg & pred)).sum()
    fn = (wi * (is_m & ~pred)).sum()
    # Return NA for a zero denominator.
    put("f1", _ratio(2 * tp, 2 * tp + fp + fn), "TP+FP+FN=0")
    v.update({"n_pairs": int(len(pairs)), "n_inputs": int(len(inp)), "n_groups": int(inp["group_id"].nunique()),
              "n_positive": int(is_m.sum()), "n_negative": int(neg.sum()), "n_O": int((lab == "O").sum()),
              "n_MM_pairs": int(mm.sum()), "n_GG_pairs": int((pairs["pair_type"] == "GG").sum())})
    return v, na


def metrics_by_presence(inp: pd.DataFrame, pairs: pd.DataFrame, F: FormulaSet) -> dict:
    out = {}
    for cond in sorted(inp["presence_condition"].unique()):
        sub_i = inp[inp["presence_condition"] == cond]
        sub_p = pairs[pairs["presence_condition"] == cond]
        vals, na = probe_metrics(sub_i, sub_p, F)
        out[cond] = {k: vals.get(k) for k in ("mm_recall", "fpr_all", "auroc_all", "retained_pair_auroc",
                                              "transition_m_recall", "n_pairs", "n_MM_pairs")}
        out[cond]["na"] = na
    return out
