"""Select the lowest feasible threshold on calibration G+O scores meeting the FPR target. Use nextafter boundaries to keep ties together."""
from __future__ import annotations

import numpy as np

from .config import CalibrationConfig
from .formulas import FormulaSet
from .manifest import MemprobeError


def calibrate(z_cal: np.ndarray, labels_cal: np.ndarray, cc: CalibrationConfig, F: FormulaSet) -> dict:
    neg_mask = np.isin(labels_cal, cc.negative_labels)
    neg = np.asarray(z_cal, float)[neg_mask]
    if neg.size == 0:
        raise MemprobeError('No calibration negatives (non-M). Failure under SRS §12.3')
    thr = F.threshold_at_fpr(neg, cc.target_fpr)
    s = F.score_spread(neg)
    out = {**thr, "target_fpr": cc.target_fpr, "n_calibration": int(len(z_cal)), "n_negative": int(neg.size),
           "n_positive": int((np.asarray(labels_cal) == "M").sum()), "decision_operator": ">=",
           "tie_policy": cc.tie_policy, "negative_score_sd": s,
           "warnings": []}
    if neg.size < cc.min_negatives_warning:
        out["warnings"].append(f'Calibration has {neg.size} non-M inputs < {cc.min_negatives_warning}. Threshold precision warning, '
                               'main-experiment redesign gate (SRS §8.3)')
    if s is None:
        out["warnings"].append('Non-M score SD zero or unavailable → normalized score (H3) unavailable')
    return out


def threshold_value_for_compare(thr: dict) -> float:
    return np.inf if thr["threshold_kind"] == "positive_infinity" else float(thr["threshold_value"])
