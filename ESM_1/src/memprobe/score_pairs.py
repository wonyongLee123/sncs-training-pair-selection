"""Derive a,b, threshold margins and loss identities from input logits. Restrict label-dependent losses to M/G pairs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .formulas import FormulaSet
from .manifest import MemprobeError

SIGNED = {"M": 1.0, "G": -1.0}


def pair_scores(inp: pd.DataFrame, pairs: pd.DataFrame, thr: dict, F: FormulaSet, s: float | None) -> pd.DataFrame:
    """Join row_uid, z and predicted_M to build_pairs output one-to-one."""
    zmap = inp.set_index("row_uid")
    if zmap.index.duplicated().any():
        raise MemprobeError('Duplicate prediction row_uid')
    p = pairs.copy()
    try:
        z0 = zmap.loc[p["row_uid0"], "z"].to_numpy(float)
        z1 = zmap.loc[p["row_uid1"], "z"].to_numpy(float)
        d0 = zmap.loc[p["row_uid0"], "predicted_M"].to_numpy(bool)
        d1 = zmap.loc[p["row_uid1"], "predicted_M"].to_numpy(bool)
    except KeyError as e:
        raise MemprobeError(f'Missing pair variant score: {e}') from e
    ab = F.score_mean_halfdiff(z0, z1)
    back = F.scores_from_mean_halfdiff(ab["a"], ab["b"])
    err = max(np.max(np.abs(back["z0"] - z0), initial=0), np.max(np.abs(back["z1"] - z1), initial=0))
    if err > 1e-10 * (1 + np.max(np.abs(np.r_[z0, z1]), initial=0)):
        raise MemprobeError(f'Score reconstruction failed (TEST-11): {err}')
    t = np.inf if thr["threshold_kind"] == "positive_infinity" else float(thr["threshold_value"])
    mg = F.pair_margins(ab["a"], ab["b"], t)
    p["z0"], p["z1"], p["det0"], p["det1"] = z0, z1, d0, d1
    p["score_mean"], p["score_halfdiff"] = ab["a"], ab["b"]
    p["a"], p["b"] = ab["a"], ab["b"]  # Aliases follow formula notation.
    p["t"] = t if np.isfinite(t) else np.nan
    p["threshold_kind"] = thr["threshold_kind"]
    for k in ("a_minus_t", "min_margin", "max_margin", "both_positive", "both_negative"):
        p[k] = mg[k]
    ns = F.normalized_scores(ab["a"], ab["b"], t if np.isfinite(t) else np.nan, s if s is not None else np.nan)
    p["a_minus_t_over_s"], p["b_over_s"] = ns["a_minus_t_over_s"], ns["b_over_s"]
    p["score_sd_s"] = s if s is not None else np.nan
    # Label decomposition and loss apply only to M/G pairs (SRS §3.2).
    mgm = p["mg_only"].to_numpy()
    y0 = np.array([SIGNED.get(x, np.nan) for x in p["label0"]])
    y1 = np.array([SIGNED.get(x, np.nan) for x in p["label1"]])
    uv = F.label_mean_halfdiff(y0, y1)
    p["y0_signed"], p["y1_signed"], p["u"], p["v"] = y0, y1, uv["u"], uv["v"]
    for col in ("pair_loss", "cost_term", "common_reward_term", "diff_reward_term", "pair_loss_direct", "g_a", "g_b",
                "loss_identity_error", "loss_P", "loss_Q"):
        p[col] = np.nan
    if mgm.any():
        a, b, u, v = ab["a"][mgm], ab["b"][mgm], uv["u"][mgm], uv["v"][mgm]
        dec = F.pair_loss_decomposed(a, b, u, v)
        direct = F.pair_loss_direct(a, b, y0[mgm], y1[mgm])
        g = F.pair_loss_grad_ab(a, b, u, v)
        pq = F.pair_loss_pq(a, b, y0[mgm], y1[mgm])
        p.loc[mgm, "loss_P"] = pq["P"]
        p.loc[mgm, "loss_Q"] = pq["Q"]
        p.loc[mgm, "pair_loss"] = dec["loss"]
        p.loc[mgm, "cost_term"] = dec["cost_term"]
        p.loc[mgm, "common_reward_term"] = dec["common_reward_term"]
        p.loc[mgm, "diff_reward_term"] = dec["diff_reward_term"]
        p.loc[mgm, "pair_loss_direct"] = direct
        p.loc[mgm, "loss_identity_error"] = np.abs(dec["loss"] - direct)
        p.loc[mgm, "g_a"] = g["g_a"]
        p.loc[mgm, "g_b"] = g["g_b"]
    return p


PAIR_FORMULAS = ["score_mean_halfdiff", "scores_from_mean_halfdiff", "pair_margins", "normalized_scores",
                 "label_mean_halfdiff", "pair_loss_decomposed", "pair_loss_direct", "pair_loss_pq", "pair_loss_grad_ab",
                 "decide_positive"]


def weight_level_analysis(probe, X_train: np.ndarray, rows_train: pd.DataFrame, pairs_train: pd.DataFrame,
                          F: FormulaSet) -> tuple[dict, dict[str, np.ndarray]]:
    """Compute c,d in the fitted scaler coordinates and verify linear score, gradient and weight relations on training inputs."""
    if probe.w is None:
        return {"note": 'Nonlinear probe: no weight-level interpretation (0922 Q7)'}, {}
    Xs = F.standardize(X_train, probe.mu, probe.scale)
    pos = pd.Series(np.arange(len(rows_train)), index=rows_train["row_uid"])
    h0 = Xs[pos.loc[pairs_train["row_uid0"]].to_numpy()]
    h1 = Xs[pos.loc[pairs_train["row_uid1"]].to_numpy()]
    cd = F.center_halfdiff(h0, h1)
    y0 = np.array([SIGNED[x] for x in pairs_train["label0"]])
    y1 = np.array([SIGNED[x] for x in pairs_train["label1"]])
    uv = F.label_mean_halfdiff(y0, y1)
    diff = F.mean_activation_difference(cd["c"], cd["d"], uv["u"], uv["v"])
    n_m = float(np.sum(1 + uv["u"]))
    c_part = (2.0 / n_m) * (uv["u"][:, None] * cd["c"]).sum(axis=0)
    d_part = (2.0 / n_m) * (uv["v"][:, None] * cd["d"]).sum(axis=0)
    sc = F.score_from_center(cd["c"], cd["d"], probe.w, probe.beta)
    g = F.pair_loss_grad_ab(sc["a"], sc["b"], uv["u"], uv["v"])
    gw = F.pair_loss_grad_w(g["g_a"], g["g_b"], cd["c"], cd["d"])
    grad_c = (g["g_a"][:, None] * cd["c"]).sum(axis=0)
    grad_d = (g["g_b"][:, None] * cd["d"]).sum(axis=0)
    reg = F.regularization_grad(probe.w, probe.c_reg)
    resid = gw["grad_w"] + reg
    raw = F.destandardize_weights(probe.w, probe.beta, probe.mu, probe.scale)
    wn = float(np.linalg.norm(probe.w))

    def cos(x, y):
        nx, ny = np.linalg.norm(x), np.linalg.norm(y)
        return float(x @ y / (nx * ny)) if nx > 0 and ny > 0 else None

    summary = {
        "n_train_pairs": int(len(pairs_train)), "w_norm": wn, "beta": float(probe.beta), "C": probe.c_reg,
        "mean_diff_norm": float(np.linalg.norm(diff)), "mean_diff_c_part_norm": float(np.linalg.norm(c_part)),
        "mean_diff_d_part_norm": float(np.linalg.norm(d_part)), "cos_w_mean_diff": cos(probe.w, diff),
        "cos_w_c_part": cos(probe.w, c_part), "cos_w_d_part": cos(probe.w, d_part),
        "grad_c_part_norm": float(np.linalg.norm(grad_c)), "grad_d_part_norm": float(np.linalg.norm(grad_d)),
        "grad_beta": float(gw["grad_beta"]), "stationarity_residual_norm": float(np.linalg.norm(resid)),
        "stationarity_residual_rel": float(np.linalg.norm(resid) / max(np.linalg.norm(reg), 1e-300)),
        "beta_raw": raw["beta_raw"], "train_mean_a": float(np.mean(sc["a"])),
        "train_mean_abs_b": float(np.mean(np.abs(sc["b"]))),
    }
    vectors = {"w_std": probe.w, "w_raw": raw["w_raw"], "mean_diff": diff, "mean_diff_c_part": c_part,
               "mean_diff_d_part": d_part, "grad_w": gw["grad_w"], "grad_c_part": grad_c, "grad_d_part": grad_d}
    return summary, vectors


WEIGHT_FORMULAS = ["standardize", "center_halfdiff", "label_mean_halfdiff", "mean_activation_difference",
                   "score_from_center", "pair_loss_grad_ab", "pair_loss_grad_w", "regularization_grad",
                   "destandardize_weights"]
