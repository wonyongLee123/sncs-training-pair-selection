"""Default formulas. Use formulas.overrides in configuration to test an alternative implementation without changing the reference definitions. Preserve signs, scales, boundary rules and parameter order."""
from __future__ import annotations

import math

import numpy as np
from scipy.special import expit, gammaln, logsumexp

from .registry import formula

F64 = np.float64


def _f(x) -> np.ndarray:
    return np.asarray(x, dtype=F64)


# 1. Probe definitions
@formula("fit_scaler", eq0922="(2)", eq0921="4.1", srs="§5.1, §12.1",
         summary='Estimate feature means μ and SDs σ on training data alone. Set σ=1 for zero variance.')
def fit_scaler(h_train: np.ndarray) -> dict[str, np.ndarray]:
    h = _f(h_train)
    if h.ndim != 2 or h.shape[0] < 2:
        raise ValueError('fit_scaler requires a matrix with at least two rows')
    if not np.all(np.isfinite(h)):
        raise ValueError('fit_scaler: nonfinite values (NaN/Inf). Inspect extraction before proceeding.')
    mu = h.mean(axis=0)
    sd = h.std(axis=0, ddof=0)  # Population SD as in sklearn StandardScaler
    scale = np.where(sd > 0, sd, 1.0)
    return {"mu": mu, "scale": scale}


@formula("standardize", eq0922="(2)", eq0921="4.1 h~", srs="§5.1",
         summary="h~ = (h − μ) / σ")
def standardize(h: np.ndarray, mu: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (_f(h) - _f(mu)) / _f(scale)


@formula("probe_score", eq0922="(3)", eq0921="(1)", srs="§5.1",
         summary='z = wᵀ h~ + β (logit before sigmoid)')
def probe_score(h_tilde: np.ndarray, w: np.ndarray, beta: float) -> np.ndarray:
    return _f(h_tilde) @ _f(w) + F64(beta)


@formula("probability", eq0922="(3)", eq0921="(1)", srs="§5.1",
         summary="p = σ(z) = 1 / (1 + e^(−z))")
def probability(z: np.ndarray) -> np.ndarray:
    return expit(_f(z))


@formula("logistic_loss", eq0922="(4),(4a)", eq0921="(2)", srs="§5.4",
         summary='ℓ(y,z) = log(1 + e^(−y z)), y ∈ {+1(M), −1(G)}. Use stable softplus.')
def logistic_loss(y_signed: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, -_f(y_signed) * _f(z))


@formula("logistic_loss_grad_z", eq0922='Derivative of (4)', eq0921="A.4", srs="-",
         summary='∂ℓ/∂z = −y σ(−y z). Used in logistic_formula training and gradient checks.')
def logistic_loss_grad_z(y_signed: np.ndarray, z: np.ndarray) -> np.ndarray:
    y = _f(y_signed)
    return -y * expit(-y * _f(z))


@formula("objective", eq0922="(5)", eq0921="4.1", srs="§12.1",
         summary='J(w,β) = Σ_i Σ_v ℓ(y_iv, z_iv) + ‖w‖² / (2 C_reg). The intercept β is unpenalized.')
def objective(loss_values: np.ndarray, w: np.ndarray, c_reg: float) -> float:
    w = _f(w)
    return float(np.sum(_f(loss_values)) + (w @ w) / (2.0 * float(c_reg)))


@formula("regularization_grad", eq0922='Derivative of (5)', eq0921="A.4", srs="-",
         summary="∂/∂w [‖w‖²/(2C)] = w / C")
def regularization_grad(w: np.ndarray, c_reg: float) -> np.ndarray:
    return _f(w) / float(c_reg)


# 2. Mean and difference coordinates
@formula("center_halfdiff", eq0922="(6)", eq0921="A.4 c,d", srs="§5.3",
         summary='c = (h~0 + h~1)/2, d = (h~0 − h~1)/2 in shared standardized coordinates')
def center_halfdiff(h0: np.ndarray, h1: np.ndarray) -> dict[str, np.ndarray]:
    h0, h1 = _f(h0), _f(h1)
    return {"c": (h0 + h1) / 2.0, "d": (h0 - h1) / 2.0}


@formula("reconstruct_from_center", eq0922="(7)", eq0921="-", srs="§5.3",
         summary='h~0 = c + d, h~1 = c − d (lossless inverse)')
def reconstruct_from_center(c: np.ndarray, d: np.ndarray) -> dict[str, np.ndarray]:
    c, d = _f(c), _f(d)
    return {"h0": c + d, "h1": c - d}


@formula("label_mean_halfdiff", eq0922="(8)", eq0921="(4)", srs="§5.4",
         summary="u = (y0 + y1)/2,  v = (y0 − y1)/2.  MM:(1,0) GG:(−1,0) MG:(0,1) GM:(0,−1)")
def label_mean_halfdiff(y0_signed: np.ndarray, y1_signed: np.ndarray) -> dict[str, np.ndarray]:
    y0, y1 = _f(y0_signed), _f(y1_signed)
    return {"u": (y0 + y1) / 2.0, "v": (y0 - y1) / 2.0}


@formula("mean_activation_difference", eq0922="(9),(10)", eq0921="-", srs="-",
         summary='h̄_M − h̄_G = (2/N) Σ_i (u_i c_i + v_i d_i) for equal M and G counts only')
def mean_activation_difference(c: np.ndarray, d: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    c, d, u, v = _f(c), _f(d), _f(u), _f(v)
    # M count N = Σ_i (1[y0=+1]+1[y1=+1]) = Σ_i (1+u_i). G count = Σ_i (1−u_i).
    n_m = float(np.sum(1.0 + u))
    n_g = float(np.sum(1.0 - u))
    if n_m <= 0 or abs(n_m - n_g) > 1e-9:
        raise ValueError(f'Eq. (10) requires equal M and G counts (M={n_m}, G={n_g})')
    return (2.0 / n_m) * (u[:, None] * c + v[:, None] * d).sum(axis=0)


@formula("mean_activation_difference_direct", eq0922="(10a)", eq0921="-", srs="-",
         summary='Compute h̄_M − h̄_G directly over inputs for verification')
def mean_activation_difference_direct(h0: np.ndarray, h1: np.ndarray, y0_signed: np.ndarray,
                                      y1_signed: np.ndarray) -> np.ndarray:
    h = np.concatenate([_f(h0), _f(h1)])
    y = np.concatenate([_f(y0_signed), _f(y1_signed)])
    return h[y > 0].mean(axis=0) - h[y < 0].mean(axis=0)


# 3. Score decomposition and pair loss
@formula("score_mean_halfdiff", eq0922="(11),(12)", eq0921="(3)", srs="§5.2",
         summary="a = (z0 + z1)/2 (score_mean),  b = (z0 − z1)/2 (score_halfdiff)")
def score_mean_halfdiff(z0: np.ndarray, z1: np.ndarray) -> dict[str, np.ndarray]:
    z0, z1 = _f(z0), _f(z1)
    return {"a": (z0 + z1) / 2.0, "b": (z0 - z1) / 2.0}


@formula("scores_from_mean_halfdiff", eq0922="(12)", eq0921="(3)", srs="§5.2",
         summary='z0 = a + b, z1 = a − b (reconstruction TEST-11)')
def scores_from_mean_halfdiff(a: np.ndarray, b: np.ndarray) -> dict[str, np.ndarray]:
    a, b = _f(a), _f(b)
    return {"z0": a + b, "z1": a - b}


@formula("score_from_center", eq0922="(11)", eq0921="4.5", srs="§5.3",
         summary='a = wᵀc + β, b = wᵀd (exact for linear scores)')
def score_from_center(c: np.ndarray, d: np.ndarray, w: np.ndarray, beta: float) -> dict[str, np.ndarray]:
    w = _f(w)
    return {"a": _f(c) @ w + F64(beta), "b": _f(d) @ w}


@formula("pair_loss_direct", eq0922="(13)", eq0921='Left side of (5)', srs="§5.4",
         summary='L_i = ℓ(y0, a+b) + ℓ(y1, a−b) (sum of two losses)')
def pair_loss_direct(a: np.ndarray, b: np.ndarray, y0_signed: np.ndarray, y1_signed: np.ndarray) -> np.ndarray:
    a, b = _f(a), _f(b)
    return logistic_loss(y0_signed, a + b) + logistic_loss(y1_signed, a - b)


@formula("pair_loss_pq", eq0922="(14),(14a)-(14d)", eq0921="A.1-A.2", srs="-",
         summary='Move labels outside the log via ℓ(y,z) = log(1+e^z) − (1+y)/2·z to get L = P − Q, '
                 "P = log(1+e^(a+b)) + log(1+e^(a−b)),  Q = (1+u)a + v b")
def pair_loss_pq(a: np.ndarray, b: np.ndarray, y0_signed: np.ndarray, y1_signed: np.ndarray) -> dict[str, np.ndarray]:
    a, b, y0, y1 = _f(a), _f(b), _f(y0_signed), _f(y1_signed)
    P = np.logaddexp(0.0, a + b) + np.logaddexp(0.0, a - b)
    Q = (1 + y0) / 2 * (a + b) + (1 + y1) / 2 * (a - b)
    return {"P": P, "Q": Q, "loss": P - Q}


@formula("pair_loss_decomposed", eq0922="(15)", eq0921="(5)", srs="§5.4",
         summary="L = log(e^a + e^−a + e^b + e^−b) − u a − v b  = log[2(cosh a + cosh b)] − ua − vb. "
                 'using log-sum-exp to prevent overflow.')
def pair_loss_decomposed(a: np.ndarray, b: np.ndarray, u: np.ndarray, v: np.ndarray) -> dict[str, np.ndarray]:
    a, b, u, v = _f(a), _f(b), _f(u), _f(v)
    stacked = np.stack([a, -a, b, -b], axis=0)
    cost = logsumexp(stacked, axis=0)  # (i) Label-independent cost
    common_reward = u * a              # (ii) Shared reward
    diff_reward = v * b                # (iii) Difference reward
    return {"loss": cost - common_reward - diff_reward, "cost_term": cost,
            "common_reward_term": common_reward, "diff_reward_term": diff_reward}


@formula("pair_loss_grad_ab", eq0922="(16),(17),(17a)", eq0921="A.3 (A.4)", srs="-",
         summary="g_a = sinh a/(cosh a + cosh b) − u,  g_b = sinh b/(cosh a + cosh b) − v. "
                 'Stable evaluation: sinh a/(cosh a+cosh b) = (e^a − e^−a)/(e^a+e^−a+e^b+e^−b).')
def pair_loss_grad_ab(a: np.ndarray, b: np.ndarray, u: np.ndarray, v: np.ndarray) -> dict[str, np.ndarray]:
    a, b, u, v = _f(a), _f(b), _f(u), _f(v)
    lse = logsumexp(np.stack([a, -a, b, -b]), axis=0)
    ratio_a = np.exp(a - lse) - np.exp(-a - lse)
    ratio_b = np.exp(b - lse) - np.exp(-b - lse)
    return {"g_a": ratio_a - u, "g_b": ratio_b - v}


@formula("pair_loss_grad_w", eq0922="(17b)", eq0921="(6)", srs="-",
         summary='∇_w Σ L_i = Σ (g_a,i c_i + g_b,i d_i), ∂/∂β = Σ g_a,i (add w/C separately)')
def pair_loss_grad_w(g_a: np.ndarray, g_b: np.ndarray, c: np.ndarray, d: np.ndarray) -> dict[str, np.ndarray]:
    g_a, g_b = _f(g_a), _f(g_b)
    return {"grad_w": (g_a[:, None] * _f(c) + g_b[:, None] * _f(d)).sum(axis=0), "grad_beta": g_a.sum()}


# 4. Decision rule
@formula("pair_margins", eq0922="(21),(22)", eq0921="4.2, A.5", srs="§5.5, §14.1",
         summary='min_margin = a − |b| − t, max_margin = a + |b| − t. Both detected ⇔ a−|b| ≥ t, '
                 'both negative ⇔ a+|b| < t. This restates the decision rule without establishing causation.')
def pair_margins(a: np.ndarray, b: np.ndarray, t: float) -> dict[str, np.ndarray]:
    a, b = _f(a), _f(b)
    t = F64(t)
    with np.errstate(invalid="ignore"):
        a_minus_t = a - t
        mn = a - np.abs(b) - t
        mx = a + np.abs(b) - t
    return {"a_minus_t": a_minus_t, "min_margin": mn, "max_margin": mx,
            "both_positive": mn >= 0, "both_negative": mx < 0}


@formula("normalized_scores", eq0922="-", eq0921='H3, Section 6 table', srs="§5.6",
         summary='(a − t)/s, b/s. Use the positive calibration non-M score SD s. Return NA for s=0.')
def normalized_scores(a: np.ndarray, b: np.ndarray, t: float, s: float) -> dict[str, np.ndarray]:
    a, b = _f(a), _f(b)
    if not (s > 0 and math.isfinite(s)):
        nan = np.full_like(a, np.nan)
        return {"a_minus_t_over_s": nan, "b_over_s": nan.copy()}
    with np.errstate(invalid="ignore"):
        return {"a_minus_t_over_s": (a - F64(t)) / s, "b_over_s": b / s}


@formula("score_spread", eq0922="-", eq0921="H3 s", srs="§5.6",
         summary='s = std(calibration non-M scores, ddof=1). Return NA (None) for fewer than two scores or zero SD.')
def score_spread(neg_scores: np.ndarray) -> float | None:
    x = _f(neg_scores)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return None
    s = float(np.std(x, ddof=1))
    return s if s > 0 else None


# 5. Selecting B
@formula("balanced_subset_log_weight", eq0922="(23)", eq0921="(7), A.6", srs="§11.1",
         summary="log W(k) = log C(nMM,k) + log C(nGG,k) + log C(nT, N−2k).  P(k) ∝ W(k). "
                 'Infeasible k gives −inf.')
def balanced_subset_log_weight(k: np.ndarray, n_mm: int, n_gg: int, n_t: int, n_pairs: int) -> np.ndarray:
    k = np.asarray(k, dtype=np.int64)

    def log_comb(n: int, r: np.ndarray) -> np.ndarray:
        r = np.asarray(r, dtype=np.int64)
        ok = (r >= 0) & (r <= n)
        out = np.full(r.shape, -np.inf)
        rr = r[ok].astype(F64)
        out[ok] = gammaln(n + 1.0) - gammaln(rr + 1.0) - gammaln(n - rr + 1.0)
        return out

    return log_comb(n_mm, k) + log_comb(n_gg, k) + log_comb(n_t, n_pairs - 2 * k)


# 6. Threshold and metrics
@formula("fpr_at_threshold", eq0922="(24)", eq0921='Right side of (9)', srs="§12.3",
         summary='FPR_cal(t) = (1/n−) Σ_{non-M} 1[z_j ≥ t]')
def fpr_at_threshold(neg_scores: np.ndarray, t: float) -> float:
    x = _f(neg_scores)
    if x.size == 0:
        raise ValueError('No negative scores')
    return float(np.mean(x >= F64(t)))


@formula("threshold_at_fpr", eq0922="(24)", eq0921="(9)", srs="§12.3",
         summary="t = min{ s ∈ {nextafter(z_j,+∞)} ∪ {+∞} : FPR_cal(s) ≤ target }. "
                 'Include or exclude all tied scores together. Positive if z ≥ t.')
def threshold_at_fpr(neg_scores: np.ndarray, target_fpr: float) -> dict:
    x = _f(neg_scores)
    if x.size == 0:
        raise ValueError('No calibration negatives. Threshold undefined (SRS §12.3 failure)')
    if not np.all(np.isfinite(x)):
        raise ValueError('Nonfinite calibration scores')
    n = x.size
    uniq, counts = np.unique(x, return_counts=True)            # Ascending
    n_above = n - np.cumsum(counts)                              # Number with z > uniq[j]
    fpr_candidates = n_above / n                                 # FPR at nextafter(uniq[j])
    ok = np.nonzero(fpr_candidates <= target_fpr + 1e-15)[0]
    n_ties = int(np.sum(counts[counts > 1]))
    if ok.size == 0:  # Only a negative target excludes the final candidate above the maximum with FPR zero.
        return {"threshold_kind": "positive_infinity", "threshold_value": None, "realized_fpr": 0.0,
                "n_negative": n, "n_ties": n_ties}
    j = int(ok[0])
    t = float(np.nextafter(uniq[j], np.inf))
    return {"threshold_kind": "finite", "threshold_value": t, "realized_fpr": float(fpr_candidates[j]),
            "n_negative": n, "n_ties": n_ties}


@formula("decide_positive", eq0922="-", eq0921='Decision under (1)', srs="§2 threshold_logit",
         summary='predicted_M = z ≥ t (all negative when t=+∞)')
def decide_positive(z: np.ndarray, threshold_kind: str, threshold_value: float | None) -> np.ndarray:
    z = _f(z)
    if threshold_kind == "positive_infinity":
        return np.zeros(z.shape, dtype=bool)
    return z >= F64(threshold_value)


@formula("mm_recall", eq0922="(25)", eq0921="(8)", srs="§13.1",
         summary='Recall_MM = (1/|P_MM|) Σ_i (1[z_i0≥t] + 1[z_i1≥t])/2 with equal pair weights. '
                 'Use a weighted mean when bootstrap weights are provided.')
def mm_recall(det0: np.ndarray, det1: np.ndarray, weights: np.ndarray | None = None) -> float:
    per_pair = (_f(det0) + _f(det1)) / 2.0
    if per_pair.size == 0:
        return float("nan")
    if weights is None:
        return float(per_pair.mean())
    w = _f(weights)
    s = w.sum()
    return float((w * per_pair).sum() / s) if s > 0 else float("nan")


@formula("transition_m_recall", eq0922="2026-10-04 H1", eq0921="-", srs="2026-10-04 retained design",
         summary="Recall_T = weighted recall of the M input in MG/GM transition pairs.")
def transition_m_recall(det_m: np.ndarray, weights: np.ndarray | None = None) -> float:
    values = _f(det_m)
    if values.size == 0:
        return float("nan")
    if weights is None:
        return float(values.mean())
    w = _f(weights)
    s = w.sum()
    return float((w * values).sum() / s) if s > 0 else float("nan")


@formula("generalization_gap", eq0922="2026-10-04 H1", eq0921="-", srs="2026-10-04 retained design",
         summary="G_A = Recall_MM(A) - Recall_T(A), using the same calibrated threshold.")
def generalization_gap(recall_mm: float, recall_t: float) -> float:
    return float(recall_mm) - float(recall_t)


@formula("primary_contrast", eq0922="(26)", eq0921='Section 6 Δ', srs="§3.1",
         summary="Δ_R = Recall_MM(C) − Recall_MM(A),  Δ_F = FPR_test(C) − FPR_test(A)")
def primary_contrast(recall_c: float, recall_a: float, fpr_c: float, fpr_a: float) -> dict[str, float]:
    return {"delta_recall": float(recall_c) - float(recall_a), "delta_fpr": float(fpr_c) - float(fpr_a)}


@formula("aggregate_delta", eq0922="(27)", eq0921="(10)", srs="§13.2",
         summary='Δ̂ = (1/R) Σ_r (1/S) Σ_s Δ(r,s). Average selections first and weight LM seeds equally.')
def aggregate_delta(delta_matrix: np.ndarray) -> float:
    m = _f(delta_matrix)  # Propagate NaN across the (R,S) matrix.
    if m.ndim != 2:
        raise ValueError('delta_matrix must have shape (R,S)')
    return float(np.mean(np.mean(m, axis=1)))


@formula("destandardize_weights", eq0922='Section 12.4 (unnumbered)', eq0921="-", srs="§5.6",
         summary='z = Σ (w_j/σ_j) h_j + (β − Σ w_j μ_j/σ_j): weights and intercept in original coordinates')
def destandardize_weights(w: np.ndarray, beta: float, mu: np.ndarray, scale: np.ndarray) -> dict:
    w, mu, scale = _f(w), _f(mu), _f(scale)
    w_raw = w / scale
    return {"w_raw": w_raw, "beta_raw": float(beta - np.sum(w * mu / scale))}


# 7. Toy example (Eqs. 18–20)
@formula("toy_transition_pair", eq0922="(18)", eq0921='Example 7, SRS §15.1', srs="§15.1",
         summary='Switching pairs: c=(q,0), d=(0,r), labels (r,−r). q,r ∈ {±1}.')
def toy_transition_pair(q: np.ndarray, r: np.ndarray) -> dict[str, np.ndarray]:
    q, r = _f(q), _f(r)
    c = np.stack([q, np.zeros_like(q)], axis=1)
    d = np.stack([np.zeros_like(r), r], axis=1)
    return {"c": c, "d": d, "y0": r, "y1": -r}


@formula("toy_retained_pair", eq0922="(19),(20)", eq0921='Example 7', srs="§15.1",
         summary='Stable pairs: c=(u,0) under failure or c=(0,u) under success, d=0, labels (u,u).')
def toy_retained_pair(u: np.ndarray, condition: str) -> dict[str, np.ndarray]:
    u = _f(u)
    z = np.zeros_like(u)
    if condition == "failure":
        c = np.stack([u, z], axis=1)
    elif condition == "success":
        c = np.stack([z, u], axis=1)
    else:
        raise ValueError('condition must be failure|success')
    return {"c": c, "d": np.zeros_like(c), "y0": u, "y1": u.copy()}
