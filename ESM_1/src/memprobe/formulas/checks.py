"""Run python -m memprobe check-formulas after changing a formula. Identity and gradient checks validate implementation only."""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from .registry import FormulaSet


@dataclass
class CheckResult:
    name: str
    formulas: str
    passed: bool
    max_error: float | None
    tolerance: float | None
    detail: str

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def _close(x, y, atol=1e-10, rtol=1e-10) -> tuple[bool, float]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    err = np.abs(x - y)
    ok = bool(np.all(err <= atol + rtol * np.abs(y)))
    return ok, float(err.max()) if err.size else 0.0


def run_all_checks(F: FormulaSet, seed: int = 12345) -> list[CheckResult]:
    rng = np.random.default_rng(seed)
    out: list[CheckResult] = []

    # 1. Reconstruct scores (TEST-11).
    z0, z1 = rng.normal(0, 5, 10000), rng.normal(0, 5, 10000)
    ab = F.score_mean_halfdiff(z0, z1)
    back = F.scores_from_mean_halfdiff(ab["a"], ab["b"])
    ok0, e0 = _close(back["z0"], z0)
    ok1, e1 = _close(back["z1"], z1)
    out.append(CheckResult("score_reconstruction", "score_mean_halfdiff, scores_from_mean_halfdiff",
                           ok0 and ok1, max(e0, e1), 1e-10, "z0=a+b, z1=a-b (float64 1e-10 abs+rel)"))

    # 2. Label decomposition (Eq. 8)
    table = {"MM": (1, 1, 1, 0), "GG": (-1, -1, -1, 0), "MG": (1, -1, 0, 1), "GM": (-1, 1, 0, -1)}
    ok = True
    for _, (y0, y1, u, v) in table.items():
        uv = F.label_mean_halfdiff(np.array([y0]), np.array([y1]))
        ok &= bool(uv["u"][0] == u and uv["v"][0] == v)
    out.append(CheckResult("label_uv_table", "label_mean_halfdiff", ok, None, None, "MM(1,0) GG(-1,0) MG(0,1) GM(0,-1)"))

    # 3. Pair loss identity for random and extreme values (TEST-12)
    worst = 0.0
    all_ok = True
    finite = True
    for (y0, y1, _, _) in table.values():
        a = np.concatenate([rng.normal(0, 4, 5000), [1000, -1000, 0, 1000, -1000]])
        b = np.concatenate([rng.normal(0, 4, 5000), [0, 0, 1000, -1000, 1000]])
        y0a, y1a = np.full(a.shape, float(y0)), np.full(a.shape, float(y1))
        uv = F.label_mean_halfdiff(y0a, y1a)
        direct = F.pair_loss_direct(a, b, y0a, y1a)
        dec = F.pair_loss_decomposed(a, b, uv["u"], uv["v"])["loss"]
        pq = F.pair_loss_pq(a, b, y0a, y1a)["loss"]
        okpq, epq = _close(pq, direct, atol=1e-9, rtol=1e-12)
        all_ok &= okpq
        worst = max(worst, epq)
        finite &= bool(np.all(np.isfinite(direct)) and np.all(np.isfinite(dec)))
        okk, e = _close(dec, direct, atol=1e-9, rtol=1e-12)
        all_ok &= okk
        worst = max(worst, e)
    out.append(CheckResult("pair_loss_identity", "pair_loss_direct, pair_loss_pq, pair_loss_decomposed",
                           all_ok and finite, worst, 1e-9,
                           'Eq. (13) = (14) P−Q = (15) log(Σe^{±a,±b}) − ua − vb, including extremes ±1000'))

    # 4. Compare g_a and g_b to numerical derivatives.
    a, b = rng.normal(0, 2, 2000), rng.normal(0, 2, 2000)
    u = rng.choice([-1.0, 0.0, 1.0], 2000)
    v = np.where(u == 0, rng.choice([-1.0, 1.0], 2000), 0.0)
    g = F.pair_loss_grad_ab(a, b, u, v)
    h = 1e-6
    L = lambda aa, bb: F.pair_loss_decomposed(aa, bb, u, v)["loss"]  # noqa: E731
    num_a = (L(a + h, b) - L(a - h, b)) / (2 * h)
    num_b = (L(a, b + h) - L(a, b - h)) / (2 * h)
    oka, ea = _close(g["g_a"], num_a, atol=1e-6, rtol=1e-5)
    okb, eb = _close(g["g_b"], num_b, atol=1e-6, rtol=1e-5)
    out.append(CheckResult("pair_loss_gradient", "pair_loss_grad_ab", oka and okb, max(ea, eb), 1e-6,
                           'Eqs. (16), (17), (17a) vs central differences'))

    # 5. Compare Eq. 17b to numerical input-loss gradients.
    D, n = 6, 50
    c, d = rng.normal(size=(n, D)), rng.normal(size=(n, D))
    w, beta = rng.normal(size=D) * 0.5, 0.3
    y0 = rng.choice([-1.0, 1.0], n)
    y1 = rng.choice([-1.0, 1.0], n)
    uv = F.label_mean_halfdiff(y0, y1)

    def total(wv, bt):
        s = F.score_from_center(c, d, wv, bt)
        return float(np.sum(F.pair_loss_decomposed(s["a"], s["b"], uv["u"], uv["v"])["loss"]))

    s = F.score_from_center(c, d, w, beta)
    gab = F.pair_loss_grad_ab(s["a"], s["b"], uv["u"], uv["v"])
    gw = F.pair_loss_grad_w(gab["g_a"], gab["g_b"], c, d)
    num = np.array([(total(w + h * e, beta) - total(w - h * e, beta)) / (2 * h) for e in np.eye(D)])
    numb = (total(w, beta + h) - total(w, beta - h)) / (2 * h)
    okw, ew = _close(gw["grad_w"], num, atol=1e-5, rtol=1e-5)
    okb2, eb2 = _close(gw["grad_beta"], numb, atol=1e-5, rtol=1e-5)
    out.append(CheckResult("weight_gradient", "pair_loss_grad_w, score_from_center", okw and okb2, max(ew, eb2), 1e-5,
                           'Eq. (17b) vs numerical derivative'))

    # 6. Check input loss gradients numerically.
    y = rng.choice([-1.0, 1.0], 1000)
    z = rng.normal(0, 3, 1000)
    num = (F.logistic_loss(y, z + h) - F.logistic_loss(y, z - h)) / (2 * h)
    okz, ez = _close(F.logistic_loss_grad_z(y, z), num, atol=1e-6, rtol=1e-5)
    out.append(CheckResult("input_loss_gradient", "logistic_loss, logistic_loss_grad_z", okz, ez, 1e-6,
                           'Verify training gradients for logistic_formula'))

    # 7. Invert c,d and link scores to features (Eqs. 6, 7, 11).
    h0, h1 = rng.normal(size=(100, D)), rng.normal(size=(100, D))
    cd = F.center_halfdiff(h0, h1)
    rec = F.reconstruct_from_center(cd["c"], cd["d"])
    ok7a, e7a = _close(rec["h0"], h0)
    ok7b, e7b = _close(rec["h1"], h1)
    z0 = F.probe_score(h0, w, beta)
    z1 = F.probe_score(h1, w, beta)
    ab = F.score_mean_halfdiff(z0, z1)
    s2 = F.score_from_center(cd["c"], cd["d"], w, beta)
    ok7c, e7c = _close(s2["a"], ab["a"])
    ok7d, e7d = _close(s2["b"], ab["b"])
    out.append(CheckResult("center_and_score_link", "center_halfdiff, reconstruct_from_center, score_from_center",
                           ok7a and ok7b and ok7c and ok7d, max(e7a, e7b, e7c, e7d), 1e-10,
                           'Inverse (c,d), a=wᵀc+β, b=wᵀd'))

    # 8. Compare Eqs. 10 and 10a with balanced M/G counts.
    types = ["MG"] * 10 + ["GM"] * 6 + ["MM"] * 5 + ["GG"] * 5
    y0 = np.array([table[t][0] for t in types], float)
    y1 = np.array([table[t][1] for t in types], float)
    h0, h1 = rng.normal(size=(len(types), D)), rng.normal(size=(len(types), D))
    cd = F.center_halfdiff(h0, h1)
    uv = F.label_mean_halfdiff(y0, y1)
    ok8, e8 = _close(F.mean_activation_difference(cd["c"], cd["d"], uv["u"], uv["v"]),
                     F.mean_activation_difference_direct(h0, h1, y0, y1))
    out.append(CheckResult("mean_activation_difference", "mean_activation_difference(_direct)", ok8, e8, 1e-10,
                           'Eq. (10) = Eq. (10a)'))

    # 9. Enumerate B probabilities (Example 9: 12/13, 1/13).
    lw = F.balanced_subset_log_weight(np.array([0, 1, 2]), 2, 2, 3, 4)
    p = np.exp(lw - np.logaddexp.reduce(lw[np.isfinite(lw)]))
    p = np.where(np.isfinite(lw), p, 0.0)
    enum = {0: 0, 1: 0, 2: 0}
    items = [("MM", i) for i in range(2)] + [("GG", i) for i in range(2)] + [("T", i) for i in range(3)]
    for comb in itertools.combinations(items, 4):
        k_mm = sum(1 for t, _ in comb if t == "MM")
        k_gg = sum(1 for t, _ in comb if t == "GG")
        if k_mm == k_gg:
            enum[k_mm] += 1
    tot = sum(enum.values())
    ok9, e9 = _close(p, np.array([enum[0] / tot, enum[1] / tot, enum[2] / tot]), atol=1e-12)
    out.append(CheckResult("balanced_subset_probability", "balanced_subset_log_weight", ok9, e9, 1e-12,
                           f'Enumeration {enum} (total {tot}) agrees with Eq. (23)'))

    # 10. FPR≤target, ties and positive affine invariance (Appendix A.7)
    neg = np.round(rng.normal(0, 1, 997), 2)  # Many ties
    thr = F.threshold_at_fpr(neg, 0.05)
    fpr = F.fpr_at_threshold(neg, thr["threshold_value"])
    alpha, gamma = 3.7, -2.1
    thr2 = F.threshold_at_fpr(alpha * neg + gamma, 0.05)
    test = rng.normal(0, 1, 5000)
    d1 = F.decide_positive(test, thr["threshold_kind"], thr["threshold_value"])
    d2 = F.decide_positive(alpha * test + gamma, thr2["threshold_kind"], thr2["threshold_value"])
    n_flip = int(np.sum(d1 != d2))
    ok10 = fpr <= 0.05 and abs(fpr - thr["realized_fpr"]) < 1e-15 and n_flip <= 2
    out.append(CheckResult("threshold_rule", "threshold_at_fpr, fpr_at_threshold, decide_positive", ok10,
                           float(n_flip), 2.0, f'Realized FPR={fpr:.4f}, {n_flip} decisions changed after affine transformation (rounding)'))

    # 11. Undo standardization (§12.4).
    mu, sc = rng.normal(size=D), rng.uniform(0.5, 3, D)
    hraw = rng.normal(size=(50, D))
    z_std = F.probe_score(F.standardize(hraw, mu, sc), w, beta)
    dw = F.destandardize_weights(w, beta, mu, sc)
    z_raw = hraw @ dw["w_raw"] + dw["beta_raw"]
    ok11, e11 = _close(z_raw, z_std)
    out.append(CheckResult("destandardize", "destandardize_weights, standardize, probe_score", ok11, e11, 1e-10,
                           'Standardized and original scores agree'))

    # 12. Decision relations (Eqs. 21, 22)
    a, b, t = rng.normal(0, 2, 5000), rng.normal(0, 2, 5000), 0.7
    m = F.pair_margins(a, b, t)
    both = ((a + b) >= t) & ((a - b) >= t)
    none = ((a + b) < t) & ((a - b) < t)
    ok12 = bool(np.all(m["both_positive"] == both) and np.all(m["both_negative"] == none))
    out.append(CheckResult("decision_relation", "pair_margins", ok12, None, None, 'a−|b|≥t ⇔ both detected'))

    # 13. Reproduce Example 5 (0921) using Eq. 16 (0922).
    ex = F.pair_loss_decomposed(np.array([-1.0, 0.0, 0.5, 1.0]), np.full(4, 1.5), np.zeros(4), np.ones(4))["loss"]
    ex2 = F.pair_loss_decomposed(np.array([0.0, 1, 2, 3]), np.zeros(4), np.ones(4), np.zeros(4))["loss"]
    gr = F.pair_loss_grad_ab(np.full(3, 0.5), np.array([1.5, 3.0, 5.0]), np.zeros(3), np.ones(3))["g_a"]
    ok13a, e13a = _close(ex, [0.553, 0.403, 0.440, 0.553], atol=6e-4)
    ok13b, e13b = _close(ex2, [1.386, 0.627, 0.254, 0.097], atol=6e-4)
    ok13c, e13c = _close(gr, [0.15, 0.047, 0.007], atol=6e-3)
    out.append(CheckResult("paper_examples", "pair_loss_decomposed, pair_loss_grad_ab", ok13a and ok13b and ok13c,
                           max(e13a, e13b, e13c), 6e-3, 'Reproduce the table and gradients 0.15, 0.047 and 0.007 in Example 5'))
    return out


def format_results(results: list[CheckResult]) -> str:
    lines = [f"{'check':34s} {'result':6s} {'max_err':>11s}  detail"]
    for r in results:
        err = "-" if r.max_error is None or (isinstance(r.max_error, float) and math.isnan(r.max_error)) \
            else f"{r.max_error:.2e}"
        lines.append(f"{r.name:34s} {'PASS' if r.passed else 'FAIL':6s} {err:>11s}  {r.detail}")
    return "\n".join(lines)
