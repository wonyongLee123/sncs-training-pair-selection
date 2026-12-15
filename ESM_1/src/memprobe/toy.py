"""Two-dimensional synthetic check of switching and stable geometry. These are simulation results only."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .formulas import FormulaSet
from .manifest import atomic_write_json, atomic_write_text, derive_seed


def _pairs(F: FormulaSet, n_t: int, n_mm: int, n_gg: int, condition: str, rng) -> dict:
    q = rng.choice([-1.0, 1.0], n_t)
    r = rng.choice([-1.0, 1.0], n_t)
    tr = F.toy_transition_pair(q, r)
    u = np.r_[np.ones(n_mm), -np.ones(n_gg)]
    rt = F.toy_retained_pair(u, condition)
    c = np.r_[tr["c"], rt["c"]]
    d = np.r_[tr["d"], rt["d"]]
    y0 = np.r_[tr["y0"], rt["y0"]]
    y1 = np.r_[tr["y1"], rt["y1"]]
    ptype = np.array(["T"] * n_t + ["MM"] * n_mm + ["GG"] * n_gg)
    return {"c": c, "d": d, "y0": y0, "y1": y1, "ptype": ptype}


def _inputs(F: FormulaSet, P: dict, noise: float, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h = F.reconstruct_from_center(P["c"], P["d"])
    X = np.r_[h["h0"], h["h1"]] + rng.normal(0, noise, (2 * len(P["c"]), 2)) if noise > 0 else \
        np.r_[h["h0"], h["h1"]]
    y = np.r_[P["y0"], P["y1"]]
    pt = np.r_[P["ptype"], P["ptype"]]
    return X, y, pt


def run_toy(out_dir, F: FormulaSet | None = None, noises=(0.0, 0.1, 0.3, 0.5), c_regs=(0.1, 1.0, 10.0),
            n_train_pairs=(128, 256, 512), reps: int = 10, seed: int = 20260922, log=print) -> pd.DataFrame:
    F = F or FormulaSet()
    recs = []
    for cond in ("failure", "success"):
        for noise in noises:
            for creg in c_regs:
                for N in n_train_pairs:
                    for k in range(reps):
                        rng = np.random.default_rng(derive_seed("toy", seed, cond, noise, creg, N, k))
                        cal = _inputs(F, _pairs(F, 250, 125, 125, cond, rng), noise, rng)
                        test = _inputs(F, _pairs(F, 1000, 500, 500, cond, rng), noise, rng)
                        for probe_cond, (nt, nmm, ngg) in (("A", (N, 0, 0)), ("C", (N // 2, N // 4, N // 4))):
                            X, y, _ = _inputs(F, _pairs(F, nt, nmm, ngg, cond, rng), noise, rng)
                            clf = LogisticRegression(C=creg, solver="lbfgs", max_iter=5000, tol=1e-8)
                            clf.fit(X, (y > 0).astype(int))
                            w, b = clf.coef_[0], clf.intercept_[0]
                            zc = F.probe_score(cal[0], w, b)
                            thr = F.threshold_at_fpr(zc[cal[1] < 0], 0.05)
                            zt = F.probe_score(test[0], w, b)
                            pred = F.decide_positive(zt, thr["threshold_kind"], thr["threshold_value"])
                            yt, pt = test[1], test[2]
                            recs.append({
                                "condition": cond, "noise": noise, "C_reg": creg, "N_train_pairs": N, "rep": k,
                                "probe": probe_cond, "w_axis1": w[0], "w_axis2": w[1], "beta": b,
                                "threshold": thr["threshold_value"],
                                "mm_recall": float(pred[(pt == "MM")].mean()),
                                "gg_fpr": float(pred[(pt == "GG")].mean()),
                                "fpr_all": float(pred[yt < 0].mean()),
                                "transition_m_recall": float(pred[(pt == "T") & (yt > 0)].mean())})
    df = pd.DataFrame(recs)
    summ = (df.groupby(["condition", "noise", "C_reg", "N_train_pairs", "probe"])
            [["mm_recall", "gg_fpr", "fpr_all", "transition_m_recall", "w_axis1"]]
            .agg(["mean", "min", "max"]).reset_index())
    summ.columns = ["_".join(c).rstrip("_") for c in summ.columns]
    atomic_write_text(out_dir / "toy_results.csv", df.to_csv(index=False))
    atomic_write_text(out_dir / "toy_summary.csv", summ.to_csv(index=False))
    # TEST-18: expected directions under both designs
    ref = df[(df["noise"] == 0.3) & (df["C_reg"] == 1.0) & (df["N_train_pairs"] == 256)]
    g = ref.groupby(["condition", "probe"])["mm_recall"].mean()
    noiseless_A = df[(df["noise"] == 0.0) & (df["probe"] == "A")]["w_axis1"].abs().max()
    verdict = {"failure_A_mm_recall": g.get(("failure", "A")), "failure_C_mm_recall": g.get(("failure", "C")),
               "success_A_mm_recall": g.get(("success", "A")), "success_C_mm_recall": g.get(("success", "C")),
               "noiseless_A_max_abs_w_axis1": float(noiseless_A),
               "expected_direction": bool(g.get(("failure", "C"), 0) > g.get(("failure", "A"), 1)
                                          and g.get(("success", "A"), 0) > 0.9),
               "label": 'Numerical toy simulation only. No LLM evidence (SRS §15.1)'}
    atomic_write_json(out_dir / "toy_verdict.json", verdict)
    log(f"toy: failure A={verdict['failure_A_mm_recall']:.3f} C={verdict['failure_C_mm_recall']:.3f} | "
        f"success A={verdict['success_A_mm_recall']:.3f} | noiseless |w1|max={noiseless_A:.2e}")
    return df
