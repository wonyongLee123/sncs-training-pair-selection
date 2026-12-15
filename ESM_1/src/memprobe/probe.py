"""Fit L2 logistic probes with training-only standardization, select C on tuning data and serialize fitted parameters."""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier

from .config import ProbeConfig
from .formulas import FormulaSet
from .manifest import MemprobeError, atomic_save_npz, atomic_write_json, dumps_strict


class ProbeFitError(MemprobeError):
    pass


@dataclass
class FittedProbe:
    kind: str
    mu: np.ndarray
    scale: np.ndarray
    w: np.ndarray | None = None
    beta: float | None = None
    c_reg: float | None = None
    mlp_coefs: list[np.ndarray] = field(default_factory=list)
    mlp_intercepts: list[np.ndarray] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def score(self, X: np.ndarray, F: FormulaSet) -> np.ndarray:
        """Return the logit z, with positive values favoring M."""
        Xs = F.standardize(X, self.mu, self.scale)
        if self.kind == "mlp":
            a = Xs
            for i, (W, b) in enumerate(zip(self.mlp_coefs, self.mlp_intercepts)):
                a = a @ W + b
                if i < len(self.mlp_coefs) - 1:
                    a = np.maximum(a, 0.0)  # relu
            return a[:, 0]
        return F.probe_score(Xs, self.w, self.beta)

    def save(self, directory: Path) -> None:
        arrays: dict[str, np.ndarray] = {"mu": self.mu, "scale": self.scale}
        if self.w is not None:
            arrays["w"] = self.w
            arrays["beta"] = np.array([self.beta])
        for i, (W, b) in enumerate(zip(self.mlp_coefs, self.mlp_intercepts)):
            arrays[f"mlp_W{i}"] = W
            arrays[f"mlp_b{i}"] = b
        atomic_save_npz(directory / "probe_coefficients.npz", **arrays)
        atomic_write_json(directory / "probe_metadata.json",
                          {"kind": self.kind, "c_reg": self.c_reg, "n_mlp_layers": len(self.mlp_coefs), **self.meta})

    @staticmethod
    def load(directory: Path) -> "FittedProbe":
        meta = json.loads((directory / "probe_metadata.json").read_text(encoding="utf-8"))
        with np.load(directory / "probe_coefficients.npz", allow_pickle=False) as z:
            arr = {k: z[k] for k in z.files}
        n = meta.pop("n_mlp_layers", 0)
        kind = meta.pop("kind")
        c_reg = meta.pop("c_reg")
        return FittedProbe(kind=kind, mu=arr["mu"], scale=arr["scale"], w=arr.get("w"),
                           beta=float(arr["beta"][0]) if "beta" in arr else None, c_reg=c_reg,
                           mlp_coefs=[arr[f"mlp_W{i}"] for i in range(n)],
                           mlp_intercepts=[arr[f"mlp_b{i}"] for i in range(n)], meta=meta)


# ----------------------------------------------------------------------------- fitting
def _fit_sklearn(Xs: np.ndarray, y: np.ndarray, C: float, pc: ProbeConfig) -> tuple[np.ndarray, float, dict]:
    info: dict[str, Any] = {"retried": False}
    for attempt, max_iter in enumerate((pc.max_iter, pc.retry_max_iter)):
        clf = LogisticRegression(C=C, solver=pc.solver, max_iter=max_iter, tol=pc.tol, fit_intercept=True,
                                 class_weight=None)
        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always", ConvergenceWarning)
            clf.fit(Xs, y)
        conv = not any(issubclass(w.category, ConvergenceWarning) for w in wlist)
        if list(clf.classes_) != [0, 1]:
            raise ProbeFitError(f'classes_={clf.classes_} must be [0,1] for positive M logits')
        info.update({"n_iter": int(np.max(clf.n_iter_)), "max_iter": max_iter, "converged": conv})
        if conv:
            return clf.coef_[0].astype(np.float64), float(clf.intercept_[0]), info
        info["retried"] = True
    raise ProbeFitError(f'C={C}: failed to converge after retry with max_iter={pc.retry_max_iter}. Record failed fit (SRS §12.2)')


def _fit_formula(Xs: np.ndarray, y: np.ndarray, C: float, pc: ProbeConfig, F: FormulaSet
                 ) -> tuple[np.ndarray, float, dict]:
    ys = 2.0 * y - 1.0
    D = Xs.shape[1]

    def fun(theta):
        w, b = theta[:D], theta[D]
        z = F.probe_score(Xs, w, b)
        J = F.objective(F.logistic_loss(ys, z), w, C)
        gz = F.logistic_loss_grad_z(ys, z)
        g = np.concatenate([Xs.T @ gz + F.regularization_grad(w, C), [gz.sum()]])
        return J, g

    for max_iter in (pc.max_iter, pc.retry_max_iter):
        res = minimize(fun, np.zeros(D + 1), jac=True, method="L-BFGS-B",
                       options={"maxiter": max_iter, "gtol": pc.tol})
        if res.success:
            return res.x[:D], float(res.x[D]), {"n_iter": int(res.nit), "converged": True,
                                                "retried": max_iter != pc.max_iter}
    raise ProbeFitError(f'C={C}: formula objective failed to converge ({res.message})')


def fit_linear(X_train: np.ndarray, y_train: np.ndarray, C: float, pc: ProbeConfig, F: FormulaSet,
               scaler: dict | None = None, kind: str | None = None) -> FittedProbe:
    if len(np.unique(y_train)) != 2:
        raise ProbeFitError('Only one training class')
    sc = scaler or F.fit_scaler(X_train)
    Xs = F.standardize(X_train, sc["mu"], sc["scale"])
    k = kind or pc.type
    if k in ("logistic_l2", "surface_logistic"):
        w, b, info = _fit_sklearn(Xs, y_train, C, pc)
    elif k == "logistic_formula":
        w, b, info = _fit_formula(Xs, y_train, C, pc, F)
    else:
        raise ValueError(k)
    return FittedProbe(kind=k, mu=sc["mu"], scale=sc["scale"], w=w, beta=b, c_reg=C, meta={"fit": info})


def fit_mlp(X_train: np.ndarray, y_train: np.ndarray, alpha: float, params: dict, seed: int,
            F: FormulaSet) -> FittedProbe:
    sc = F.fit_scaler(X_train)
    Xs = F.standardize(X_train, sc["mu"], sc["scale"])
    clf = MLPClassifier(hidden_layer_sizes=tuple(params.get("hidden_layer_sizes", [64])), alpha=alpha,
                        max_iter=int(params.get("max_iter", 2000)), random_state=seed, activation="relu")
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(Xs, y_train)
    conv = not any(issubclass(w.category, ConvergenceWarning) for w in wlist)
    if list(clf.classes_) != [0, 1]:
        raise ProbeFitError('Invalid MLP classes_ order')
    return FittedProbe(kind="mlp", mu=sc["mu"], scale=sc["scale"], c_reg=None,
                       mlp_coefs=[c.astype(np.float64) for c in clf.coefs_],
                       mlp_intercepts=[b.astype(np.float64) for b in clf.intercepts_],
                       meta={"fit": {"converged": conv, "n_iter": int(clf.n_iter_), "alpha": alpha}})


def auroc_or_none(is_pos: np.ndarray, score: np.ndarray) -> float | None:
    if len(np.unique(is_pos)) != 2:
        return None
    return float(roc_auc_score(is_pos.astype(int), score))


def tune_and_fit(X_train: np.ndarray, y_train: np.ndarray, X_tune: np.ndarray, tune_is_m: np.ndarray,
                 pc: ProbeConfig, F: FormulaSet, grid: list[float] | None = None, kind: str | None = None,
                 scaler: dict | None = None) -> tuple[FittedProbe, list[dict]]:
    """Maximize tuning M vs G+O AUROC. Prefer smaller C within 1e−8."""
    if len(np.unique(tune_is_m)) != 2:
        raise ProbeFitError('Tuning split lacks positives or negatives (SRS §12.2)')
    table = []
    fitted: dict[float, FittedProbe] = {}
    for C in sorted(grid or pc.c_grid):
        try:
            p = fit_linear(X_train, y_train, C, pc, F, scaler=scaler, kind=kind)
        except ProbeFitError as e:
            table.append({"C": C, "tune_auroc": None, "error": str(e)})
            continue
        au = auroc_or_none(tune_is_m, p.score(X_tune, F))
        table.append({"C": C, "tune_auroc": au, "converged": p.meta["fit"]["converged"],
                      "retried": p.meta["fit"].get("retried", False), "n_iter": p.meta["fit"]["n_iter"]})
        fitted[C] = p
    ok = [r for r in table if r["tune_auroc"] is not None]
    if not ok:
        raise ProbeFitError(f'All C fits failed: {table}')
    best = max(r["tune_auroc"] for r in ok)
    chosen = min(r["C"] for r in ok if best - r["tune_auroc"] <= pc.tie_tolerance)
    probe = fitted[chosen]
    probe.meta["tuning"] = table
    probe.meta["chosen_C"] = chosen
    return probe, table


# ----------------------------------------------------------------------------- surface features
class SurfaceEncoder:
    """Build categories on training data only and map unseen values to __unseen__."""

    def __init__(self) -> None:
        self.cats: dict[str, list[str]] = {}
        self.nums: list[str] = []

    def fit(self, feats: list[dict]) -> "SurfaceEncoder":
        keys = sorted({k for f in feats for k in f})
        self.nums = [k for k in keys if k.startswith("num:")]
        self.cats = {k: sorted({str(f.get(k)) for f in feats}) for k in keys if k.startswith("cat:")}
        return self

    def transform(self, feats: list[dict]) -> tuple[np.ndarray, float]:
        cols = []
        unseen = 0
        total = 0
        for f in feats:
            row = [float(f.get(k, 0.0)) for k in self.nums]
            for k, vals in self.cats.items():
                v = str(f.get(k))
                onehot = [1.0 if v == c else 0.0 for c in vals]
                is_unseen = v not in vals
                unseen += is_unseen
                total += 1
                row.extend(onehot + [1.0 if is_unseen else 0.0])
            cols.append(row)
        return np.asarray(cols, dtype=np.float64), (unseen / total if total else 0.0)

    def to_json(self) -> str:
        return dumps_strict({"nums": self.nums, "cats": self.cats})
