"""Shared A1–A4 sample reconstruction, score metrics, bootstrap observations and reporting. Preserve original draws for registered conditions."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from memprobe.bootstrap import ProbeObs
from memprobe.labels import y_binary
from memprobe.manifest import MemprobeError, derive_seed
from memprobe.metrics import probe_metrics
from memprobe.score_pairs import pair_scores
from memprobe.selection import _take, candidate_pools

PRIMARY_CONDITIONS = ["A", "C_0.125", "C_0.25", "C", "B"]
FROZEN_RHO = {0.0: "A", 0.125: "C_0.125", 0.25: "C_0.25", 0.5: "C"}
RHO_GRID = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]  # §A2-1: exclude the post hoc 0.82 value.
INPUT_COLS = ["row_uid", "pair_id", "group_id", "variant_id", "behavior_label", "presence_condition"]


A1_RUNS = {  # run_name maps to report directory and role. OLMo is confirmatory and 410M secondary (decisions 1 and 7).
    "journal_olmo2_v1": ("A1_olmo", "independent_replication"),
    "journal_pythia410m_v1": ("A1b_pythia410m", "size_axis_secondary"),
}


def a1_out(root: Path, cfg) -> tuple[Path, str]:
    name, role = A1_RUNS.get(cfg.run_name, (cfg.run_name, "unregistered"))
    return Path(root) / "reports" / name, role


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rho_name(rho: float) -> str:
    return f"rho_{rho:.3f}"


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=_default), encoding="utf-8")


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        f = float(o)
        return f if np.isfinite(f) else None
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return o.as_posix()
    raise TypeError(type(o))


# ----------------------------------------------------------------------------- training samples
def load_frozen_selection(sel_root: Path, lm_seed: int, sample_seed: int, cond: str) -> pd.DataFrame:
    p = sel_root / f"seed_{lm_seed}" / f"sel_{sample_seed}" / "selection" / cond / "selection.parquet"
    if not p.exists():
        raise MemprobeError(f'Missing selection: {p}')
    return pd.read_parquet(p)


def draw_rho(pools: dict, n_pairs: int, rho: float, lm_seed: int, sample_seed: int) -> pd.DataFrame:
    """Draw without replacement as in the exploratory sweep. Raise InsufficientPoolError without resampling or shrinking N."""
    cn = rho_name(rho)
    n = round(rho * n_pairs / 2)
    rng = np.random.default_rng(derive_seed("selection", lm_seed, sample_seed, cn))
    return pd.concat([_take(pools["T"], n_pairs - 2 * n, rng, f"{cn} switching"),
                      _take(pools["MM"], n, rng, f"{cn} MM"),
                      _take(pools["GG"], n, rng, f"{cn} GG")]).sort_values("pair_id")


def selection_for(key: str | float, pool_pairs: pd.DataFrame, sel_root: Path, n_pairs: int, lm_seed: int,
                  sample_seed: int) -> pd.DataFrame:
    """Use a condition key (A, B, C_0.125, C_0.25, C) or a numerical ρ."""
    if isinstance(key, str):
        return load_frozen_selection(sel_root, lm_seed, sample_seed, key)
    if key in FROZEN_RHO:
        return load_frozen_selection(sel_root, lm_seed, sample_seed, FROZEN_RHO[key])
    return draw_rho(candidate_pools(pool_pairs), n_pairs, key, lm_seed, sample_seed)


def rho_feasible(pool_pairs: pd.DataFrame, n_pairs: int, rho: float) -> bool:
    c = {k: len(v) for k, v in candidate_pools(pool_pairs).items()}
    n = round(rho * n_pairs / 2)
    return n_pairs - 2 * n <= c["T"] and n <= min(c["MM"], c["GG"])


def train_xy(pool, sel: pd.DataFrame, n_pairs: int):
    idx = np.nonzero(pool.rows["pair_id"].isin(set(sel["pair_id"])).to_numpy())[0]
    labs = pool.rows["behavior_label"].to_numpy()[idx]
    if np.any(labs == "O"):
        raise MemprobeError('O in training sample')
    y = np.array([y_binary(x) for x in labs])
    if len(y) != 2 * n_pairs or int(y.sum()) != n_pairs:
        raise MemprobeError(f'Training imbalance: inputs={len(y)}, M={int(y.sum())}, N={n_pairs}')
    return idx, pool.X[idx], y


def type_counts(sel: pd.DataFrame, n_pairs: int) -> dict:
    tc = sel["pair_type"].value_counts()
    n_mm, n_gg = int(tc.get("MM", 0)), int(tc.get("GG", 0))
    return {"n_MM": n_mm, "n_GG": n_gg, "n_S": int(tc.get("MG", 0) + tc.get("GM", 0)),
            "rho_actual": (n_mm + n_gg) / n_pairs}


# ----------------------------------------------------------------------------- scoring
def score_inputs(rows: pd.DataFrame, pairs: pd.DataFrame, z: np.ndarray, thr: dict, F):
    """Apply the main evaluation functions to z and threshold to obtain input and pair tables and metrics."""
    inp = rows[INPUT_COLS].copy()
    ptype = pairs.set_index("pair_id")["pair_type"]
    inp["pair_type"] = ptype.loc[inp["pair_id"]].to_numpy()
    inp["z"] = z
    inp["p"] = F.probability(z)
    inp["predicted_M"] = F.decide_positive(z, thr["threshold_kind"], thr["threshold_value"])
    ps = pair_scores(inp, pairs, thr, F, thr.get("negative_score_sd"))
    vals, _ = probe_metrics(inp, ps, F)
    return inp, ps, vals


def to_obs(inp: pd.DataFrame, ps: pd.DataFrame, gpos: dict) -> ProbeObs:
    return ProbeObs(pair_gidx=ps["group_id"].map(gpos).to_numpy(), pair_type=ps["pair_type"].to_numpy(),
                    det0=ps["det0"].to_numpy(bool), det1=ps["det1"].to_numpy(bool),
                    a=ps["a"].to_numpy(float), a_minus_t_over_s=ps["a_minus_t_over_s"].to_numpy(float),
                    inp_gidx=inp["group_id"].map(gpos).to_numpy(), inp_label=inp["behavior_label"].to_numpy(),
                    inp_pred=inp["predicted_M"].to_numpy(bool))


def recall_on(pred: np.ndarray, mask: np.ndarray) -> float | None:
    return float(pred[mask].mean()) if mask.any() else None


# ----------------------------------------------------------------------------- bootstrap table helpers
def ci_entry(boot: pd.DataFrame, stat: str, contrast: str, scale: float = 100.0) -> dict | None:
    m = boot[(boot["stat"] == stat) & (boot["contrast"] == contrast)]
    if m.empty:
        return None
    x = m.iloc[0]

    def f(v):
        return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(scale * float(v), 4)

    return {"estimate": f(x["estimate"]), "ci": [f(x["ci_low"]), f(x["ci_high"])], "ci_status": x["ci_status"],
            "ci_level": float(x["ci_level"])}


def upper_below(e: dict | None, bound: float) -> bool:
    return bool(e and e["ci_status"] == "ok" and e["ci"][1] is not None and e["ci"][1] < bound)


def lower_above(e: dict | None, bound: float) -> bool:
    return bool(e and e["ci_status"] == "ok" and e["ci"][0] is not None and e["ci"][0] > bound)


def upper_at_most(e: dict | None, bound: float) -> bool:
    return bool(e and e["ci_status"] == "ok" and e["ci"][1] is not None and e["ci"][1] <= bound)


def within(e: dict | None, lo: float, hi: float) -> bool:
    """Require strict containment in (lo,hi), excluding equality at either endpoint."""
    return bool(e and e["ci_status"] == "ok" and None not in e["ci"] and lo < e["ci"][0] and e["ci"][1] < hi)
