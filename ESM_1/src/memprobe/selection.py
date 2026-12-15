"""Draw N switching pairs for A. For B sample uniformly from balanced subsets using weights W(k). For fixed ρ use equal MM and GG quotas. Enforce availability without replacement."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .formulas import FormulaSet
from .labels import TRANSITION
from .manifest import InsufficientPoolError, derive_seed


def candidate_pools(pairs: pd.DataFrame) -> dict[str, pd.DataFrame]:
    c = pairs[pairs["mg_only"]].sort_values("pair_id")
    return {"T": c[c["pair_type"].isin(TRANSITION)], "MM": c[c["pair_type"] == "MM"],
            "GG": c[c["pair_type"] == "GG"]}


def _take(df: pd.DataFrame, n: int, rng: np.random.Generator, what: str) -> pd.DataFrame:
    if n > len(df):
        raise InsufficientPoolError(f'INSUFFICIENT_POOL: {what} requires {n} candidates but only {len(df)} are available. '
                                    'Return to development to adjust candidate counts or the task. Keep N fixed without replacement or test borrowing.')
    idx = rng.choice(len(df), size=n, replace=False)
    return df.iloc[np.sort(idx)]


def sample_b_k(n_mm: int, n_gg: int, n_t: int, n_pairs: int, rng: np.random.Generator,
               F: FormulaSet) -> tuple[int, np.ndarray]:
    ks = np.arange(0, n_pairs // 2 + 1)
    lw = F.balanced_subset_log_weight(ks, n_mm, n_gg, n_t, n_pairs)
    finite = np.isfinite(lw)
    if not finite.any():
        raise InsufficientPoolError(f'INSUFFICIENT_POOL: no feasible k for B (nMM={n_mm}, nGG={n_gg}, '
                                    f"nT={n_t}, N={n_pairs}).")
    p = np.zeros_like(lw)
    p[finite] = np.exp(lw[finite] - np.logaddexp.reduce(lw[finite]))
    k = int(rng.choice(ks, p=p))
    return k, p


def select_condition(condition: str, pools: dict[str, pd.DataFrame], n_pairs: int, rng: np.random.Generator,
                     F: FormulaSet, c_fractions: dict[str, float]) -> tuple[pd.DataFrame, dict]:
    info: dict = {}
    if condition == "A":
        parts = [_take(pools["T"], n_pairs, rng, 'A switching')]
    elif condition in ("C", "C_0.125", "C_0.25"):
        if condition == "C":
            n_t = int(round(n_pairs * c_fractions["transition"]))
            n_mm = int(round(n_pairs * c_fractions["MM"]))
            n_gg = n_pairs - n_t - n_mm
        else:
            if n_pairs % 16:
                raise ValueError(f'{condition}: N must be divisible by 16')
            n_mm = n_pairs // (16 if condition == "C_0.125" else 8)
            n_gg = n_mm
            n_t = n_pairs - n_mm - n_gg
        parts = [_take(pools["T"], n_t, rng, f'{condition} switching'),
                 _take(pools["MM"], n_mm, rng, f"{condition} MM"),
                 _take(pools["GG"], n_gg, rng, f"{condition} GG")]
        info = {"retained_fraction": (n_mm + n_gg) / n_pairs}
    elif condition == "B":
        k, p = sample_b_k(len(pools["MM"]), len(pools["GG"]), len(pools["T"]), n_pairs, rng, F)
        info = {"k": k, "expected_retained_fraction": float(np.sum(np.arange(len(p)) * 2 * p) / n_pairs)}
        parts = [_take(pools["T"], n_pairs - 2 * k, rng, 'B switching'), _take(pools["MM"], k, rng, "B MM"),
                 _take(pools["GG"], k, rng, "B GG")]
    elif condition.startswith("R"):
        frac = int(condition[1:]) / 100.0
        n_mm = int(round(n_pairs * frac / 2))
        parts = [_take(pools["T"], n_pairs - 2 * n_mm, rng, f'{condition} switching'),
                 _take(pools["MM"], n_mm, rng, f"{condition} MM"), _take(pools["GG"], n_mm, rng, f"{condition} GG")]
        info = {"retained_fraction": 2 * n_mm / n_pairs}
    else:
        raise ValueError(condition)
    sel = pd.concat(parts).sort_values("pair_id").reset_index(drop=True)
    assert not sel["pair_id"].duplicated().any()
    assert len(sel) == n_pairs
    n_m = int(sum((sel["label0"] == "M").astype(int) + (sel["label1"] == "M").astype(int)))
    assert n_m == n_pairs, f'M/G imbalance: M inputs {n_m} / {2 * n_pairs}'
    info.update({"n_pairs": n_pairs, "n_inputs": 2 * n_pairs, "n_M_inputs": n_m,
                 "type_counts": sel["pair_type"].value_counts().to_dict()})
    return sel, info


def one_twin_per_origin(pairs: pd.DataFrame, seed: int) -> pd.DataFrame:
    """When presence twins are disallowed, keep one candidate per origin without consulting labels."""
    rng = np.random.default_rng(seed)
    keep = []
    for _, g in pairs.sort_values("pair_id").groupby("origin_id", sort=True):
        keep.append(g.iloc[int(rng.integers(len(g)))])
    return pd.DataFrame(keep).reset_index(drop=True)


def select_all(pairs: pd.DataFrame, conditions: list[str], n_pairs: int, lm_seed: int, selection_seed: int,
               F: FormulaSet, c_fractions: dict[str, float], allow_twins: bool = True) -> tuple[pd.DataFrame, dict]:
    if not allow_twins:
        pairs = one_twin_per_origin(pairs, derive_seed("twin", lm_seed, selection_seed))
    pools = candidate_pools(pairs)
    n_total = len(pairs)
    audit = {"pool_counts": {k: len(v) for k, v in pools.items()}, "n_pairs_total": n_total,
             "o_excluded_pairs": int((~pairs["mg_only"]).sum()),
             "o_excluded_fraction": float((~pairs["mg_only"]).mean()) if n_total else None, "conditions": {}}
    out = []
    for cond in conditions:
        rng = np.random.default_rng(derive_seed("selection", lm_seed, selection_seed, cond))
        sel, info = select_condition(cond, pools, n_pairs, rng, F, c_fractions)
        sel = sel.assign(condition=cond, lm_seed=lm_seed, selection_seed=selection_seed)
        out.append(sel)
        audit["conditions"][cond] = info
    manifest = pd.concat(out).reset_index(drop=True)
    # Disclose permitted overlap across conditions.
    sets = {c: set(manifest.loc[manifest["condition"] == c, "pair_id"]) for c in conditions}
    audit["overlap"] = {f"{a}&{b}": len(sets[a] & sets[b]) for i, a in enumerate(conditions)
                        for b in conditions[i + 1:]}
    # Count jointly sampled presence twins within condition.
    audit["presence_twins_within_condition"] = {
        c: int(manifest[manifest["condition"] == c].groupby("origin_id").size().gt(1).sum()) for c in conditions}
    return manifest, audit


def distribution_audit(manifest: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Audit name, color, fact count and presence distributions without retrospective matching."""
    r0 = rows[rows["variant_id"] == 0].set_index("pair_id")
    recs = []
    for cond, g in manifest.groupby("condition"):
        sub = r0.loc[g["pair_id"]]
        for col in ("target_name", "memorized_answer", "context_answer", "num_facts", "presence_condition"):
            vc = sub[col].astype(str).value_counts(normalize=True)
            for val, frac in vc.items():
                recs.append({"condition": cond, "feature": col, "value": val, "fraction": float(frac)})
    return pd.DataFrame(recs)
