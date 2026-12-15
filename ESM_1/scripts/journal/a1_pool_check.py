"""A1-5. Choose the budget solely from pool counts before fitting. A requires N switching pairs. For each fixed fraction ρ require (1−ρ)N switching and ρN/2 of each stable type. Require feasibility across seeds. Stop if even N=64 fails."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--config", default="configs/journal_olmo2.yaml")
ap.add_argument("--out", default=None)
ap.add_argument("--no-prereg", action="store_true")
args = ap.parse_args()
ROOT = Path(args.root).resolve()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from memprobe.config import load_config  # noqa: E402
from memprobe.dataset import load_split  # noqa: E402
from memprobe.formulas import FormulaSet  # noqa: E402
from memprobe.manifest import MemprobeError  # noqa: E402
from memprobe.paths import LMPaths  # noqa: E402
from memprobe.selection import candidate_pools  # noqa: E402
from memprobe_journal import prereg  # noqa: E402
from memprobe_journal.common import RHO_GRID, a1_out, now, rho_name, write_json  # noqa: E402

SCRIPT = Path(__file__).resolve()
cfg = load_config(ROOT / args.config)
if args.no_prereg:
    if cfg.model.source == "huggingface":
        raise MemprobeError('Use --no-prereg only for small-model or simulation checks.')
else:
    prereg.verify(ROOT, "A1", [SCRIPT])
F = FormulaSet(cfg.formulas.overrides)
OUT = Path(args.out) if args.out else a1_out(ROOT, cfg)[0]
target = OUT / "pool_check.json"
if target.exists():
    raise MemprobeError(f'{target} exists. Preserving the N decision record.')


def needs(n: int) -> dict:
    """Required switching, MM and GG counts matching select_condition."""
    c_t = int(round(n * cfg.selection.c_fractions["transition"]))
    c_mm = int(round(n * cfg.selection.c_fractions["MM"]))
    return {"A": (n, 0, 0), "C_0.125": (n - 2 * (n // 16), n // 16, n // 16),
            "C_0.25": (n - 2 * (n // 8), n // 8, n // 8), "C": (c_t, c_mm, n - c_t - c_mm)}


def feasible(counts: dict, n: int) -> dict:
    out = {c: bool(t <= counts["T"] and mm <= counts["MM"] and gg <= counts["GG"]) for c, (t, mm, gg) in needs(n).items()}
    lw = F.balanced_subset_log_weight(np.arange(0, n // 2 + 1), counts["MM"], counts["GG"], counts["T"], n)
    out["B"] = bool(np.isfinite(lw).any())
    return out


counts = {}
for r in cfg.seeds.lm:
    sd = load_split(cfg, LMPaths(cfg, r), "probe_pool", with_activations=False)
    counts[r] = {k: int(len(v)) for k, v in candidate_pools(sd.pairs).items()}
    counts[r]["O_excluded_pairs"] = int((~sd.pairs["mg_only"]).sum())
cands = list(range(512, 0, -64))
table = {n: {r: feasible(counts[r], n) for r in cfg.seeds.lm} for n in cands}
ok = [n for n in cands if all(all(v.values()) for v in table[n].values())]
N = ok[0] if ok else None
grid = None
if N is not None:
    grid = {str(r): {rho_name(rho): bool(N - 2 * round(rho * N / 2) <= counts[r]["T"] and
                                         round(rho * N / 2) <= min(counts[r]["MM"], counts[r]["GG"]))
                     for rho in RHO_GRID} for r in cfg.seeds.lm}
res = {"created": now(), "spec": "§A1-5", "model_key": cfg.model_key(), "configured_n_pairs": cfg.selection.n_pairs,
       "pool_counts": {str(r): v for r, v in counts.items()},
       "requirements_at_512": needs(512),
       "feasibility": {str(n): {str(r): v for r, v in t.items()} for n, t in table.items()},
       "decided_N": N, "algorithm1_grid_feasible_at_N": grid,
       "note": 'Based only on pair counts before probe fitting.'}
write_json(target, res)
prereg.log(ROOT, "A1", "a1_5_pool_check", decided_N=N, pool_counts=res["pool_counts"])
print("pool:", res["pool_counts"])
print("decided N:", N)
if N is None:
    print('Even 64 pairs cannot support every condition. Report A1 as infeasible.')
elif N != cfg.selection.n_pairs:
    print(f'Set selection.n_pairs to {N} in the configuration before running select.')
