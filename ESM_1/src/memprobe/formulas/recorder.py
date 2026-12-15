"""Store the formula manifest, identifiers, override flags, implementation hashes and numerical results under formula_results/ for each run."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..manifest import atomic_write_json, atomic_write_parquet, atomic_write_text, now_iso, read_json
from .registry import FormulaSet


class FormulaRecorder:
    def __init__(self, directory: Path, F: FormulaSet, enabled: bool = True):
        self.dir = Path(directory)
        self.F = F
        self.enabled = enabled
        if enabled:
            self.dir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(self.dir / "formula_manifest.json", {"saved": now_iso(), "formulas": F.manifest()})

    def save(self, table: str, df: pd.DataFrame, formulas_used: list[str], note: str = "") -> Path | None:
        if not self.enabled:
            return None
        unknown = [f for f in formulas_used if f not in self.F.specs]
        if unknown:
            raise ValueError(f'Unregistered formulas: {unknown}')
        path = self.dir / f"{table}.parquet"
        atomic_write_parquet(path, df)
        atomic_write_text(self.dir / f"{table}.csv", df.to_csv(index=False))
        idx_path = self.dir / "index.json"
        idx = read_json(idx_path) if idx_path.exists() else {}
        idx[table] = {"rows": int(len(df)), "columns": list(map(str, df.columns)), "formulas": formulas_used,
                      "formula_origins": {f: self.F.specs[f].origin for f in formulas_used},
                      "saved": now_iso(), "note": note}
        atomic_write_json(idx_path, idx)
        return path
