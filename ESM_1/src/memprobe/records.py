"""Use open_run to inspect experiment artifacts, metrics, claims, formulas and fitted probes."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import Config, load_config
from .manifest import MemprobeError, read_json, read_jsonl
from .paths import LMPaths, report_dir, run_dir


class RunRecords:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.lm_tag = LMPaths(cfg, cfg.seeds.lm[0]).lm_tag
        self.dir = run_dir(cfg, self.lm_tag)
        if not self.dir.exists():
            raise MemprobeError(f'Missing run directory: {self.dir}')

    # Defaults
    def manifest(self) -> dict:
        return read_json(self.dir / "run_manifest.json")

    def status(self) -> pd.DataFrame:
        p = self.dir / "stage_status.json"
        if not p.exists():
            return pd.DataFrame()
        st = read_json(p)
        return pd.DataFrame([{"stage": k, **v} for k, v in st.items()])

    def events(self, tail: int | None = 50, level: str | None = None) -> pd.DataFrame:
        df = pd.DataFrame(read_jsonl(self.dir / "events.jsonl"))
        if level:
            df = df[df["level"] == level]
        return df.tail(tail) if tail else df

    def failures(self) -> list:
        p = self.dir / "failures.json"
        return read_json(p) if p.exists() else []

    # Evaluation results
    def eval_dirs(self) -> list[Path]:
        return sorted(p for p in self.dir.glob("eval_*/*") if p.is_dir())

    def _eval(self, split: str | None, family: str) -> Path:
        cands = [p for p in self.eval_dirs() if p.name == family and (split is None or p.parent.name == f"eval_{split}")]
        if not cands:
            raise MemprobeError(f'Missing evaluation (split={split}, family={family}). Available: '
                                f"{[f'{p.parent.name}/{p.name}' for p in self.eval_dirs()]}")
        return cands[0]

    def metrics(self, split: str | None = None, family: str = "activation") -> pd.DataFrame:
        return pd.read_parquet(self._eval(split, family) / "metrics_table.parquet")

    def bootstrap(self, split: str | None = None, family: str = "activation") -> pd.DataFrame:
        return pd.read_parquet(self._eval(split, family) / "bootstrap.parquet")

    def claims(self, split: str | None = None) -> dict:
        return read_json(self._eval(split, "activation") / "claims.json")

    def predictions(self, split: str | None = None, family: str = "activation") -> pd.DataFrame:
        return pd.read_parquet(self._eval(split, family) / "predictions.parquet")

    def pair_scores(self, split: str | None = None, family: str = "activation") -> pd.DataFrame:
        return pd.read_parquet(self._eval(split, family) / "pair_scores.parquet")

    # Formula results
    def formula_tables(self) -> pd.DataFrame:
        p = self.dir / "formula_results" / "index.json"
        if not p.exists():
            return pd.DataFrame()
        idx = read_json(p)
        return pd.DataFrame([{"table": k, **{kk: vv for kk, vv in v.items() if kk != "columns"}}
                             for k, v in idx.items()])

    def formula(self, table: str) -> pd.DataFrame:
        return pd.read_parquet(self.dir / "formula_results" / f"{table}.parquet")

    def formula_manifest(self) -> pd.DataFrame:
        return pd.DataFrame(read_json(self.dir / "formula_results" / "formula_manifest.json")["formulas"])

    # Probes
    def probe(self, lm_seed: int, selection_seed: int, condition: str, family: str = "activation") -> dict:
        from .probe import FittedProbe
        d = self.dir / f"seed_{lm_seed}" / f"sel_{selection_seed}" / family / condition
        out = {"probe": FittedProbe.load(d), "tuning": read_json(d / "tuning.json")}
        if (d / "thresholds.json").exists():
            out["threshold"] = read_json(d / "thresholds.json")
        return out

    def selection(self, lm_seed: int, selection_seed: int) -> pd.DataFrame:
        return pd.read_parquet(self.dir / f"seed_{lm_seed}" / f"sel_{selection_seed}" / "selection_manifest.parquet")

    def report_dir(self) -> Path:
        return report_dir(self.cfg, self.lm_tag)

    # LM outputs
    def labels(self, lm_seed: int, split: str) -> pd.DataFrame:
        if split == "probe_test" and self.cfg.phase != "confirmatory":
            raise MemprobeError('Exploration cannot access sealed probe_test labels.')
        return pd.DataFrame(read_jsonl(LMPaths(self.cfg, lm_seed).labels(split)))

    def files(self) -> pd.DataFrame:
        recs = [{"path": str(p.relative_to(self.dir)), "bytes": p.stat().st_size}
                for p in sorted(self.dir.rglob("*")) if p.is_file()]
        return pd.DataFrame(recs)


def open_run(config_path: str | Path, model: str | None = None, workspace: str | None = None) -> RunRecords:
    cfg = load_config(config_path, model=model, overrides={"workspace": workspace} if workspace else None,
                      allow_unfrozen=True)
    return RunRecords(cfg)
