"""Track run manifests, logs and artifacts under runs/<run_name>/<model_key>/<lm_tag>/."""
from __future__ import annotations

from pathlib import Path

from .config import Config, dump_effective
from .formulas import FormulaSet
from .formulas.recorder import FormulaRecorder
from .manifest import (EventLog, MemprobeError, StageTracker, atomic_write_json, atomic_write_text, environment_brief,
                       git_info, now_iso, package_source_hash, read_json, sha256_file)
from .paths import LMPaths, docs_dir, run_dir


class RunContext:
    def __init__(self, cfg: Config, echo: bool = True):
        self.cfg = cfg
        self.lp0 = LMPaths(cfg, cfg.seeds.lm[0])
        self.lm_tag = self.lp0.lm_tag
        self.dir = run_dir(cfg, self.lm_tag)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log = EventLog(self.dir / "events.jsonl", echo=echo)
        self.tracker = StageTracker(self.dir / "stage_status.json", self.log)
        self.F = FormulaSet(cfg.formulas.overrides)
        self._init_manifest()
        self.recorder = FormulaRecorder(self.dir / "formula_results", self.F, cfg.formulas.record_results)

    def lp(self, lm_seed: int) -> LMPaths:
        return LMPaths(self.cfg, lm_seed)

    def _init_manifest(self) -> None:
        mpath = self.dir / "run_manifest.json"
        h = self.cfg.config_hash()
        if mpath.exists():
            old = read_json(mpath)
            if old["config_sha256"] != h:
                raise MemprobeError(
                    f"Run {self.cfg.run_name} ({self.dir}) already exists under config_sha256={old['config_sha256'][:12]}. "
                    f'Current configuration hash {h[:12]}. Change run_name to preserve results. '
                    '(Formula overrides also change the hash.)')
            return
        self._note_model_switch()
        atomic_write_json(mpath, {
            "run_name": self.cfg.run_name, "phase": self.cfg.phase, "model_profile": self.cfg.active_model,
            "model_key": self.cfg.model_key(), "lm_tag": self.lm_tag, "config_sha256": h,
            "data_key": self.cfg.data_key(), "created": now_iso(), "git": git_info(Path(__file__).resolve().parents[2]),
            "package_source_sha256": package_source_hash(), "environment": environment_brief(),
            "formulas_overridden": self.F.is_overridden(),
            "simulated": self.cfg.model.source == "simulated",
            "exploratory": self.cfg.phase != "confirmatory"})
        atomic_write_text(self.dir / "effective_config.yaml", dump_effective(self.cfg))
        env = self.cfg.root / "env" / "environment_report.json"
        if env.exists():
            atomic_write_text(self.dir / "environment_report.json", env.read_text(encoding="utf-8"))

    def _note_model_switch(self) -> None:
        """Log profile changes under one run name in docs/change_log.jsonl."""
        base = self.cfg.root / self.cfg.run_root / self.cfg.run_name
        others = [p.name for p in base.iterdir() if p.is_dir() and p.name != self.cfg.model_key()] \
            if base.exists() else []
        if others:
            log = EventLog(docs_dir(self.cfg) / "change_log.jsonl", echo=False)
            log.log("model_switch", run_name=self.cfg.run_name, new_model_key=self.cfg.model_key(),
                    existing_model_keys=others,
                    note='Keep results separate by model_key when switching models')
            self.log.log("model_switch_recorded", level="WARN", existing=others)

    def record_inputs(self, name: str, paths: list[Path]) -> None:
        p = self.dir / "input_hashes.json"
        cur = read_json(p) if p.exists() else {}
        cur[name] = {str(x): sha256_file(x) for x in paths if Path(x).exists()}
        atomic_write_json(p, cur)

    def add_failure(self, stage: str, what: str, reason: str) -> None:
        p = self.dir / "failures.json"
        cur = read_json(p) if p.exists() else []
        cur.append({"ts": now_iso(), "stage": stage, "what": what, "reason": reason})
        atomic_write_json(p, cur)
        self.log.log("failure_recorded", level="WARN", stage=stage, what=what, reason=reason)

    def probe_dir(self, lm_seed: int, sel_seed: int, family: str, cond: str) -> Path:
        return self.dir / f"seed_{lm_seed}" / f"sel_{sel_seed}" / family / cond

    def sel_dir(self, lm_seed: int, sel_seed: int) -> Path:
        return self.dir / f"seed_{lm_seed}" / f"sel_{sel_seed}"
