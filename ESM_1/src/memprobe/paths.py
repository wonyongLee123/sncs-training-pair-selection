"""Centralize artifact paths under the workspace (SRS §16.1)."""
from __future__ import annotations

from pathlib import Path

from .config import Config
from .manifest import MemprobeError


def fmt_ratio(r: float) -> str:
    return f"{r:g}"


class LMPaths:
    def __init__(self, cfg: Config, lm_seed: int, ratio: float | None = None, epoch: int | None = None):
        self.cfg = cfg
        self.seed = int(lm_seed)
        self.ratio = ratio if ratio is not None else cfg.training.selected_memory_target_ratio
        self.epoch = epoch if epoch is not None else cfg.training.selected_epoch
        self.model_key = cfg.model_key()
        root = cfg.root
        self.root = root
        if self.ratio is not None:
            self.adapter_root = (root / "artifacts" / "adapters" / self.model_key / f"ratio_{fmt_ratio(self.ratio)}"
                                 / f"seed_{self.seed}")
        else:
            self.adapter_root = None

    def require_setting(self) -> None:
        if self.ratio is None or self.epoch is None:
            raise MemprobeError('Missing M-target ratio or epoch. Set '
                                'training.selected_memory_target_ratio and selected_epoch or '
                                'pass --m-ratio and --epoch from select-lm-setting.')

    @property
    def lm_tag(self) -> str:
        self.require_setting()
        return f"r{fmt_ratio(self.ratio)}_e{self.epoch}"

    def adapter(self, epoch: int | None = None) -> Path:
        self.require_setting()
        return self.adapter_root / f"epoch_{epoch if epoch is not None else self.epoch}"

    @property
    def train_state(self) -> Path:
        self.require_setting()
        return self.adapter_root / "train_state"

    def labels(self, split: str) -> Path:
        return self.root / "data" / "labels" / self.model_key / self.lm_tag / f"seed_{self.seed}" / f"{split}.jsonl"

    def act_dir(self, split: str, layer_tag: str) -> Path:
        return (self.root / "artifacts" / "activations" / self.model_key / self.lm_tag / f"seed_{self.seed}" / split
                / layer_tag)

    def collect_work(self, split: str) -> Path:
        return (self.root / "artifacts" / "activations" / self.model_key / self.lm_tag / f"seed_{self.seed}" / split
                / "_work")


def run_dir(cfg: Config, lm_tag: str) -> Path:
    return cfg.root / cfg.run_root / cfg.run_name / cfg.model_key() / lm_tag


def report_dir(cfg: Config, lm_tag: str) -> Path:
    return cfg.root / "reports" / cfg.run_name / cfg.model_key() / lm_tag


def docs_dir(cfg: Config) -> Path:
    return cfg.root / "docs"


def layer_tag(layer_index: int, stage: str) -> str:
    return f"L{layer_index}_{'pre' if stage == 'block_output_pre_final_norm' else 'post'}"
