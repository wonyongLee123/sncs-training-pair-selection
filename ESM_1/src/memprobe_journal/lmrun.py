"""Pause LoRA training at checkpoint epochs on the same schedule and resume at the next candidate if needed."""
from __future__ import annotations

from pathlib import Path

from memprobe.manifest import EventLog


class StopTraining(Exception):
    """Signal a successful stop after saving the target epoch."""


class StopAfterEpoch(EventLog):
    def __init__(self, path: Path, target_epoch: int, echo: bool = True):
        super().__init__(path, echo=echo)
        self.target = int(target_epoch)
        self.armed = False

    def log(self, event: str, level: str = "INFO", **fields) -> None:
        if self.armed:
            super().log("journal_stop_after_epoch", target_epoch=self.target,
                        note='Stopped after saving target epoch adapter and training state. Use resume to continue.')
            raise StopTraining(self.target)
        super().log(event, level, **fields)
        if event == "adapter_saved" and int(fields.get("epoch", -1)) == self.target:
            self.armed = True


def train_until(cfg, lm_seed: int, ratio: float, epoch: int, log_path: Path) -> dict:
    """Train or resume through the requested epoch if the adapter is missing."""
    from memprobe.lm.train import train_lm
    from memprobe.paths import LMPaths
    lp = LMPaths(cfg, lm_seed, ratio, epoch)
    if (lp.adapter(epoch) / "adapter_model.safetensors").exists():
        return {"status": "exists", "adapter": str(lp.adapter(epoch))}
    max_epoch = max(cfg.training.epoch_candidates)
    if epoch >= max_epoch:
        train_lm(cfg, lm_seed, ratio, resume=True, log=EventLog(log_path))
        return {"status": "trained_to_end", "adapter": str(lp.adapter(epoch))}
    try:
        train_lm(cfg, lm_seed, ratio, resume=True, log=StopAfterEpoch(log_path, epoch))
    except StopTraining:
        pass
    if not (lp.adapter(epoch) / "adapter_model.safetensors").exists():
        raise RuntimeError(f'Missing epoch {epoch} adapter: {lp.adapter(epoch)}')
    return {"status": "trained_and_stopped", "adapter": str(lp.adapter(epoch))}
