"""Shared temporary workspace with smoke settings and generated data."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from memprobe.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def make_cfg(ws: Path, model: str = "sim-failure", **over):
    (ws / "configs").mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "configs" / "smoke.yaml", ws / "configs" / "smoke.yaml")
    ov = {"workspace": str(ws)}
    ov.update(over)
    return load_config(ws / "configs" / "smoke.yaml", model=model, overrides=ov)


@pytest.fixture(scope="session")
def data_ws(tmp_path_factory):
    """Session-wide read-only generated dataset."""
    ws = tmp_path_factory.mktemp("ws_data")
    cfg = make_cfg(ws)
    from memprobe.data.splits import make_data
    make_data(cfg, log=lambda *a: None)
    return ws


@pytest.fixture(scope="session")
def sim_ws(data_ws, tmp_path_factory):
    """Workspace collected with the simulated model."""
    ws = tmp_path_factory.mktemp("ws_sim")
    shutil.copytree(data_ws, ws, dirs_exist_ok=True)
    cfg = make_cfg(ws)
    from memprobe.lm.collect import collect
    from memprobe.manifest import EventLog
    log = EventLog(ws / "t.jsonl", echo=False)
    for r in cfg.seeds.lm:
        for sp in ("probe_pool", "probe_tune", "probe_calibration", "pilot"):
            collect(cfg, r, sp, log=log)
    return ws
