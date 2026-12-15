"""End-to-end simulated pipeline including TEST-08, 10, 19 and 20."""
import json

import numpy as np
import pytest

from memprobe.manifest import MemprobeError, read_json
from memprobe.pipeline import DesignCache, stage_calibrate, stage_evaluate, stage_fit, stage_select
from memprobe.runctx import RunContext

from conftest import make_cfg


@pytest.fixture(scope="module")
def evaluated(sim_ws):
    cfg = make_cfg(sim_ws)
    ctx = RunContext(cfg, echo=False)
    dc = DesignCache(ctx)
    conds = ["A", "B", "C"]
    for r in cfg.seeds.lm:
        for s in cfg.seeds.selection:
            stage_select(ctx, r, s, conds, dc)
            stage_fit(ctx, r, s, "activation", conds, dc)
            stage_calibrate(ctx, r, s, "activation", conds, dc)
    res = stage_evaluate(ctx, "activation", conds, None, None, dc, primary=True)
    return cfg, ctx, res


def test_end_to_end_outputs_TEST20(evaluated):
    cfg, ctx, res = evaluated
    d = ctx.dir / "eval_pilot" / "activation"
    for f in ("predictions.parquet", "pair_scores.parquet", "metrics.json", "bootstrap.csv", "claims.json"):
        assert (d / f).exists()
    claims = read_json(d / "claims.json")
    for h in ("H1", "H2", "H3"):
        assert claims[h]["status"] in ('Supported', 'Unsupported', 'Indeterminate')
    assert claims["simulated"] is True and claims["exploratory"] is True
    m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    assert len(m["probes"]) == len(cfg.seeds.lm) * len(cfg.seeds.selection) * 3  # All conditions represented
    # Failure simulation: A misses most MM and C recovers them (Example 7).
    import pandas as pd
    b = pd.read_parquet(d / "bootstrap.parquet")
    est = b[(b.stat == "mm_recall") & (b.contrast == "C-A")]["estimate"].iloc[0]
    assert est > 0.5
    idx = json.loads((ctx.dir / "formula_results" / "index.json").read_text(encoding="utf-8"))
    assert any(k.startswith("pair_level__pilot__activation") for k in idx)


def test_report_builds_from_verified_inputs(evaluated):
    cfg, _, _ = evaluated
    from memprobe.report import build_report

    out = build_report(cfg)
    assert (out / "table_data.csv").exists()


def test_pair_identity_in_outputs(evaluated):
    _, ctx, _ = evaluated
    import pandas as pd
    ps = pd.read_parquet(ctx.dir / "eval_pilot" / "activation" / "pair_scores.parquet")
    assert np.allclose(ps["z0"], ps["a"] + ps["b"]) and np.allclose(ps["z1"], ps["a"] - ps["b"])
    mg = ps["mg_only"]
    assert ps.loc[mg, "loss_identity_error"].max() < 1e-9


def test_train_only_scaler_TEST10(evaluated):
    cfg, ctx, _ = evaluated
    from memprobe.probe import FittedProbe
    from memprobe.pipeline import TRAIN_SPLIT, _train_xy, load_selection
    dc = DesignCache(ctx)
    sd, X = dc.features(11, "activation", TRAIN_SPLIT)
    sel = load_selection(ctx, 11, 101, "A")
    _, Xtr, _ = _train_xy(sd, X, sel)
    p = FittedProbe.load(ctx.probe_dir(11, 101, "activation", "A"))
    assert np.allclose(p.mu, Xtr.mean(axis=0)) and np.allclose(p.scale, np.where(Xtr.std(0) > 0, Xtr.std(0), 1))


def test_test_split_sealed_TEST19(evaluated):
    cfg, ctx, _ = evaluated
    dc = DesignCache(ctx)
    with pytest.raises(MemprobeError):
        stage_evaluate(ctx, "activation", ["A", "B", "C"], "probe_test", "x", dc, primary=True)
    from memprobe.dataset import load_split
    with pytest.raises(MemprobeError):
        load_split(cfg, ctx.lp(11), "probe_test")
    import inspect
    from memprobe import pipeline
    src = inspect.getsource(pipeline.stage_fit)
    assert "probe_test" not in src


def test_config_change_needs_new_run(evaluated, sim_ws):
    cfg2 = make_cfg(sim_ws, calibration={"target_fpr": 0.1})
    with pytest.raises(MemprobeError):
        RunContext(cfg2, echo=False)


def test_bad_join_TEST08(sim_ws, tmp_path):
    import shutil
    ws = tmp_path / "ws"
    shutil.copytree(sim_ws, ws)
    cfg = make_cfg(ws)
    from memprobe.dataset import load_split
    from memprobe.paths import LMPaths
    p = LMPaths(cfg, 11).labels("probe_tune")
    lines = p.read_text(encoding="utf-8").splitlines()
    p.write_text("\n".join(lines + [lines[0]]) + "\n", encoding="utf-8")  # Duplicate row
    with pytest.raises(MemprobeError):
        load_split(cfg, LMPaths(cfg, 11), "probe_tune")


def test_model_switch_namespaces(sim_ws):
    a = make_cfg(sim_ws, model="sim-failure")
    b = make_cfg(sim_ws, model="sim-success")
    assert a.model_key() != b.model_key() and a.data_key() == b.data_key()
