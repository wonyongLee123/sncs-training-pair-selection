"""Test journal section hashes, MLP eligibility, epoch stops, probe fitting and sample reconstruction."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from memprobe_journal import prereg  # noqa: E402
from memprobe_journal.common import RHO_GRID, within  # noqa: E402


def test_spec_sections_present():
    secs = prereg.spec_sections(ROOT)
    for exp, keys in prereg.SECTIONS.items():
        missing = [k for k in keys if k not in secs]
        assert not missing, (exp, missing)


def test_section_hash_ignores_other_sections(tmp_path):
    spec = (ROOT / prereg.SPEC_NAME).read_text(encoding="utf-8")
    (tmp_path / prereg.SPEC_NAME).write_text(spec, encoding="utf-8")
    a = prereg.section_hashes(tmp_path, "A2")
    (tmp_path / prereg.SPEC_NAME).write_text(spec.replace("## 8. ", '## 8. (revised) '), encoding="utf-8")
    assert prereg.section_hashes(tmp_path, "A2") == a           # Section 8 lies outside A2 registration.
    (tmp_path / prereg.SPEC_NAME).write_text(spec.replace("### 5-1.", '### 5-1. (revised)'), encoding="utf-8")
    assert prereg.section_hashes(tmp_path, "A2")["5."] != a["5."]


def test_verify_with_multiple_registered_scripts(tmp_path):
    """Allow each script to verify a multi-script registration while detecting changes to any registered file."""
    import shutil
    (tmp_path / "src").mkdir()
    shutil.copytree(ROOT / "src" / "memprobe_journal", tmp_path / "src" / "memprobe_journal",
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / prereg.SPEC_NAME, tmp_path / prereg.SPEC_NAME)
    s1, s2 = tmp_path / "s1.py", tmp_path / "s2.py"
    s1.write_text("a = 1\n", encoding="utf-8")
    s2.write_text("b = 2\n", encoding="utf-8")
    prereg.register(tmp_path, "A1", [s1, s2], {"x": 1})
    prereg.verify(tmp_path, "A1", [s1])
    prereg.verify(tmp_path, "A1", [s2])
    s2.write_text("b = 3\n", encoding="utf-8")
    with pytest.raises(Exception, match="s2.py"):
        prereg.verify(tmp_path, "A1", [s1])
    s3 = tmp_path / "s3.py"
    s3.write_text("c = 1\n", encoding="utf-8")
    s2.write_text("b = 2\n", encoding="utf-8")
    with pytest.raises(Exception, match="s3.py"):
        prereg.verify(tmp_path, "A1", [s3])


def test_section5_plan():
    from memprobe_journal.decisions import M3P, plan
    p = plan({"A3": {"class": "M1"}, "A2": {"handling": "G1", "S": False}})
    assert p["A1"]["k"] == 3 and abs(p["A1"]["ci_level"] - (1 - 0.05 / 3)) < 1e-12      # 98.33%
    assert p["A1"]["mlp_role"] == "secondary" and p["A4"]["extra_conditions"] == ["rho_star"]
    p = plan({"A3": {"class": "M4"}, "A2": {"handling": "G3", "S": False}})
    assert p["A1"]["k"] == 2 and p["A1"]["ci_level"] == 0.975 and p["A1"]["mlp_role"] == "off"
    assert p["A1"]["nested_cv_role"] == "exploratory" and p["A4"]["extra_conditions"] == ["rho_0.750"]
    p = plan({"A3": {"class": "M2"}, "A2": {"handling": "G1", "S": True}})
    assert p["A1"]["k"] == 4 and p["A1"]["extra_rho_secondary"] == [0.75]
    assert p["A4"]["extra_conditions"] == ["rho_star", "rho_0.750"] and p["A4"]["ci_level"] == 0.975  # R2
    assert plan({"A3": {"class": M3P}, "A2": {"handling": "G2", "S": False}})["A1"]["mlp_role"] == "secondary"
    assert plan({"A3": {"class": "M3"}, "A2": {"handling": "G2", "S": False}})["A1"]["k"] == 5


@pytest.mark.parametrize("a3,k_h4c,k_no_h4c", [("M1", 3, 2), ("M3′", 3, 2), ("M4", 3, 2), ("M2", 4, 3), ("M3", 5, 4)])
def test_section5_4_k_table(a3, k_h4c, k_no_h4c):
    """Check multiplicity and confidence levels against the §5-4 table finalized 2026-10-19."""
    from memprobe_journal.decisions import plan
    for handling in ("G1", "G2"):
        p = plan({"A3": {"class": a3}, "A2": {"handling": handling, "S": False}})["A1"]
        assert p["k"] == k_h4c and abs(p["ci_level"] - (1 - 0.05 / k_h4c)) < 1e-12
    p = plan({"A3": {"class": a3}, "A2": {"handling": "G3", "S": True}})["A1"]
    assert p["k"] == k_no_h4c and abs(p["ci_level"] - (1 - 0.05 / k_no_h4c)) < 1e-12
    assert p["extra_rho_secondary"] == [0.75]              # S: fixed 0.75 is secondary and excluded from k.


def test_a3_0_mlp_not_listed_for_test():
    res = prereg.a3_0_check(ROOT)
    assert res["listed_for_test"] is False and res["eval_split"] == "pilot"
    assert res["matches"], 'Search results must be recorded'


def test_stop_after_epoch_stops_after_end_of_epoch_save(tmp_path):
    from memprobe_journal.lmrun import StopAfterEpoch, StopTraining
    log = StopAfterEpoch(tmp_path / "e.jsonl", target_epoch=1, echo=False)
    log.log("train_progress", epoch=0)
    log.log("adapter_saved", epoch=1)            # train_lm saves the end-of-epoch state next.
    with pytest.raises(StopTraining):
        log.log("train_progress", epoch=1)       # Stop on the first record of the next epoch.
    events = [json.loads(x)["event"] for x in (tmp_path / "e.jsonl").read_text(encoding="utf-8").splitlines()]
    assert events[-1] == "journal_stop_after_epoch" and "train_progress" not in events[2:]


def test_equivalence_bounds_are_strict():
    e = {"ci_status": "ok", "ci": [-4.9, 5.0]}
    assert not within(e, -5.0, 5.0)
    assert within({"ci_status": "ok", "ci": [-4.9, 4.9]}, -5.0, 5.0)


def test_rho_grid_has_no_post_hoc_value():
    assert 0.82 not in RHO_GRID and len(RHO_GRID) == 9


def test_mlp_learns_and_is_deterministic():
    torch = pytest.importorskip("torch")
    from memprobe.formulas import FormulaSet
    from memprobe_journal.mlp import MLP_PARAMS, balanced_accuracy, fit_mlp_probe
    rng = np.random.default_rng(0)
    d = 16
    w = rng.normal(size=d)
    X = rng.normal(size=(256, d))
    y = (X @ w > 0).astype(int)
    Xu = rng.normal(size=(200, d))
    yu = Xu @ w > 0
    params = dict(MLP_PARAMS, learning_rate=1e-3, max_epochs=30)
    F = FormulaSet({})
    p1, t1 = fit_mlp_probe(X, y, Xu, yu, F, 7, torch.device("cpu"), params)
    p2, _ = fit_mlp_probe(X, y, Xu, yu, F, 7, torch.device("cpu"), params)
    assert np.array_equal(p1.score(Xu, F), p2.score(Xu, F))
    assert balanced_accuracy(yu, p1.score(Xu, F)) > 0.8
    assert len(p1.mlp_coefs) == 3 and p1.mlp_coefs[0].shape == (d, 2 * d)  # [1]: two hidden layers of twice the hidden dimension
    assert {r["weight_decay"] for r in t1} == set(MLP_PARAMS["weight_decay_grid"])
