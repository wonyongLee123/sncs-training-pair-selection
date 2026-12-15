"""TEST-11 to TEST-13 and formula overrides."""
import json

import numpy as np
import pytest

from memprobe.formulas import FormulaSet
from memprobe.formulas.checks import run_all_checks
from memprobe.manifest import MemprobeError, dumps_strict


def test_all_formula_checks_pass():
    res = run_all_checks(FormulaSet())
    assert all(r.passed for r in res), [r.name for r in res if not r.passed]


def test_score_reconstruction_TEST11():
    F = FormulaSet()
    z0, z1 = np.array([1e6, -3.2, 0.0]), np.array([-1e6, 7.1, 0.0])
    ab = F.score_mean_halfdiff(z0, z1)
    back = F.scores_from_mean_halfdiff(ab["a"], ab["b"])
    assert np.allclose(back["z0"], z0, atol=1e-10, rtol=1e-10)
    assert np.allclose(back["z1"], z1, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("y0,y1", [(1, 1), (-1, -1), (1, -1), (-1, 1)])
def test_bce_identity_extremes_TEST12(y0, y1):
    F = FormulaSet()
    a = np.array([1000.0, -1000.0, 0.0, 3.0])
    b = np.array([-1000.0, 1000.0, 1000.0, -2.0])
    y0a, y1a = np.full(4, float(y0)), np.full(4, float(y1))
    uv = F.label_mean_halfdiff(y0a, y1a)
    dec = F.pair_loss_decomposed(a, b, uv["u"], uv["v"])["loss"]
    direct = F.pair_loss_direct(a, b, y0a, y1a)
    assert np.all(np.isfinite(dec)) and np.all(np.isfinite(direct))
    assert np.allclose(dec, direct, atol=1e-9)


def test_threshold_edge_cases_TEST13():
    F = FormulaSet()
    # With all scores tied exclude the entire tie if needed to meet 5%.
    t = F.threshold_at_fpr(np.zeros(100), 0.05)
    assert t["threshold_kind"] == "finite" and t["realized_fpr"] == 0.0 and t["threshold_value"] > 0
    assert F.decide_positive(np.array([0.0]), t["threshold_kind"], t["threshold_value"])[0] == False  # noqa: E712
    # One negative
    t1 = F.threshold_at_fpr(np.array([2.5]), 0.05)
    assert t1["threshold_value"] == np.nextafter(2.5, np.inf)
    # Zero target
    t0 = F.threshold_at_fpr(np.array([1.0, 2.0, 3.0]), 0.0)
    assert t0["realized_fpr"] == 0.0 and t0["threshold_value"] > 3.0
    # Fail without negatives.
    with pytest.raises(ValueError):
        F.threshold_at_fpr(np.array([]), 0.05)
    # Negative target gives +inf. Keep infinity out of JSON.
    tinf = F.threshold_at_fpr(np.array([1.0]), -1.0)
    assert tinf["threshold_kind"] == "positive_infinity" and tinf["threshold_value"] is None
    s = dumps_strict(tinf)
    assert "Infinity" not in s and json.loads(s)["threshold_value"] is None
    assert not F.decide_positive(np.array([1e308]), "positive_infinity", None).any()


def test_threshold_picks_lowest_boundary():
    F = FormulaSet()
    neg = np.arange(100, dtype=float)  # 0..99
    t = F.threshold_at_fpr(neg, 0.05)
    assert F.fpr_at_threshold(neg, t["threshold_value"]) <= 0.05
    assert F.fpr_at_threshold(neg, np.nextafter(t["threshold_value"], -np.inf) - 1) > 0.05


def test_override_mechanism():
    F = FormulaSet({"pair_loss_decomposed": "memprobe.formulas.custom:pair_loss_decomposed_example"})
    assert F.specs["pair_loss_decomposed"].origin.startswith("override:")
    assert all(r.passed for r in run_all_checks(F))
    with pytest.raises(MemprobeError):
        FormulaSet({"no_such_formula": "memprobe.formulas.custom:pair_loss_decomposed_example"})
    with pytest.raises(MemprobeError):  # Reject parameter name changes.
        FormulaSet({"probability": "memprobe.formulas.custom:pair_loss_decomposed_example"})


def test_broken_override_is_detected(tmp_path, monkeypatch):
    mod = tmp_path / "bad_formulas.py"
    mod.write_text("import numpy as np\n"
                   "def pair_loss_decomposed(a, b, u, v):\n"
                   "    a=np.asarray(a,float); b=np.asarray(b,float)\n"
                   "    return {'loss': np.log(2*(np.cosh(a)+np.cosh(b))) - u*a - 2*v*b, 'cost_term': a,"
                   " 'common_reward_term': a, 'diff_reward_term': b}\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    F = FormulaSet({"pair_loss_decomposed": "bad_formulas:pair_loss_decomposed"})
    res = {r.name: r.passed for r in run_all_checks(F)}
    assert res["pair_loss_identity"] is False  # Detect a broken identity.
