"""Test conditions, gap and primary decisions in the 2026-10-04 design."""

import numpy as np
import pandas as pd

from memprobe.bootstrap import ProbeObs, point_stat
from memprobe.alignment import cosine_rows, direction_replicates, pair_centers, random_direction_band
from memprobe.config import EvaluationConfig, SelectionConfig
from memprobe.formulas import FormulaSet
from memprobe.pipeline import judge_claims
from memprobe.selection import select_all


def test_five_conditions_have_exact_balanced_counts():
    types = ["MG"] * 300 + ["MM"] * 100 + ["GG"] * 100
    pairs = pd.DataFrame({"pair_id": [f"p{i:04d}" for i in range(len(types))], "pair_type": types})
    pairs["label0"] = pairs["pair_type"].str[0]
    pairs["label1"] = pairs["pair_type"].str[1]
    pairs["mg_only"] = True
    pairs["origin_id"] = pairs["pair_id"]
    conditions = ["A", "B", "C_0.125", "C_0.25", "C"]
    man, audit = select_all(pairs, conditions, 256, 11, 101, FormulaSet(),
                            {"transition": .5, "MM": .25, "GG": .25})
    for cond, expected in {"A": (256, 0, 0), "C_0.125": (224, 16, 16),
                           "C_0.25": (192, 32, 32), "C": (128, 64, 64)}.items():
        counts = audit["conditions"][cond]["type_counts"]
        assert (counts.get("MG", 0), counts.get("MM", 0), counts.get("GG", 0)) == expected
    assert all(len(man[man.condition == cond]) == 256 for cond in conditions)
    assert SelectionConfig(n_pairs=256, conditions=conditions).n_pairs == 256


def test_generalization_gap_uses_transition_m_variant():
    o = ProbeObs(pair_gidx=np.array([0, 1, 2]), pair_type=np.array(["MM", "MG", "GM"]),
                 det0=np.array([True, True, False]), det1=np.array([False, False, True]),
                 a=np.zeros(3), a_minus_t_over_s=np.zeros(3), inp_gidx=np.array([0, 0, 1, 1, 2, 2]),
                 inp_label=np.array(["M", "M", "M", "G", "G", "M"]),
                 inp_pred=np.array([True, False, True, False, False, True]))
    assert point_stat(o, "mm_recall", 3) == 0.5
    assert point_stat(o, "transition_m_recall", 3) == 1.0
    assert point_stat(o, "generalization_gap", 3) == -0.5
    F = FormulaSet()
    assert F.transition_m_recall(np.array([True, True])) == 1.0
    assert F.generalization_gap(0.5, 1.0) == -0.5


def test_new_h1_and_h2_are_separate():
    ev = EvaluationConfig(interval="percentile_97_5", hypothesis_scheme="retained_2026_10_04")
    cfg = type("Cfg", (), {"evaluation": ev,
                           "selection": SelectionConfig(conditions=["A", "B", "C_0.125", "C_0.25", "C"])})()
    def rec(stat, contrast, est, lo, hi):
        return {"stat": stat, "contrast": contrast, "estimate": est,
                "ci_low": lo, "ci_high": hi, "ci_status": "ok"}
    boot = pd.DataFrame([
        rec("generalization_gap", "A", -.10, -.15, -.03),
        rec("mm_recall", "A", .60, .53, .67),
        rec("transition_m_recall", "A", .70, .64, .76),
        rec("mm_recall", "C-A", .08, .02, .14),
        rec("fpr_all", "C-A", .01, -.005, .019),
    ])
    claims = judge_claims(boot, pd.DataFrame(), cfg)
    assert claims["H1"]["status"] == 'Supported'
    assert claims["H2"]["status"] == 'Supported'
    boot.loc[(boot.stat == "fpr_all") & (boot.contrast == "C-A"), "ci_high"] = .025
    assert judge_claims(boot, pd.DataFrame(), cfg)["H2"]["status"] == 'Unsupported'
    assert judge_claims(boot, pd.DataFrame(), cfg)["H1"]["status"] == 'Supported'


def test_practical_effect_requires_ci_size_and_every_lm_seed():
    from types import SimpleNamespace

    from memprobe.config import SeedsConfig

    cfg = SimpleNamespace(evaluation=EvaluationConfig(interval="percentile_97_5",
                          hypothesis_scheme="retained_2026_10_04", independent_model_scope="future_work"),
                          selection=SelectionConfig(), seeds=SeedsConfig())
    boot = pd.DataFrame([
        {"stat": "generalization_gap", "contrast": "A", "estimate": -.1,
         "ci_low": -.14, "ci_high": -.06, "ci_status": "ok"},
        {"stat": "mm_recall", "contrast": "C-A", "estimate": .1,
         "ci_low": .06, "ci_high": .14, "ci_status": "ok"},
        {"stat": "fpr_all", "contrast": "C-A", "estimate": .01,
         "ci_low": -.01, "ci_high": .019, "ci_status": "ok"},
    ])
    mt = pd.DataFrame([{"lm_seed": r, "selection_seed": s, "condition": c,
                        "mm_recall": .5 if c == "A" else .6, "transition_m_recall": .7}
                       for r in [11, 23, 47] for s in [101, 202] for c in ["A", "C"]])
    out = judge_claims(boot, mt, cfg)
    assert out["H1"]["practical"]["status"] == 'Practical gap'
    assert out["H2"]["practical"]["status"] == 'Practical improvement'
    assert out["H4"]["status"] == 'Future work'
    mt.loc[(mt.lm_seed == 47) & (mt.condition == "C"), "mm_recall"] = .4
    out = judge_claims(boot, mt, cfg)
    assert out["H2"]["status"] == 'Supported'
    assert out["H2"]["practical"]["status"] == 'Criterion unmet'
    mt.loc[mt.lm_seed == 47, "lm_seed"] = 99
    assert judge_claims(boot, mt, cfg)["H2"]["practical"]["status"] == 'Indeterminate'
    boot.loc[boot.stat == "generalization_gap", ["ci_low", "ci_high"]] = [-.04, -.01]
    assert judge_claims(boot, mt, cfg)["H1"]["equivalence"]["status"] == 'Within bounds'


def test_alignment_uses_pair_centers_and_shared_coordinates():
    rows = pd.DataFrame({"pair_id": ["m", "m", "g", "g"], "variant_id": [0, 1, 0, 1]})
    pairs = pd.DataFrame({"pair_id": ["m", "g"], "pair_type": ["MM", "GG"],
                          "group_id": ["gm", "gg"]})
    X = np.array([[4., 2.], [2., 2.], [1., 2.], [1., 2.]])
    centers, labels, groups = pair_centers(rows, pairs, X)
    assert centers.tolist() == [[3., 2.], [1., 2.]]
    assert labels.tolist() == ["MM", "GG"] and groups.tolist() == ["gm", "gg"]
    d = direction_replicates(centers, labels, np.array([0, 1]),
                             np.array([[1., 1.]]), np.array([2., 1.]))
    assert np.allclose(d, [[1., 0.]])
    assert np.allclose(cosine_rows(d, np.array([3., 0.])), [1.])
    low, high = random_direction_band(64)
    assert low < 0 < high and abs(low + high) < 1e-12


def test_five_condition_simulated_pipeline_and_report(sim_ws):
    from conftest import make_cfg
    from memprobe.manifest import read_json
    from memprobe.pipeline import DesignCache, stage_calibrate, stage_evaluate, stage_fit, stage_select
    from memprobe.report import build_report
    from memprobe.runctx import RunContext

    conditions = ["A", "B", "C_0.125", "C_0.25", "C"]
    cfg = make_cfg(sim_ws, run_name="smoke_retained_v2",
                   selection={"conditions": conditions},
                   evaluation={"hypothesis_scheme": "retained_2026_10_04", "interval": "percentile_97_5"})
    ctx = RunContext(cfg, echo=False)
    dc = DesignCache(ctx)
    for r in cfg.seeds.lm:
        for s in cfg.seeds.selection:
            stage_select(ctx, r, s, conditions, dc)
            stage_fit(ctx, r, s, "activation", conditions, dc)
            stage_calibrate(ctx, r, s, "activation", conditions, dc)
    stage_evaluate(ctx, "activation", conditions, "pilot", None, dc, primary=True)
    out = ctx.dir / "eval_pilot" / "activation"
    claims = read_json(out / "claims.json")
    assert claims["H1"]["generalization_gap_A"]["estimate"] is not None
    assert claims["H2"]["delta_mm_C_minus_A"]["estimate"] is not None
    boot = pd.read_parquet(out / "bootstrap.parquet")
    assert set(boot.ci_level) == {0.975}
    report = build_report(cfg)
    assert (report / "table_main.csv").exists()
    assert "C_0.125" in (report / "table_main.csv").read_text(encoding="utf-8")
    assert (out / "alignment.csv").exists()
    assert "null_random_direction_95" in (out / "alignment_meta.json").read_text(encoding="utf-8")
