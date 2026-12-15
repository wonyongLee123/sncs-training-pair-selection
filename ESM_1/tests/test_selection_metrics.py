"""TEST-09, TEST-14, TEST-15."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from memprobe.bootstrap import ProbeObs, contrast_table, group_counts, rep_stat
from memprobe.formulas import FormulaSet
from memprobe.manifest import InsufficientPoolError
from memprobe.metrics import probe_metrics, weighted_auroc
from memprobe.selection import sample_b_k, select_all


def fake_pairs(n_t=60, n_mm=30, n_gg=30, n_o=10):
    types = ["MG"] * (n_t // 2) + ["GM"] * (n_t - n_t // 2) + ["MM"] * n_mm + ["GG"] * n_gg + ["MO"] * n_o
    df = pd.DataFrame({"pair_id": [f"p{i:04d}" for i in range(len(types))], "pair_type": types})
    df["label0"] = df["pair_type"].str[0]
    df["label1"] = df["pair_type"].str[1]
    df["mg_only"] = ~df["pair_type"].str.contains("O")
    df["group_id"] = [f"g{i % 7}" for i in range(len(df))]
    df["origin_id"] = df["pair_id"]
    return df


def test_abc_selection_TEST09():
    F = FormulaSet()
    man, audit = select_all(fake_pairs(), ["A", "B", "C"], 16, 11, 101, F, {"transition": .5, "MM": .25, "GG": .25})
    for c, g in man.groupby("condition"):
        assert len(g) == 16 and not g["pair_id"].duplicated().any()
        n_m = (g["label0"] == "M").sum() + (g["label1"] == "M").sum()
        assert n_m == 16  # 16 M among 32 inputs
        assert not g["pair_type"].str.contains("O").any()
    c = man[man["condition"] == "C"]["pair_type"].value_counts()
    assert c["MM"] == 4 and c["GG"] == 4 and c.get("MG", 0) + c.get("GM", 0) == 8
    assert set(man[man["condition"] == "A"]["pair_type"]) <= {"MG", "GM"}
    assert audit["o_excluded_pairs"] == 10


def test_insufficient_pool():
    F = FormulaSet()
    with pytest.raises(InsufficientPoolError):
        select_all(fake_pairs(n_t=4), ["A"], 16, 11, 101, F, {"transition": .5, "MM": .25, "GG": .25})


def test_b_sampling_matches_enumeration():
    F = FormulaSet()
    rng = np.random.default_rng(0)
    ks = [sample_b_k(2, 2, 3, 4, rng, F)[0] for _ in range(20000)]
    frac1 = np.mean(np.array(ks) == 1)
    assert abs(frac1 - 12 / 13) < 0.01


def test_weighted_auroc_matches_sklearn():
    rng = np.random.default_rng(1)
    s = np.round(rng.normal(size=300), 1)
    y = rng.random(300) < 0.4
    assert abs(weighted_auroc(s, y, np.ones((1, 300)))[0] - roc_auc_score(y, s)) < 1e-12


def _obs(groups):
    n = len(groups)
    gidx = np.arange(n) % len(groups)
    return ProbeObs(pair_gidx=gidx, pair_type=np.array(["MM"] * n), det0=np.ones(n, bool), det1=np.zeros(n, bool),
                    a=np.zeros(n), a_minus_t_over_s=np.zeros(n), inp_gidx=np.r_[gidx, gidx],
                    inp_label=np.array(["M"] * 2 * n), inp_pred=np.r_[np.ones(n, bool), np.zeros(n, bool)])


def test_group_bootstrap_resamples_whole_groups_TEST14():
    cnt = group_counts(["g0", "g1", "g2"], 500, 9001)
    assert cnt.shape == (500, 3) and np.all(cnt.sum(axis=1) == 3)
    # Both variants share bootstrap weights. Detecting only variant 0 always yields recall 0.5.
    o = _obs(["g0", "g1", "g2"])
    assert np.allclose(rep_stat(o, cnt, "mm_recall"), 0.5)
    tbl = contrast_table({(11, 101, "A"): o, (11, 101, "C"): o}, ["g0", "g1", "g2"], [("C", "A")],
                         ["mm_recall"], 100, 1, 0.95)
    d = tbl[tbl["contrast"] == "C-A"].iloc[0]
    assert d["estimate"] == 0 and d["ci_low"] == 0 and d["ci_high"] == 0


def test_metrics_na_TEST15():
    F = FormulaSet()
    inp = pd.DataFrame({"row_uid": ["a", "b"], "pair_id": ["p", "p"], "group_id": ["g", "g"],
                        "behavior_label": ["G", "G"], "pair_type": ["GG", "GG"], "z": [0.1, 0.2],
                        "predicted_M": [False, True], "presence_condition": ["absent"] * 2})
    pairs = pd.DataFrame({"pair_id": ["p"], "group_id": ["g"], "pair_type": ["GG"], "a": [0.15],
                          "det0": [False], "det1": [True], "presence_condition": ["absent"]})
    v, na = probe_metrics(inp, pairs, F)
    assert v["mm_recall"] is None and "mm_recall" in na
    assert v["auroc_all"] is None and v["fpr_all"] == 0.5
    assert "mm_auroc" not in v  # Skip MM-only AUROC.
