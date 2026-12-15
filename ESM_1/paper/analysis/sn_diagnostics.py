"""Recompute the additional descriptive and post hoc analyses for the SN manuscript.
Run with Python 3.11, numpy, pandas and pyarrow (see ESM_2 requirements).
Usage: python paper/analysis/sn_diagnostics.py ../ESM_2 --out diagnostics.json
The argument is the folder containing additional_experiments, or ESM_2.zip.
This script does not train models or change any predictions or thresholds.
"""
import argparse
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[2] / "results"
FAMILIES = ["activation", "surface_prompt_only", "surface_prompt_plus_mapping", "surface_generator_info"]
SUBDIRS = {"Pythia-1.4B": None, "OLMo-2": "A1_olmo", "Pythia-410M": "A1b_pythia410m"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main_results():
    results = {}
    for model, sub in SUBDIRS.items():
        first = sub is None
        if first:
            base, = (RESULTS / "result/g8_evaluation").glob("*/*")
            source = load(base / "verification.json")["families"]
            controls, = (RESULTS / "reports/confirmatory_v1").glob("*/*/table_controls.csv")
            controls = pd.read_csv(controls)
        else:
            base = RESULTS / "reports" / sub / "eval_probe_test"
        act = base if first else base / "activation"
        a = pd.read_csv(act / "metrics_table.csv")
        assert set(a.split) == {"probe_test"} and a.groupby("condition").size().eq(15).all()
        n = a.n_negative - 2 * a.n_GG_pairs
        assert (n > 0).all()
        a["outside_GG_fraction"] = n / a.n_negative
        a["outside_GG_fpr"] = (a.fpr_all * a.n_negative - a.fpr_GG_inputs * 2 * a.n_GG_pairs) / n
        grouped = a.groupby("condition")[["mm_recall", "fpr_all", "fpr_GG_inputs", "outside_GG_fpr",
                                           "outside_GG_fraction", "transition_m_recall"]].mean()
        m = a.groupby(["lm_seed", "condition"]).mm_recall.mean().unstack()
        counts = a.groupby("lm_seed").n_MM_pairs.first()
        boot = pd.read_csv(act / "bootstrap.csv")
        gap, = boot[(boot.stat == "generalization_gap") & (boot.contrast == "C-A")].to_dict("records")
        assert np.isclose(gap["estimate"], (m.C-m.A).mean() -
                          (grouped.loc["C","transition_m_recall"] - grouped.loc["A","transition_m_recall"]))
        out = results[model] = dict(activation=grouped.to_dict("index"),
            outside_GG_counts=n.groupby(a.lm_seed).first().tolist(),
            weighted_gain=float(np.average(m.C-m.A, weights=counts)), gap_change=gap, table3={})
        for family in FAMILIES:
            if first:
                data = source[family]
                bb = boot if family == "activation" else controls[controls.family == family]
            else:
                df = pd.read_csv(base / family / "metrics_table.csv")
                assert set(df.split) == {"probe_test"} and df.groupby("condition").size().eq(15).all()
                data = df.groupby("condition")[["mm_recall","fpr_all","auroc_all"]].mean().to_dict("index")
                bb = pd.read_csv(base / family / "bootstrap.csv")
            upper, = bb[(bb.stat == "fpr_all") & (bb.contrast == "C-A")].ci_high
            out["table3"][family] = dict(mm=data["C"]["mm_recall"], fpr=data["C"]["fpr_all"],
                auc=data["C"]["auroc_all"], gain=data["C"]["mm_recall"]-data["A"]["mm_recall"],
                upper=upper)
        logit = load(base / ("output_logit_summary.json" if first else "output_logit/summary.json"))
        vals = pd.DataFrame([s["values"] for s in logit["per_seed"].values()])
        assert vals.mm_recall.eq(1).all() and vals.transition_m_recall.eq(1).all()
        out["table3"]["logit"] = dict(mm=1., fpr=vals.fpr_all.mean(), auc=vals.auroc_all.mean())
    return results


def follow_up(parent):
    def read(name):
        f = "additional_experiments/" + name
        if parent.is_file():
            with zipfile.ZipFile(parent) as z:
                return io.BytesIO(z.read("ESM_2/" + f))
        return io.BytesIO((parent / f).read_bytes())
    colors = json.load(read("common/vocabulary.json"))["memorized_color"]
    split = pd.read_parquet(read("common/split_membership.parquet"))
    split["color"] = split.target_name.map(colors)
    assert not split.color.isna().any()
    coverage = []
    for (model, seed), df in split.groupby(["model","lm_seed"]):
        pool = df[(df.split=="probe_pool") & df.pair_type.isin(["MG","GM","MM","GG"])]
        test = df[df.split=="probe_test"]
        assert len(test) == 4000
        excluded = 0
        for fold, rows in test.groupby("name_fold"):
            available = pool[pool.name_fold != fold]
            assert set(rows.target_name).isdisjoint(available.target_name)
            excluded += int((~rows.color.isin(available.color)).sum())
        coverage.append(dict(model=model,seed=int(seed),uncovered=excluded,inputs=len(test)))
    assert len(coverage) == 6
    d = pd.read_parquet(read("M_name_color_matched/M_20261208/predictions.parquet"),
        columns=["model","lm_seed","sample_seed","condition","pair_type","behavior_label","predicted_M","group_id"])
    conditions = ["matched_rho0", "matched_rho0.5"]
    d = d[d.condition.isin(conditions)]
    results = {}
    for model, df in d.groupby("model"):
        group = sorted(df.group_id.unique())
        assert len(group) == 19
        draws = np.random.default_rng(9001).integers(0,len(group),size=(5000,len(group)))
        freq = np.array([np.bincount(v,minlength=len(group)) for v in draws])
        q = np.vstack([np.ones(len(group)),freq])
        keys = pd.MultiIndex.from_product([conditions, [11,23,47], [101,202,303,404,505]])
        rates = {}
        for tp in ["G","M"]:
            t = df[df.pair_type.isin(["GM","MG"]) & (df.behavior_label == tp)]
            cnt = t.groupby(["condition","lm_seed","sample_seed","group_id"]).predicted_M.agg(["sum","size"])
            hits, total = [cnt[k].unstack().reindex(index=keys, columns=group).fillna(0).to_numpy()
                           for k in ["sum","size"]]
            assert (q @ total.T > 0).all()
            rates[tp] = ((q @ hits.T)/(q @ total.T)).reshape(-1,2,3,5).mean(axis=(2,3))
        rates["balanced_accuracy"] = (rates["M"] + 1 - rates["G"])/2
        results[model] = {}
        for k, values in rates.items():
            delta = values[:,1] - values[:,0]
            results[model][k] = dict(rho0=values[0,0], rho05=values[0,1], change=delta[0],
                unadjusted_ci95=np.quantile(delta[1:],[.025,.975]).tolist())
    return dict(holdout=coverage, matched_switching=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("esm2", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = {"units":"fractions, not percentages", "two_order":main_results(), "follow_up":follow_up(args.esm2)}
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
