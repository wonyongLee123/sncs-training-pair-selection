"""Descriptive pair-type composition of the probe pool and of training sets A and C.

Reads only probe-pool prompts, probe-pool behavioral labels, and the stored
training-set selections. It never opens test, calibration, or tuning labels,
activations, probe scores, or predictions, and fits nothing.

usage: python pair_type_distribution.py [project_root]   (default: two levels above this file)
Writes pair_type_distribution.json next to this file. In the public release the inputs
(prompts, behavioral labels, selection parquet files) are not shipped and must be regenerated.
"""
from itertools import combinations
from pathlib import Path
import json
import math
import random
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1]
PROMPTS = ROOT / "data/prompts/context/e71f84ab1056/probe_pool.jsonl"
MODELS = {
    "Pythia-1.4B": ("data/labels/pythia-1-4b__58c11a73c6/r0.3_e1", "runs/confirmatory_v1/pythia-1-4b__58c11a73c6/r0.3_e1"),
    "OLMo-2": ("data/labels/olmo2-1b__7c187bc2f5/r0.3_e1", "runs/journal_olmo2_v1/olmo2-1b__7c187bc2f5/r0.3_e1"),
    "Pythia-410M": ("data/labels/pythia-410m__ca8430380d/r0.3_e1", "runs/journal_pythia410m_v1/pythia-410m__ca8430380d/r0.3_e1"),
}
SEEDS = [11, 23, 47]
PERMUTATIONS = 200
CATEGORICAL = ["target_name", "memorized_answer", "context_answer", "group_id"]


def read_jsonl(path, fields):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            rows.append({k: rec[k] for k in fields})
    return pd.DataFrame(rows)


def pair_features():
    rows = read_jsonl(PROMPTS, ["pair_id", "variant_id", "facts", "fact_order", "roles", "target_name",
                                "memorized_answer", "context_answer", "num_facts", "presence_condition", "group_id"])
    spans = []
    for r in rows.itertuples():
        # facts[0:3] are the inference chain: target-category, other-member-category, other-member-color.
        target, other = r.roles["T"], r.roles["E"]
        assert r.facts[0].startswith(target + " ") and r.facts[1].startswith(other + " ") and r.facts[2] == f"{other} is {r.context_answer}.", r.pair_id
        pos = [r.fact_order.index(j) for j in range(3)]
        spans.append((max(pos) - min(pos)) / (r.num_facts - 1))
    rows["chain_span"] = spans
    per_pair = rows.groupby("pair_id").agg(
        chain_span=("chain_span", "mean"), target_name=("target_name", "first"),
        memorized_answer=("memorized_answer", "first"), context_answer=("context_answer", "first"),
        num_facts=("num_facts", "first"), presence_condition=("presence_condition", "first"),
        group_id=("group_id", "first"), n_variants=("variant_id", "count"))
    assert (per_pair.n_variants == 2).all()
    return per_pair.drop(columns="n_variants")


def pair_types(label_dir, seed):
    labels = read_jsonl(Path(label_dir) / f"seed_{seed}" / "probe_pool.jsonl", ["pair_id", "variant_id", "behavior_label"])
    wide = labels.pivot(index="pair_id", columns="variant_id", values="behavior_label")
    code = wide[0] + wide[1]
    return code.map(lambda c: "S" if c in ("MG", "GM") else c if c in ("MM", "GG") else None).dropna()


def dist(series):
    return series.value_counts(normalize=True)


def tvd(a, b):
    p, q = dist(a), dist(b)
    return 0.5 * p.sub(q, fill_value=0).abs().sum()


def effective_number(series):
    p = dist(series)
    return math.exp(-(p * p.map(math.log)).sum())


def tvd_reference(a, b, rng):
    pooled = pd.concat([a, b]).tolist()
    total = 0.0
    for _ in range(PERMUTATIONS):
        rng.shuffle(pooled)
        total += tvd(pd.Series(pooled[:len(a)]), pd.Series(pooled[len(a):]))
    return total / PERMUTATIONS


def summary(frame):
    return {
        "n_pairs": int(len(frame)),
        "present": float((frame.presence_condition == "present").mean()),
        "absent": float((frame.presence_condition == "absent").mean()),
        "not_applicable": float((frame.presence_condition == "not_applicable").mean()),
        "mean_num_facts": float(frame.num_facts.mean()),
        "mean_chain_span": float(frame.chain_span.mean()),
        "effective_target_names": float(effective_number(frame.target_name)),
    }


def seed_mean(dicts):
    return {k: sum(d[k] for d in dicts) / len(dicts) for k in dicts[0]}


def main():
    feats = pair_features()
    rng = random.Random(20261023)
    out = {"notes": "Descriptive statistics; LM seeds weighted equally. TVD = total variation distance; "
                    "reference = mean TVD after randomly reassigning the pooled pairs to groups of the same sizes."}
    for model, (label_dir, run_dir) in MODELS.items():
        pool = {t: [] for t in ("S", "MM", "GG")}
        counts = {}
        for seed in SEEDS:
            types = pair_types(ROOT / label_dir, seed)
            frame = feats.join(types.rename("type"), how="inner")
            counts[seed] = {t: int((frame.type == t).sum()) for t in ("MM", "GG", "S")}
            switching = frame[frame.type == "S"]
            for t in ("S", "MM", "GG"):
                part = frame[frame.type == t]
                row = summary(part)
                if t != "S":
                    for col in CATEGORICAL:
                        row[f"tvd_vs_switching_{col}"] = float(tvd(part[col], switching[col]))
                        row[f"tvd_reference_{col}"] = float(tvd_reference(part[col], switching[col], rng))
                pool[t].append(row)
        sets = {"A": [], "C": []}
        tvd_ac, tvd_aa = [], []
        for seed in SEEDS:
            chosen = {}
            for sel in sorted((ROOT / run_dir / f"seed_{seed}").glob("sel_*")):
                for cond in ("A", "C"):
                    ids = pd.read_parquet(sel / "selection" / cond / "selection.parquet").pair_id
                    frame = feats.loc[ids]
                    assert len(frame) == 512
                    sets[cond].append(summary(frame))
                    chosen[(sel.name, cond)] = frame
                tvd_ac.append(float(tvd(chosen[(sel.name, "A")].target_name, chosen[(sel.name, "C")].target_name)))
            a_sets = [v for (s, c), v in chosen.items() if c == "A"]
            tvd_aa.extend(float(tvd(x.target_name, y.target_name)) for x, y in combinations(a_sets, 2))
        out[model] = {
            "pool_counts_by_seed": counts,
            "pool": {t: seed_mean(rows) for t, rows in pool.items()},
            "training_sets": {cond: seed_mean(rows) for cond, rows in sets.items()},
            "training_target_name_tvd_A_vs_C": sum(tvd_ac) / len(tvd_ac),
            "training_target_name_tvd_A_vs_A": sum(tvd_aa) / len(tvd_aa),
        }
    (HERE / "pair_type_distribution.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for model in MODELS:
        print(model, json.dumps(out[model]["pool_counts_by_seed"]))


if __name__ == "__main__":
    main()
