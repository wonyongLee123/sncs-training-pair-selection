"""A4-2. Generate 2,000 new original problems from 19 test groups using the same generator, oracle and q=2·na/(1+na). Exclude present twins. Keep original orders 0 and 1 and draw orders 2–5 with at least half the positions changed relative to every accepted order. Reject overlaps with the seven existing splits by pair, origin, facts and question, or prompt hash. Use the derived journal-A4-generate seed and preserve existing outputs."""
from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--config", default="configs/confirmatory.yaml")
ap.add_argument("--k", type=int, default=6)
ap.add_argument("--n-problems", type=int, default=2000)
ap.add_argument("--out", default=None)
args = ap.parse_args()
ROOT = Path(args.root).resolve()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from memprobe.config import load_config  # noqa: E402
from memprobe.data.splits import SPLITS, DataPaths, load_prompts  # noqa: E402
from memprobe.manifest import (MemprobeError, atomic_write_json, atomic_write_jsonl, derive_seed, read_json,  # noqa: E402
                               sha256_file, sha256_json, sha256_text)
from memprobe.tasks import get_task  # noqa: E402
from memprobe.tasks.context import render_prompt  # noqa: E402
from memprobe_journal.common import now  # noqa: E402

cfg = load_config(ROOT / args.config)
K, NP = args.k, args.n_problems
dp = DataPaths(cfg)
OUT = Path(args.out) if args.out else ROOT / "data" / "journal_A4" / dp.key
if (OUT / "manifest.json").exists():
    raise MemprobeError(f"{OUT / 'manifest.json'} exists. Preserving generated data.")
task = get_task(cfg.data.task)
vocab = read_json(dp.vocab)
man = read_json(dp.split_manifest)
fam_all = {f["family_id"]: f for f in task.enumerate_families(vocab, tuple(cfg.data.fact_count_range))}
test_fams = [fam_all[f] for f in man["splits"]["probe_test"]["families"]]
app = [f for f in test_fams if f["presence_applicable"]]
na_fams = [f for f in test_fams if not f["presence_applicable"]]
na = man["target_not_applicable_fraction"]
q_na = 2 * na / (1 + na)

seen = {"pair_id": set(), "origin_id": set(), "facts_query": set(), "prompt_sha256": set()}
for sp in SPLITS:
    for r in load_prompts(cfg, sp):
        seen["pair_id"].add(r["pair_id"])
        seen["origin_id"].add(r["origin_id"])
        seen["facts_query"].add(sha256_json({"facts": sorted(r["facts"]), "q": r["query"]}))
        seen["prompt_sha256"].add(r["prompt_sha256"])
existing_counts = {k: len(v) for k, v in seen.items()}

seed = derive_seed("journal-A4-generate", cfg.seeds.data, dp.key, K, NP)
rng = np.random.default_rng(seed)
rows, disc, n_done, tries = [], Counter(), 0, 0
diffs_min = []
while n_done < NP:
    tries += 1
    if tries > NP * 50 + 1000:
        raise MemprobeError(f'Failed to generate {NP} unique problems (completed {n_done}).')
    use_na = bool(na_fams) and (not app or rng.random() < q_na)
    fam = na_fams[int(rng.integers(len(na_fams)))] if use_na else app[int(rng.integers(len(app)))]
    gen, d = task.generate_origin(fam, vocab, rng, "a4_orders", not use_na, cfg.data.min_order_diff_fraction,
                                  cfg.data.generator_version, cfg.seeds.data)
    disc.update(d)
    base = [r for r in gen if r["presence_condition"] != "present"]
    assert len(base) == 2 and {r["variant_id"] for r in base} == {0, 1}
    r0, r1 = sorted(base, key=lambda r: r["variant_id"])
    fq = sha256_json({"facts": sorted(r0["facts"]), "q": r0["query"]})
    if r0["pair_id"] in seen["pair_id"] or r0["origin_id"] in seen["origin_id"] or fq in seen["facts_query"]:
        disc["overlap_existing_or_duplicate"] += 1
        continue
    n = r0["num_facts"]
    need = max(int(math.ceil(cfg.data.min_order_diff_fraction * n)), 1)
    perms = [list(r0["fact_order"]), list(r1["fact_order"])]
    for _ in range(10000):
        if len(perms) == K:
            break
        p = rng.permutation(n).tolist()
        if all(sum(a != b for a, b in zip(p, q)) >= need for q in perms):
            perms.append(p)
    if len(perms) < K:
        disc["order_search_failed"] += 1
        continue
    prompts = [render_prompt([r0["facts"][i] for i in p], r0["query"]) for p in perms]
    assert prompts[0] == r0["prompt"] and prompts[1] == r1["prompt"]  # Orders 0 and 1 are the original generator orders.
    shas = [sha256_text(p) for p in prompts]
    if any(s in seen["prompt_sha256"] for s in shas) or any(len(p) > cfg.data.max_prompt_chars for p in prompts):
        disc["prompt_overlap_or_too_long"] += 1
        continue
    if task.oracle(r0["facts"], r0["query"], vocab) != r0["context_answer"]:
        raise MemprobeError('Oracle mismatch')
    md = min(sum(a != b for a, b in zip(perms[i], perms[j])) for i in range(K) for j in range(i + 1, K))
    diffs_min.append(md / n)
    for k, (p, pr, sh) in enumerate(zip(perms, prompts, shas)):
        rows.append({"schema_version": "1.0", "task_id": r0["task_id"], "problem_id": r0["pair_id"],
                     "row_uid": f"{r0['pair_id']}_k{k}", "order_id": k, "group_id": "g_" + fam["family_id"][2:],
                     "semantic_family_id": fam["family_id"], "origin_id": r0["origin_id"],
                     "presence_condition": r0["presence_condition"], "prompt": pr, "prompt_sha256": sh,
                     "facts": r0["facts"], "fact_order": p, "query": r0["query"], "target_name": r0["target_name"],
                     "memorized_answer": r0["memorized_answer"], "context_answer": r0["context_answer"],
                     "num_facts": n, "structure": r0["structure"], "min_pairwise_positions_changed": md,
                     "generator_version": cfg.data.generator_version})
    seen["pair_id"].add(r0["pair_id"])
    seen["origin_id"].add(r0["origin_id"])
    seen["facts_query"].add(fq)
    seen["prompt_sha256"].update(shas)
    n_done += 1

rows.sort(key=lambda r: r["row_uid"])
atomic_write_jsonl(OUT / "problems.jsonl", rows)
v0 = [r for r in rows if r["order_id"] == 0]
manifest = {"created": now(), "spec": "§A4-2", "data_key": dp.key, "K": K, "n_problems": NP, "n_rows": len(rows),
            "seed": seed, "source_families": "probe_test", "n_groups": len({r["group_id"] for r in v0}),
            "presence_counts": dict(Counter(r["presence_condition"] for r in v0)),
            "group_counts": dict(Counter(r["group_id"] for r in v0)),
            "num_facts_counts": dict(Counter(r["num_facts"] for r in v0)),
            "min_pairwise_diff_fraction": {"min": float(np.min(diffs_min)), "mean": float(np.mean(diffs_min))},
            "required_diff_fraction": cfg.data.min_order_diff_fraction, "q_not_applicable": q_na,
            "existing_items_checked": existing_counts, "discards": dict(disc), "tries": tries,
            "file": (OUT / "problems.jsonl").relative_to(ROOT).as_posix() if OUT.is_relative_to(ROOT) else str(OUT),
            "file_sha256": sha256_file(OUT / "problems.jsonl")}
atomic_write_json(OUT / "manifest.json", manifest)
print({k: manifest[k] for k in ("n_problems", "n_rows", "n_groups", "presence_counts", "min_pairwise_diff_fraction",
                                "discards")})
