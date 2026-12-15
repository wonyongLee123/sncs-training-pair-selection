"""A4 GPU inference. Reuse the Pythia-1.4B adapters for each new problem and order. Apply the original greedy generation, normalization and M/G/O rules and capture final-block activations before final normalization."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--config", default="configs/confirmatory.yaml")
ap.add_argument("--lm-seed", type=int, default=None)
ap.add_argument("--data", default=None)
ap.add_argument("--no-prereg", action="store_true", help='Small-model or simulation checks only')
args = ap.parse_args()
ROOT = Path(args.root).resolve()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from memprobe.config import load_config  # noqa: E402
from memprobe.data.splits import DataPaths  # noqa: E402
from memprobe.labels import label_completion  # noqa: E402
from memprobe.lm.collect import ActivationHook, _extract_batch, _generate_one, hook_audit, hook_specs  # noqa: E402
from memprobe.lm.models import adapter_hash, device, get_blocks, load_adapted, load_tokenizer, model_identity  # noqa: E402
from memprobe.manifest import (IMPLEMENTATION_VERSION, MemprobeError, atomic_save_npy, atomic_write_json,  # noqa: E402
                               atomic_write_jsonl, atomic_write_parquet, read_json, read_jsonl, sha256_file,
                               sha256_json)
from memprobe.paths import LMPaths  # noqa: E402
from memprobe_journal import prereg  # noqa: E402

SCRIPT = Path(__file__).resolve()
cfg = load_config(ROOT / args.config)
if args.no_prereg:
    if cfg.model.source == "huggingface":
        raise MemprobeError('Use --no-prereg only for small-model or simulation checks.')
else:
    prereg.verify(ROOT, "A4", [SCRIPT])
DATA = Path(args.data) if args.data else ROOT / "data" / "journal_A4" / DataPaths(cfg).key
man = read_json(DATA / "manifest.json")
if sha256_file(DATA / "problems.jsonl") != man["file_sha256"]:
    raise MemprobeError('A4 problem file hash differs from manifest.')
rows = sorted(read_jsonl(DATA / "problems.jsonl"), key=lambda r: r["row_uid"])
SHARD = cfg.model.extraction.shard_rows
seeds = [args.lm_seed] if args.lm_seed is not None else list(cfg.seeds.lm)
import torch  # noqa: E402

t0 = time.time()
for r in seeds:
    lp = LMPaths(cfg, r)
    base = ROOT / "artifacts" / "journal_A4" / cfg.model_key() / lp.lm_tag / f"seed_{r}"
    work = base / "_work"
    if (base / "manifest.json").exists():
        print(f'seed {r}: already complete ({base})', flush=True)
        continue
    tok = load_tokenizer(cfg)
    model = load_adapted(cfg, lp.adapter())
    dev = device()
    ident = model_identity(cfg, model, tok)
    specs = [s for s in hook_specs(cfg, model) if s["role"] == "main"]
    key = {"model_revision": ident["resolved_revision"], "adapter_sha256": adapter_hash(lp.adapter()),
           "tokenizer_sha256": ident["tokenizer_sha256"], "problems_sha256": man["file_sha256"],
           "hook_spec": sha256_json(specs), "inference_dtype": cfg.model.dtype,
           "generation": cfg.generation.model_dump(mode="json"),
           "padding_side": cfg.model.extraction.padding_side, "batch_size": 1,
           "implementation_version": IMPLEMENTATION_VERSION}
    if (work / "cache_key.json").exists():
        if sha256_json(read_json(work / "cache_key.json")) != sha256_json(key):
            raise MemprobeError(f'A4 collection cache key mismatch: {work}. Cannot reuse prior outputs.')
    else:
        atomic_write_json(work / "cache_key.json", key)
    blocks, *_ = get_blocks(cfg, model)
    hook = ActivationHook(blocks[specs[0]["layer_index"]], specs[0]["tag"])
    try:
        if not (work / "hook_audit.json").exists():
            atomic_write_json(work / "hook_audit.json", hook_audit(model, tok, rows[0]["prompt"], specs, [hook], dev))
        n_sh = (len(rows) + SHARD - 1) // SHARD
        for si in range(n_sh):
            done = work / f"shard_{si:05d}.done.json"
            if done.exists():
                continue
            part = rows[si * SHARD:(si + 1) * SHARD]
            labs, acts, last = [], [], []
            for x in part:
                g = _generate_one(model, tok, x["prompt"], cfg.generation, dev)
                beh, norm_txt, o_reason = label_completion(g["raw_completion"], x["memorized_answer"],
                                                           x["context_answer"], g["stop_reason"])
                labs.append({"row_uid": x["row_uid"], "problem_id": x["problem_id"], "order_id": x["order_id"],
                             "lm_seed": r, "checkpoint_hash": key["adapter_sha256"],
                             "prompt_sha256": x["prompt_sha256"], "raw_completion": g["raw_completion"],
                             "normalized_completion": norm_txt, "behavior_label": beh.value, "o_reason": o_reason,
                             "stop_reason": g["stop_reason"]})
                out, li = _extract_batch(model, tok, [x["prompt"]], [hook], dev)
                acts.append(out[0])
                last.extend(li)
            arr = np.concatenate(acts, axis=0)
            if not np.all(np.isfinite(arr)):
                raise MemprobeError(f'Nonfinite activations (shard {si})')
            atomic_save_npy(work / f"shard_{si:05d}.npy", arr)
            atomic_write_jsonl(work / f"labels_{si:05d}.jsonl", labs)
            atomic_write_json(done, {"shard": si, "rows": [x["row_uid"] for x in part], "last_token_index": last,
                                     "npy_sha256": sha256_file(work / f"shard_{si:05d}.npy"),
                                     "labels_sha256": sha256_file(work / f"labels_{si:05d}.jsonl")})
            print(f"  seed {r} shard {si + 1}/{n_sh} ({time.time() - t0:.0f}s)", flush=True)
    finally:
        hook.remove()
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    all_labs, idx = [], []
    for si in range((len(rows) + SHARD - 1) // SHARD):
        mk = read_json(work / f"shard_{si:05d}.done.json")
        if sha256_file(work / f"shard_{si:05d}.npy") != mk["npy_sha256"] or \
                sha256_file(work / f"labels_{si:05d}.jsonl") != mk["labels_sha256"]:
            raise MemprobeError(f'Shard {si} hash mismatch')
        all_labs += read_jsonl(work / f"labels_{si:05d}.jsonl")
        idx += [{"row_uid": u, "shard_path": f"_work/shard_{si:05d}.npy", "row_offset": o,
                 "last_token_index": mk["last_token_index"][o]} for o, u in enumerate(mk["rows"])]
    if [x["row_uid"] for x in all_labs] != [x["row_uid"] for x in rows]:
        raise MemprobeError('Missing or misordered A4 label row_uid')
    atomic_write_jsonl(base / "labels.jsonl", all_labs)
    atomic_write_parquet(base / "index.parquet", pd.DataFrame(idx))
    atomic_write_json(base / "manifest.json", {"cache_key": key, "model_identity": ident, "hook": specs[0],
                                               "n_rows": len(rows), "data_manifest": man["file_sha256"]})
    prereg.log(ROOT, "A4", "collected", lm_seed=r, n_rows=len(rows), adapter_sha256=key["adapter_sha256"])
    print(f"seed {r}: done ({time.time() - t0:.0f}s)", flush=True)
