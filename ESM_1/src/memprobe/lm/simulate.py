"""Generate synthetic labels and features to exercise selection, fitting, calibration, evaluation and reporting without a GPU. Exclude simulations from empirical LM results."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config
from ..data.splits import load_prompts, split_manifest_hash
from ..manifest import (IMPLEMENTATION_VERSION, EventLog, atomic_save_npy, atomic_write_json, atomic_write_jsonl,
                        atomic_write_parquet, derive_seed, sha256_json)
from ..paths import LMPaths, layer_tag

DEFAULT_SIM = {"hidden_dim": 32, "condition": "failure", "noise": 0.3, "retain_scale": 1.0, "nuisance_scale": 1.0,
               "type_probs": {"MM": 0.2, "GG": 0.3, "MG": 0.15, "GM": 0.15, "OX": 0.2}}


def sim_params(cfg: Config) -> dict:
    p = dict(DEFAULT_SIM)
    p.update(cfg.model.simulation or {})
    return p


def simulate_collect(cfg: Config, lm_seed: int, split: str, lp: LMPaths, log: EventLog) -> dict:
    P = sim_params(cfg)
    D = int(P["hidden_dim"])
    rng_dirs = np.random.default_rng(derive_seed("sim-dirs", cfg.model.id))
    Q, _ = np.linalg.qr(rng_dirs.normal(size=(D, 4)))
    e_T, e_R_orth, e_Q, e_O = Q[:, 0], Q[:, 1], Q[:, 2], Q[:, 3]
    e_R = e_T if P["condition"] == "success" else e_R_orth
    rows = sorted(load_prompts(cfg, split), key=lambda r: r["row_uid"])
    by_pair: dict[str, list[dict]] = {}
    for r in rows:
        by_pair.setdefault(r["pair_id"], []).append(r)
    types = list(P["type_probs"])
    probs = np.array([P["type_probs"][t] for t in types], float)
    probs /= probs.sum()
    ckpt = "simulated:" + sha256_json({"p": P, "seed": lm_seed, "model": cfg.model.id})[:16]
    labels, acts, extra = {}, {}, {}
    for pid, rs in by_pair.items():
        rng = np.random.default_rng(derive_seed("sim", cfg.model.id, lm_seed, pid))
        t = types[int(rng.choice(len(types), p=probs))]
        if t == "OX":
            t = str(rng.choice(["OO", "MO", "OM", "GO", "OG"]))
        q = float(rng.choice([-1.0, 1.0])) * P["nuisance_scale"]
        l0, l1 = t[0], t[1]
        for r in rs:
            lab = l0 if r["variant_id"] == 0 else l1
            if "O" not in t:
                y0, y1 = (1 if l0 == "M" else -1), (1 if l1 == "M" else -1)
                u, v = (y0 + y1) / 2, (y0 - y1) / 2
                c = u * e_R * P["retain_scale"] + q * e_Q
                d = v * e_T
                h = c + d if r["variant_id"] == 0 else c - d
            else:
                if lab == "O":
                    h = e_O + q * e_Q
                else:
                    h = (1 if lab == "M" else -1) * e_R + q * e_Q
            h = h + rng.normal(0, P["noise"], D)
            acts[r["row_uid"]] = h.astype(np.float32)
            extra[r["row_uid"]] = (0.5 * h + rng.normal(0, P["noise"], D)).astype(np.float32)
            ans = {"M": r["memorized_answer"], "G": r["context_answer"], "O": "unknown"}[lab]
            labels[r["row_uid"]] = {
                "row_uid": r["row_uid"], "pair_id": pid, "variant_id": r["variant_id"], "lm_seed": lm_seed,
                "checkpoint_hash": ckpt, "prompt_sha256": r["prompt_sha256"], "raw_completion": " " + ans,
                "normalized_completion": ans, "completion_token_ids": [], "behavior_label": lab,
                "o_reason": "other_answer" if lab == "O" else None, "stop_reason": "eos",
                "generation_config_hash": "simulated", "elapsed_ms": 0.0, "simulated": True}
    uids = [r["row_uid"] for r in rows]
    atomic_write_jsonl(lp.labels(split), [labels[u] for u in uids])
    cache_key = {"model_revision": "simulated", "adapter_sha256": ckpt, "tokenizer_sha256": "simulated",
                 "hook_spec": "simulated", "split_manifest_sha256": split_manifest_hash(cfg),
                 "implementation_version": IMPLEMENTATION_VERSION, "simulation": P}
    for role, tag_layer, store in (("main", D - 1, acts), ("extra", 0, extra)):
        tag = layer_tag(1 if role == "main" else 0, "block_output_pre_final_norm")
        d = lp.act_dir(split, tag)
        arr = np.stack([store[u] for u in uids])
        atomic_save_npy(d / "shard_00000.npy", arr)
        idx = pd.DataFrame({"row_uid": uids, "pair_id": [labels[u]["pair_id"] for u in uids],
                            "variant_id": [labels[u]["variant_id"] for u in uids], "lm_seed": lm_seed,
                            "split": split, "checkpoint_hash": ckpt, "tokenizer_hash": "simulated",
                            "prompt_sha256": [labels[u]["prompt_sha256"] for u in uids], "hook_spec_hash": "simulated",
                            "shard_path": "shard_00000.npy", "row_offset": np.arange(len(uids)), "hidden_dim": D,
                            "storage_dtype": "float32", "last_token_index": -1})
        atomic_write_parquet(d / "index.parquet", idx)
        atomic_write_json(d / "manifest.json", {"role": role, "module_path": "simulated", "layer_index": tag_layer,
                                                "stage": "block_output_pre_final_norm",
                                                "token_policy": "last_nonpad_prompt_token",
                                                "storage_dtype": "float32", "hidden_dim": D, "cache_key": cache_key,
                                                "model_identity": {"simulated": True}})
    from collections import Counter
    summary = {"split": split, "rows": len(uids), "simulated": True}
    if split != "probe_test":
        summary["behavior_counts"] = dict(Counter(v["behavior_label"] for v in labels.values()))
    log.log("collect_done_simulated", **{k: v for k, v in summary.items() if not isinstance(v, dict)})
    return summary
