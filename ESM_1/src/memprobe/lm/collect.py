"""Generate labels and extract activations from a separate prompt-only pass without answer tokens. Use the designated block hook and final valid prompt position. Store indexed shards with checkpoint and input lineage for restart checks."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..data.splits import load_prompts, split_manifest_hash
from ..labels import label_completion
from ..manifest import (IMPLEMENTATION_VERSION, EventLog, MemprobeError, atomic_save_npy, atomic_write_json,
                        atomic_write_jsonl, atomic_write_parquet, load_npy, read_json, read_jsonl, sha256_file,
                        sha256_json, sha256_text)
from ..paths import LMPaths, layer_tag
from .models import (adapter_hash, device, get_blocks, load_adapted, load_tokenizer, model_identity,
                     resolve_layer_index, torch_modules)


class ActivationHook:
    """Capture block or final norm output. Validate the first tuple element as the hidden tensor."""

    def __init__(self, module, name: str):
        self.name = name
        self.value = None
        self.handle = module.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        torch, _ = torch_modules()
        t = output[0] if isinstance(output, tuple) else output
        assert isinstance(t, torch.Tensor) and t.dim() == 3, f'Hook {self.name}: unexpected output {type(t)}'
        self.value = t.detach()

    def remove(self) -> None:
        self.handle.remove()


def last_nonpad_index(attention_mask) -> "np.ndarray":
    """Last attended position per row for left or right padding."""
    m = np.asarray(attention_mask)
    pos = np.arange(m.shape[1])[None, :]
    idx = np.where(m == 1, pos, -1).max(axis=1)
    if np.any(idx < 0):
        raise MemprobeError('Empty prompt (zero valid tokens)')
    return idx


def hook_specs(cfg: Config, model) -> list[dict]:
    blocks, norm, blocks_path, norm_path = get_blocks(cfg, model)
    n_layers = len(blocks)
    ex = cfg.model.extraction
    main = resolve_layer_index(cfg, n_layers, ex.layer)
    specs = []
    if ex.stage == "block_output_pre_final_norm":
        specs.append({"role": "main", "layer_index": main, "stage": ex.stage, "module_path": f"{blocks_path}.{main}"})
    else:
        if main != n_layers - 1:
            raise MemprobeError('post_final_norm requires the final layer')
        specs.append({"role": "main", "layer_index": main, "stage": ex.stage, "module_path": norm_path})
    for li in ex.extra_layers:
        li = resolve_layer_index(cfg, n_layers, li)
        if li == main and ex.stage == "block_output_pre_final_norm":
            continue
        specs.append({"role": "extra", "layer_index": li, "stage": "block_output_pre_final_norm",
                      "module_path": f"{blocks_path}.{li}"})
    for s in specs:
        s["tag"] = layer_tag(s["layer_index"], s["stage"])
        s.update({"token_policy": ex.token_policy, "storage_dtype": ex.storage_dtype, "n_layers": n_layers})
    return specs


def _generate_one(model, tok, prompt: str, gen_cfg, dev) -> dict:
    torch, _ = torch_modules()
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
    ids = enc["input_ids"].to(dev)
    att = enc["attention_mask"].to(dev)
    t0 = time.perf_counter()
    out = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=gen_cfg.max_new_tokens, do_sample=False,
                         num_beams=1, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    elapsed = (time.perf_counter() - t0) * 1000
    new = out[0, ids.shape[1]:].tolist()
    stop = "max_new_tokens"
    if tok.eos_token_id in new:
        new = new[:new.index(tok.eos_token_id)]
        stop = "eos"
    text = tok.decode(new, skip_special_tokens=False)
    if gen_cfg.stop_at_newline and "\n" in text:
        text = text.split("\n", 1)[0]
        stop = "newline"
    elif stop == "max_new_tokens" and len(new) < gen_cfg.max_new_tokens:
        stop = "eos"  # Early stop before EOS (padding)
    return {"raw_completion": text, "completion_token_ids": new, "stop_reason": stop, "elapsed_ms": round(elapsed, 2)}


def _extract_batch(model, tok, prompts: list[str], hooks: list[ActivationHook], dev) -> tuple[list[np.ndarray], list[int]]:
    torch, _ = torch_modules()
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    att = enc["attention_mask"]
    # Mask-based position_ids preserve single-example positions with left padding (SRS §10.2).
    pos = (att.cumsum(dim=1) - 1).clamp(min=0)
    with torch.inference_mode():
        model(input_ids=enc["input_ids"].to(dev), attention_mask=att.to(dev), position_ids=pos.to(dev))
    last = last_nonpad_index(enc["attention_mask"].numpy())
    outs = []
    for h in hooks:
        v = h.value
        rows = v[torch.arange(v.shape[0], device=v.device), torch.as_tensor(last, device=v.device)]
        outs.append(rows.float().cpu().numpy().astype(np.float32))  # Transfer immediately to CPU and release GPU references.
        h.value = None
    return outs, last.tolist()


def hook_audit(model, tok, prompt: str, specs: list[dict], hooks: list, dev) -> dict:
    """Compare hooks with output_hidden_states to document the extraction point independently of hidden_states[-1]."""
    torch, _ = torch_modules()
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
    with torch.inference_mode():
        out = model(input_ids=enc["input_ids"].to(dev), output_hidden_states=True)
    hs = out.hidden_states
    rec = {"n_hidden_states": len(hs), "layers": {}}
    for s, h in zip(specs, hooks):
        v = h.value[0, -1].float()
        diffs = {i: float((hs[i][0, -1].float() - v).abs().max()) for i in range(len(hs))}
        best = min(diffs, key=diffs.get)
        rec["layers"][s["tag"]] = {"stage": s["stage"], "module_path": s["module_path"],
                                   "matches_hidden_states_index": best if diffs[best] < 1e-4 else None,
                                   "diff_vs_hidden_states_last": diffs[len(hs) - 1],
                                   "note": 'hidden_states[-1] usually follows the final norm and should differ from the pre-norm hook'}
        h.value = None
    return rec


def collect(cfg: Config, lm_seed: int, split: str, ratio: float | None = None, epoch: int | None = None,
            resume: bool = True, dry_run: bool = False, log: EventLog | None = None, limit: int | None = None) -> dict:
    if cfg.model.source != "simulated":
        torch, _ = torch_modules()
    lp = LMPaths(cfg, lm_seed, ratio, epoch)
    lp.require_setting()
    rows = load_prompts(cfg, split)
    if limit:
        keep = sorted({r["pair_id"] for r in rows})[:limit]
        rows = [r for r in rows if r["pair_id"] in set(keep)]
    rows.sort(key=lambda r: r["row_uid"])  # Fix sorting before extraction (SRS §18.2).
    work = lp.collect_work(split)
    log = log or EventLog(work.parent / "events.jsonl")
    shard_rows = cfg.model.extraction.shard_rows
    n_shards = (len(rows) + shard_rows - 1) // shard_rows
    plan = {"split": split, "rows": len(rows), "shards": n_shards, "lm_seed": lm_seed, "lm_tag": lp.lm_tag,
            "adapter": str(lp.adapter()), "labels_out": str(lp.labels(split))}
    if dry_run:
        log.log("collect_dry_run", **plan)
        return plan
    if cfg.model.source == "simulated":
        from .simulate import simulate_collect
        return simulate_collect(cfg, lm_seed, split, lp, log)
    adir = lp.adapter()
    if not (adir / "adapter_model.safetensors").exists():
        raise MemprobeError(f'Missing adapter {adir}. Run train-lm first.')
    tok = load_tokenizer(cfg)
    model = load_adapted(cfg, adir)
    dev = device()
    ident = model_identity(cfg, model, tok)
    specs = hook_specs(cfg, model)
    cache_key = {"model_revision": ident["resolved_revision"], "adapter_sha256": adapter_hash(adir),
                 "tokenizer_sha256": ident["tokenizer_sha256"],
                 "prompt_sha256": sha256_text("".join(r["prompt_sha256"] for r in rows)),
                 "split_manifest_sha256": split_manifest_hash(cfg),
                 "hook_spec": sha256_json(specs), "inference_dtype": cfg.model.dtype,
                 "generation": cfg.generation.model_dump(mode="json"),
                 "padding_side": cfg.model.extraction.padding_side, "batch_size": cfg.model.extraction.batch_size,
                 "implementation_version": IMPLEMENTATION_VERSION}
    key_path = work / "cache_key.json"
    if key_path.exists():
        if sha256_json(read_json(key_path)) != sha256_json(cache_key):
            old = read_json(key_path)
            diff = sorted(k for k in cache_key if old.get(k) != cache_key[k])
            raise MemprobeError(f'Activation cache key mismatch {diff}. Cannot reuse {work} (TEST-16). '
                                'Change run settings if the model or adapter changed.')
        if not resume:
            raise MemprobeError(f'Existing collection at {work}. Use --resume.')
    else:
        atomic_write_json(key_path, cache_key)
    hooks_by_tag = {}
    _, norm, _, _ = get_blocks(cfg, model)
    blocks, *_ = get_blocks(cfg, model)
    for s in specs:
        mod = norm if s["stage"] == "post_final_norm" else blocks[s["layer_index"]]
        hooks_by_tag[s["tag"]] = ActivationHook(mod, s["tag"])
    hooks = [hooks_by_tag[s["tag"]] for s in specs]
    audit_path = work / "hook_audit.json"
    if not audit_path.exists() and rows:
        atomic_write_json(audit_path, hook_audit(model, tok, rows[0]["prompt"], specs, hooks, dev))
    bs = cfg.model.extraction.batch_size
    t_start = time.time()
    is_test = split == "probe_test"
    try:
        for si in range(n_shards):
            done_marker = work / f"shard_{si:05d}.done.json"
            if done_marker.exists():
                continue
            part = rows[si * shard_rows:(si + 1) * shard_rows]
            label_rows = []
            for r in part:
                g = _generate_one(model, tok, r["prompt"], cfg.generation, dev)
                beh, norm_txt, o_reason = label_completion(g["raw_completion"], r["memorized_answer"],
                                                           r["context_answer"], g["stop_reason"])
                label_rows.append({
                    "row_uid": r["row_uid"], "pair_id": r["pair_id"], "variant_id": r["variant_id"],
                    "lm_seed": lm_seed, "checkpoint_hash": cache_key["adapter_sha256"],
                    "prompt_sha256": r["prompt_sha256"], "raw_completion": g["raw_completion"],
                    "normalized_completion": norm_txt, "completion_token_ids": g["completion_token_ids"],
                    "behavior_label": beh.value, "o_reason": o_reason, "stop_reason": g["stop_reason"],
                    "generation_config_hash": sha256_json(cfg.generation.model_dump(mode="json")),
                    "elapsed_ms": g["elapsed_ms"]})
            acts: dict[str, list[np.ndarray]] = {s["tag"]: [] for s in specs}
            last_idx: list[int] = []
            for bi in range(0, len(part), bs):
                chunk = part[bi:bi + bs]
                outs, last = _extract_batch(model, tok, [r["prompt"] for r in chunk], hooks, dev)
                for s, o in zip(specs, outs):
                    acts[s["tag"]].append(o)
                last_idx.extend(last)
            shard_hashes = {}
            for s in specs:
                arr = np.concatenate(acts[s["tag"]], axis=0)
                if not np.all(np.isfinite(arr)):
                    raise MemprobeError(f"Nonfinite activation (shard {si}, {s['tag']})")
                p = work / s["tag"] / f"shard_{si:05d}.npy"
                atomic_save_npy(p, arr)
                shard_hashes[s["tag"]] = sha256_file(p)
            lp_path = work / f"labels_{si:05d}.jsonl"
            atomic_write_jsonl(lp_path, label_rows)
            atomic_write_json(done_marker, {"shard": si, "rows": [r["row_uid"] for r in part],
                                            "last_token_index": last_idx, "npy_sha256": shard_hashes,
                                            "labels_sha256": sha256_file(lp_path)})
            prog = {"shard": si + 1, "of": n_shards, "rows_done": min((si + 1) * shard_rows, len(rows)),
                    "elapsed_s": round(time.time() - t_start, 1)}
            if torch.cuda.is_available():  # noqa: F821
                prog["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
            log.log("collect_progress", split=split, **prog)
    finally:
        for h in hooks:
            h.remove()
    return finalize_collect(cfg, lp, split, rows, specs, cache_key, ident, log, quiet=is_test)


def finalize_collect(cfg: Config, lp: LMPaths, split: str, rows: list[dict], specs: list[dict], cache_key: dict,
                     ident: dict, log: EventLog, quiet: bool) -> dict:
    work = lp.collect_work(split)
    shard_rows = cfg.model.extraction.shard_rows
    n_shards = (len(rows) + shard_rows - 1) // shard_rows
    all_labels = []
    index_rows = {s["tag"]: [] for s in specs}
    for si in range(n_shards):
        marker = read_json(work / f"shard_{si:05d}.done.json")
        lab = read_jsonl(work / f"labels_{si:05d}.jsonl")
        if sha256_file(work / f"labels_{si:05d}.jsonl") != marker["labels_sha256"]:
            raise MemprobeError(f'Shard {si} label hash mismatch')
        all_labels.extend(lab)
        for s in specs:
            p = work / s["tag"] / f"shard_{si:05d}.npy"
            if sha256_file(p) != marker["npy_sha256"][s["tag"]]:
                raise MemprobeError(f'Shard {si} activation hash mismatch')
            for off, uid in enumerate(marker["rows"]):
                r = rows[si * shard_rows + off]
                assert r["row_uid"] == uid
                index_rows[s["tag"]].append({
                    "row_uid": uid, "pair_id": r["pair_id"], "variant_id": r["variant_id"], "lm_seed": lp.seed,
                    "split": split, "checkpoint_hash": cache_key["adapter_sha256"],
                    "tokenizer_hash": cache_key["tokenizer_sha256"], "prompt_sha256": r["prompt_sha256"],
                    "hook_spec_hash": cache_key["hook_spec"],
                    "shard_path": (Path("..") / "_work" / s["tag"] / f"shard_{si:05d}.npy").as_posix(),
                    "row_offset": off, "hidden_dim": ident["hidden_dim"], "storage_dtype": "float32",
                    "last_token_index": marker["last_token_index"][off]})
    uids = [r["row_uid"] for r in all_labels]
    if len(uids) != len(set(uids)) or sorted(uids) != sorted(r["row_uid"] for r in rows):
        raise MemprobeError('Missing or duplicate label row UID')
    atomic_write_jsonl(lp.labels(split), all_labels)
    for s in specs:
        d = lp.act_dir(split, s["tag"])
        atomic_write_parquet(d / "index.parquet", pd.DataFrame(index_rows[s["tag"]]))
        atomic_write_json(d / "manifest.json", {**{k: s[k] for k in ("module_path", "layer_index", "stage",
                                                                         "token_policy", "storage_dtype", "role")},
                                                "hidden_dim": ident["hidden_dim"], "cache_key": cache_key,
                                                "model_identity": ident})
    summary = {"split": split, "rows": len(all_labels), "labels": str(lp.labels(split)),
               "layers": [s["tag"] for s in specs]}
    if not quiet:  # Withhold test output distributions (SRS §8.2).
        from collections import Counter
        summary["behavior_counts"] = dict(Counter(r["behavior_label"] for r in all_labels))
        summary["o_reasons"] = dict(Counter(r["o_reason"] for r in all_labels if r["o_reason"]))
    log.log("collect_done", **{k: v for k, v in summary.items() if not isinstance(v, list)})
    return summary


def load_activations(lp: LMPaths, split: str, tag: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Read shards with allow_pickle=False and return the index and matrix in row_uid order."""
    d = lp.act_dir(split, tag)
    idx = pd.read_parquet(d / "index.parquet")
    mats = []
    cache: dict[str, np.ndarray] = {}
    for sp, off in zip(idx["shard_path"], idx["row_offset"]):
        if sp not in cache:
            cache[sp] = load_npy((d / sp).resolve())
        mats.append(cache[sp][off])
    X = np.stack(mats).astype(np.float64) if mats else np.zeros((0, 0))
    return idx, X
