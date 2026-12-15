"""Train LoRA adapters with answer-only loss and checkpoints. Keep M/G branch assignment in metadata and never expose it in the prompt. Support restart from saved optimizer state."""
from __future__ import annotations

import math
import random
import time
import numpy as np

from ..config import Config
from ..data.splits import load_prompts
from ..manifest import (EventLog, MemprobeError, atomic_write_json, derive_seed, guard_existing,
                        package_source_hash, read_json, sha256_json, write_lineage)
from ..paths import LMPaths
from ..tasks import get_task
from .models import (adapter_hash, attach_lora, device, load_base_model, load_tokenizer, model_identity,
                     torch_modules)


def build_corpus(cfg: Config, ratio: float) -> tuple[list[dict], dict]:
    """Fix branches by data seed and ratio independently of the LM seed."""
    rows = load_prompts(cfg, "lm_train")
    task = get_task(cfg.data.task)
    rng = np.random.default_rng(derive_seed("lm-branch", cfg.seeds.data, cfg.data_key(), f"{ratio:g}"))
    pair_ids = sorted({r["pair_id"] for r in rows})
    branch = {p: ("M" if rng.random() < ratio else "G") for p in pair_ids}
    seen: dict[str, str] = {}
    corpus, dup_conflict, dup_same = [], 0, 0
    for r in rows:
        tgt = r["memorized_answer"] if branch[r["pair_id"]] == "M" else r["context_answer"]
        prompt, target = task.lm_training_text(r, tgt)
        if prompt in seen:
            if seen[prompt] != target:
                dup_conflict += 1
            else:
                dup_same += 1
            continue
        seen[prompt] = target
        corpus.append({"row_uid": r["row_uid"], "prompt": prompt, "target": target, "branch": branch[r["pair_id"]]})
    stats = {"n_examples": len(corpus), "n_M_target": sum(c["branch"] == "M" for c in corpus),
             "removed_conflicting_duplicates": dup_conflict, "removed_same_duplicates": dup_same}
    return corpus, stats


def _tokenize(tok, corpus: list[dict], max_len: int) -> list[tuple[list[int], list[int]]]:
    out = []
    for ex in corpus:
        p_ids = tok(ex["prompt"], add_special_tokens=False)["input_ids"]
        t_ids = tok(ex["target"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        ids = p_ids + t_ids
        if len(ids) > max_len:
            raise MemprobeError(f"Training example {ex['row_uid']} length {len(ids)} > {max_len}. Truncation disabled "
                                '(DATA-010). Adjust generator limits.')
        labels = [-100] * len(p_ids) + t_ids
        assert len(labels) == len(ids) and all(x == -100 for x in labels[:len(p_ids)])
        out.append((ids, labels))
    return out


def train_lm(cfg: Config, lm_seed: int, ratio: float, resume: bool = False, dry_run: bool = False,
             log: EventLog | None = None) -> dict:
    lp = LMPaths(cfg, lm_seed, ratio=ratio, epoch=max(cfg.training.epoch_candidates))
    if cfg.model.source == "simulated":
        (log or EventLog(lp.adapter_root / "events.jsonl")).log(
            "train_lm_skipped_simulated", note='Simulated models only check the analysis pipeline. No training.')
        return {"simulated": True}
    torch, transformers = torch_modules()
    out_root = lp.adapter_root
    log = log or EventLog(out_root / "events.jsonl")
    corpus, cstats = build_corpus(cfg, ratio)
    tr = cfg.training
    steps_per_epoch = math.ceil(len(corpus) / (tr.micro_batch_size * tr.gradient_accumulation_steps))
    max_epoch = max(tr.epoch_candidates)
    total_steps = steps_per_epoch * max_epoch
    source_sha = package_source_hash()
    plan = {"model": cfg.active_model, "model_key": cfg.model_key(), "lm_seed": lm_seed, "ratio": ratio,
            "epochs_saved": tr.epoch_candidates, "examples": len(corpus), "optimizer_steps": total_steps,
            "out": str(out_root), "source_sha256": source_sha,
            "gradient_checkpointing": tr.gradient_checkpointing, "training_use_cache": False}
    if dry_run:
        log.log("train_lm_dry_run", **plan, **cstats)
        return plan
    lineage = {"stage": "train-lm", "model_key": cfg.model_key(), "lm_seed": lm_seed, "ratio": ratio,
               "training": tr.model_dump(mode="json", exclude={"selected_memory_target_ratio", "selected_epoch"}),
               "lora": cfg.lora.model_dump(mode="json"), "corpus_sha256": sha256_json(corpus)}
    done_all = all((lp.adapter(e) / "adapter_model.safetensors").exists() for e in tr.epoch_candidates)
    if guard_existing(out_root, lineage, "train-lm") and done_all:
        log.log("train_lm_skip_existing", out=str(out_root))
        return read_json(out_root / "train_meta.json")
    if (out_root / "lineage_key.json").exists() and not resume and not done_all:
        raise MemprobeError(f'Incomplete training ({out_root}). Use --resume.')
    write_lineage(out_root, lineage)

    # seeds (SRS §18.2)
    random.seed(lm_seed)
    np.random.seed(lm_seed % (2**32))
    torch.manual_seed(lm_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(lm_seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception as e:  # noqa: BLE001 — record support only
        log.log("deterministic_unsupported", level="WARN", error=str(e))

    tok = load_tokenizer(cfg)
    tok.padding_side = "right"
    base = load_base_model(cfg, for_training=True)
    ident = model_identity(cfg, base, tok)
    log.log("train_runtime", source_sha256=source_sha, base=ident,
            gradient_checkpointing=tr.gradient_checkpointing, training_use_cache=False)
    if tr.gradient_checkpointing:
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()
    model, lora_info = attach_lora(cfg, base)
    log.log("lora_attached", **{k: v for k, v in lora_info.items() if k != "target_module_names"},
            example_targets=lora_info["target_module_names"][:4])
    data = _tokenize(tok, corpus, cfg.model.max_sequence_length)

    dev = device()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=tr.learning_rate, weight_decay=tr.weight_decay)
    warm = int(round(tr.warmup_ratio * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warm:
            return (step + 1) / max(1, warm)
        return max(0.0, (total_steps - step) / max(1, total_steps - warm))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_fp16 = cfg.model.dtype == "float16"
    scaler = torch.amp.GradScaler("cuda") if use_fp16 else None
    autocast_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(cfg.model.dtype)

    state = {"epoch": 0, "position": 0, "opt_step": 0, "loss_log": []}
    state_file = lp.train_state / "state.pt"
    if resume and state_file.exists():
        # Load only locally created optimizer state via torch.load (SRS §16.5).
        ck = torch.load(state_file, map_location=dev, weights_only=False)
        if ck["lineage_sha256"] != sha256_json(lineage):
            raise MemprobeError('Resume refused: saved training lineage differs from current settings')
        if ck.get("base") is not None:
            fields = ("model_id", "resolved_revision", "tokenizer_sha256", "dtype", "n_layers", "hidden_dim",
                      "eos_token_id", "pad_token_id", "padding_side")
            changed = [key for key in fields if ck["base"].get(key) != ident.get(key)]
            if changed:
                raise MemprobeError(f'Resume refused: base model/tokenizer identity differs: {changed}. '
                                    'Preserving existing checkpoint.')
        else:
            log.log("train_resume_legacy_identity_unchecked", level="WARN",
                    note='Old state lacks base model/tokenizer identity for direct comparison.')
        if ck.get("source_sha256") and ck["source_sha256"] != source_sha:
            log.log("train_resume_source_changed", level="WARN", saved_source_sha256=ck["source_sha256"],
                    current_source_sha256=source_sha, note='Check history for training definition changes.')
        model.load_state_dict(ck["model_trainable"], strict=False)
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        if scaler and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        random.setstate(ck["py_rng"])
        np.random.set_state(ck["np_rng"])
        # map_location=dev also moves the CPU RNG state to CUDA; set_rng_state requires a CPU ByteTensor.
        torch.set_rng_state(ck["torch_rng"].cpu())
        if torch.cuda.is_available():
            if ck.get("cuda_rng") is not None:
                torch.cuda.set_rng_state_all([rng.cpu() for rng in ck["cuda_rng"]])
            else:
                log.log("train_resume_cuda_rng_unavailable", level="WARN",
                        note='Missing CUDA RNG state. Resumed sequences may differ from uninterrupted runs.')
        state = ck["state"]
        log.log("train_resume", **{k: v for k, v in state.items() if k != "loss_log"})

    def save_state() -> None:
        lp.train_state.mkdir(parents=True, exist_ok=True)
        trainable = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}
        tmp = state_file.with_suffix(".tmp")
        torch.save({"lineage_sha256": sha256_json(lineage), "model_trainable": trainable,
                    "base": ident, "source_sha256": source_sha,
                    "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "scaler": scaler.state_dict() if scaler else None, "py_rng": random.getstate(),
                    "np_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "state": state}, tmp)
        tmp.replace(state_file)

    model.train()
    t0 = time.time()
    mb = tr.micro_batch_size
    pad_id = tok.pad_token_id
    while state["epoch"] < max_epoch:
        ep = state["epoch"]
        g = torch.Generator().manual_seed(derive_seed("lm-order", lm_seed, ep))
        order = torch.randperm(len(data), generator=g).tolist()
        micro_batches = [order[i:i + mb] for i in range(0, len(order), mb)]
        accum = 0
        running = []
        for bi in range(state["position"], len(micro_batches)):
            batch = [data[j] for j in micro_batches[bi]]
            L = max(len(x[0]) for x in batch)
            ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
            lab = torch.full((len(batch), L), -100, dtype=torch.long)
            att = torch.zeros((len(batch), L), dtype=torch.long)
            for r, (x, y) in enumerate(batch):
                ids[r, :len(x)] = torch.tensor(x)
                lab[r, :len(y)] = torch.tensor(y)
                att[r, :len(x)] = 1  # Mask padding with loss label −100 and attention 0.
            ids, lab, att = ids.to(dev), lab.to(dev), att.to(dev)
            ctx = (torch.autocast(device_type="cuda", dtype=autocast_dtype) if (autocast_dtype and dev.type == "cuda")
                   else _null())
            with ctx:
                # Training does not use KV cache; generation/extraction settings are separate.
                out = model(input_ids=ids, attention_mask=att, labels=lab, use_cache=False)
                loss = out.loss / tr.gradient_accumulation_steps
            if not torch.isfinite(out.loss):
                # Keep the last complete checkpoint. The current position and RNG
                # include unsaved work and cannot form a consistent resume state.
                raise MemprobeError(f'Training loss is nonfinite (epoch {ep}, batch {bi}). '
                                    'Stopping with the last valid checkpoint.')
            (scaler.scale(loss) if scaler else loss).backward()
            running.append(float(out.loss.detach()))
            accum += 1
            last = bi == len(micro_batches) - 1
            if accum == tr.gradient_accumulation_steps or last:
                if scaler:
                    scaler.unscale_(opt)
                try:
                    torch.nn.utils.clip_grad_norm_(params, tr.grad_clip_norm, error_if_nonfinite=True)
                except RuntimeError as exc:
                    raise MemprobeError(f'Gradient norm check failed (epoch {ep}, batch {bi}): {exc}. '
                                        'Preserving the last valid checkpoint without an optimizer update.') from exc
                (scaler.step(opt) if scaler else opt.step())
                if scaler:
                    scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
                accum = 0
                state["opt_step"] += 1
                if state["opt_step"] % 10 == 0 or last:
                    rec = {"step": state["opt_step"], "epoch": ep, "loss": float(np.mean(running)),
                           "lr": float(sched.get_last_lr()[0]), "elapsed_s": round(time.time() - t0, 1)}
                    if torch.cuda.is_available():
                        rec["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
                    state["loss_log"].append(rec)
                    log.log("train_progress", **rec)
                    running = []
                if state["opt_step"] % tr.save_state_every_steps == 0:
                    state["position"] = bi + 1
                    save_state()
        state["epoch"] = ep + 1
        state["position"] = 0
        if state["epoch"] in tr.epoch_candidates:
            ad = lp.adapter(state["epoch"])
            ad.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(ad, safe_serialization=True)
            atomic_write_json(ad / "checkpoint_meta.json", {"epoch": state["epoch"], "opt_step": state["opt_step"],
                                                            "adapter_sha256": adapter_hash(ad), "base": ident})
            log.log("adapter_saved", epoch=state["epoch"], path=str(ad))
        save_state()

    # Smoke test compares forward passes with and without the adapter (TEST-05).
    model.eval()
    with torch.inference_mode():
        x = torch.tensor([data[0][0]], device=dev)
        on = model(input_ids=x).logits.float()
        with model.disable_adapter():
            off = model(input_ids=x).logits.float()
        adapter_effect = float((on - off).abs().max())
    meta = {"plan": plan, "corpus": cstats, "base": ident, "lora": lora_info, "adapter_effect_max_abs": adapter_effect,
            "final_loss": state["loss_log"][-1] if state["loss_log"] else None, "elapsed_s": round(time.time() - t0, 1),
            "adapters": {e: str(lp.adapter(e)) for e in tr.epoch_candidates}}
    if adapter_effect == 0.0:
        log.log("adapter_no_effect", level="WARN", note='Adapter has no output effect. Inspect LoRA connections.')
    atomic_write_json(out_root / "train_meta.json", meta)
    log.log("train_lm_done", elapsed_s=meta["elapsed_s"], adapter_effect=adapter_effect)
    return meta


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False
