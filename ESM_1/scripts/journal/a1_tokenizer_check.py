"""A1-2. Check tokenizer and configuration without weights or outputs. Resolve the revision to a SHA, check lengths, LoRA modules and M/G first-token collisions. Repeat after any model substitution. Use --trial with --out for a separate trial."""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--config", default="configs/journal_olmo2.yaml")
ap.add_argument("--reference-config", default="configs/confirmatory.yaml")
ap.add_argument("--resolve-revision", action="store_true")
ap.add_argument("--out", default=None)
ap.add_argument("--revision", default=None, help='Trial only: check this SHA in place of the configured revision (requires --trial)')
ap.add_argument("--trial", action="store_true", help='Trial without logging a registration access (requires --out)')
args = ap.parse_args()
if (args.trial or args.revision) and not (args.trial and args.out):
    ap.error('--revision requires --trial and --trial requires --out')
ROOT = Path(args.root).resolve()
sys.path.insert(0, str(ROOT / "src"))

from memprobe.config import load_config  # noqa: E402
from memprobe.data.splits import SPLITS, DataPaths, load_prompts  # noqa: E402
from memprobe.manifest import MemprobeError, read_json  # noqa: E402
from memprobe_journal import prereg  # noqa: E402
from memprobe_journal.common import a1_out, now, write_json  # noqa: E402

cfg = load_config(ROOT / args.config)
if args.revision:
    cfg = load_config(ROOT / args.config, overrides={"model_profiles": {cfg.active_model: {
        "revision": args.revision, "tokenizer_revision": args.revision}}})
prof = cfg.model
if args.resolve_revision:
    from huggingface_hub import HfApi
    info = HfApi().model_info(prof.id, revision="main")
    print(f"{prof.id} main = {info.sha}")
    print(f'Set revision and tokenizer_revision in {args.config} to this SHA and rerun without --resolve-revision.')
    sys.exit(0)
if prof.revision in (None, "main", "master") or prof.tokenizer_revision is None:
    raise MemprobeError('Pin revision/tokenizer_revision to a SHA using --resolve-revision first.')
OUT = Path(args.out) if args.out else a1_out(ROOT, cfg)[0]
target = OUT / "precheck_tokenizer.json"
if target.exists():
    raise MemprobeError(f'{target} exists. Preserving the check record.')

import transformers  # noqa: E402

vocab = read_json(DataPaths(cfg).vocab)
rows_by_split = {sp: load_prompts(cfg, sp) for sp in SPLITS}


def tok_stats(tok) -> dict:
    enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731 — shared training, generation and baseline convention
    names = {n: {"with_space": len(enc(" " + n)), "line_start": len(enc(n))} for n in vocab["names"]}
    colors = {c: enc(" " + c) for c in vocab["colors"]}
    first = {c: ids[0] for c, ids in colors.items()}
    same_first_color_pairs = sorted({tuple(sorted((a, b))) for a in first for b in first
                                     if a != b and first[a] == first[b]})
    per_split = {}
    max_len, max_uid = 0, None
    for sp, rows in rows_by_split.items():
        probs = {}
        multi = 0
        for r in rows:
            m, g = r["memorized_answer"], r["context_answer"]
            probs[r["pair_id"]] = first[m] == first[g]
            multi += (len(colors[m]) > 1) or (len(colors[g]) > 1)
            n = len(enc(r["prompt"])) + max(len(colors[m]), len(colors[g])) + 1  # Add EOS for training.
            if n > max_len:
                max_len, max_uid = n, r["row_uid"]
        per_split[sp] = {"n_rows": len(rows), "n_problems": len(probs),
                         "rows_with_multitoken_answer_fraction": multi / max(1, len(rows)),
                         "problems_same_first_token": int(sum(probs.values()))}
    return {"tokenizer_class": type(tok).__name__, "vocab_size": len(tok),
            "special_tokens": {"bos": tok.bos_token, "eos": tok.eos_token, "pad": tok.pad_token,
                               "bos_id": tok.bos_token_id, "eos_id": tok.eos_token_id, "pad_id": tok.pad_token_id,
                               "add_bos_token": getattr(tok, "add_bos_token", None),
                               "default_call_adds_special_tokens":
                                   tok("Answer:")["input_ids"] != enc("Answer:")},
            "name_token_counts": {"with_space": dict(Counter(v["with_space"] for v in names.values())),
                                  "line_start": dict(Counter(v["line_start"] for v in names.values())),
                                  "per_name": names},
            "color_token_counts": dict(Counter(len(v) for v in colors.values())),
            "per_color_tokens": {c: len(v) for c, v in colors.items()},
            "multitoken_colors": sorted(c for c, v in colors.items() if len(v) > 1),
            "same_first_token_color_pairs": same_first_color_pairs,
            "per_split": per_split,
            "problems_same_first_token_total": sum(v["problems_same_first_token"] for v in per_split.values()),
            "max_prompt_plus_answer_tokens": max_len, "max_len_row_uid": max_uid}


def arch_check(conf) -> dict:
    import torch
    with torch.device("meta"):
        model = transformers.AutoModelForCausalLM.from_config(conf)
    out = {"model_type": conf.model_type, "hidden_size": conf.hidden_size, "n_layers": conf.num_hidden_layers,
           "n_heads": conf.num_attention_heads, "n_kv_heads": getattr(conf, "num_key_value_heads", None),
           "tie_word_embeddings": getattr(conf, "tie_word_embeddings", None), "vocab_size": conf.vocab_size}
    from memprobe.lm.models import ARCH_PATHS
    arch = prof.architecture
    bp, npth = ARCH_PATHS[arch]
    blocks = model.get_submodule(bp)
    model.get_submodule(npth)
    out.update({"profile_architecture": arch, "blocks_path": bp, "norm_path": npth, "n_blocks": len(blocks)})
    targets = set(prof.lora_target_modules)
    lin = [(n, m) for n, m in model.named_modules() if n.split(".")[-1] in targets and isinstance(m, torch.nn.Linear)]
    r = cfg.lora.rank
    out.update({"lora_targets": sorted(targets), "n_lora_target_modules": len(lin),
                "lora_trainable_params": int(sum(r * (m.in_features + m.out_features) for _, m in lin)),
                "lora_target_shapes": sorted({(m.in_features, m.out_features) for _, m in lin})})
    return out


ident = {"model_id": prof.id, "revision": prof.revision, "tokenizer_revision": prof.tokenizer_revision}
tok = transformers.AutoTokenizer.from_pretrained(prof.id, revision=prof.tokenizer_revision, trust_remote_code=False)
conf = transformers.AutoConfig.from_pretrained(prof.id, revision=prof.revision, trust_remote_code=False)
res = {"created": now(), "spec": "§A1-2", "model": ident, "tokenizer": tok_stats(tok), "architecture": arch_check(conf)}

# Reference: Pythia-1.4B main experiment
try:
    ref = load_config(ROOT / args.reference_config)
    rtok = transformers.AutoTokenizer.from_pretrained(ref.model.id, revision=ref.model.tokenizer_revision,
                                                      local_files_only=True)
    res["reference_pythia_1p4b"] = {k: v for k, v in tok_stats(rtok).items() if k not in ("per_split",)}
    res["reference_pythia_1p4b"]["lora_trainable_params"] = 24 * ref.lora.rank * (2048 + 3 * 2048)
except Exception as e:  # noqa: BLE001 — continue if the reference is unavailable
    res["reference_pythia_1p4b"] = {"error": str(e)}

t = res["tokenizer"]
problems = []
if t["max_prompt_plus_answer_tokens"] > prof.max_sequence_length:
    problems.append(f"Maximum token length {t['max_prompt_plus_answer_tokens']} > {prof.max_sequence_length}. Training refused.")
if res["architecture"]["n_lora_target_modules"] == 0:
    problems.append('No LoRA target modules')
res["architecture"]["hidden_size_equals_pythia_1p4b"] = res["architecture"]["hidden_size"] == 2048  # 410M uses 1,024.
res["decision"] = {
    "revision": prof.revision,
    "logit_baseline": "first_token" if t["problems_same_first_token_total"] == 0 else "sequence_logprob",
    "logit_baseline_reason": (f"M and G share the first token in {t['problems_same_first_token_total']} problems "
                              f"(color pairs: {t['same_first_token_color_pairs']})"),
    "technical_problems": problems,
    "fallback_rule": 'For technical issues, switch to TinyLlama-1.1B (§A1-1) and repeat this check.',
}
res["trial"] = bool(args.trial)
write_json(target, res)
if not args.trial:
    prereg.log(ROOT, "A1", "a1_2_precheck_written", path=str(target), decision=res["decision"])
print({k: res["decision"][k] for k in ("revision", "logit_baseline", "technical_problems")})
print("multi-token colors:", t["multitoken_colors"], "max tokens:", t["max_prompt_plus_answer_tokens"])
print("arch:", {k: res["architecture"][k] for k in ("model_type", "n_layers", "n_kv_heads", "n_lora_target_modules",
                                                     "lora_trainable_params")})
