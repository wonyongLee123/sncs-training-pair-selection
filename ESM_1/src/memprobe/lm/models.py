"""Load a profile, model and tokenizer. Resolve the block and final norm paths and validate LoRA module names against the selected architecture."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..config import Config, ModelProfile
from ..manifest import MemprobeError, derive_seed, read_json, sha256_file, sha256_text

ARCH_PATHS = {
    # Architecture maps to block ModuleList and final norm paths.
    "gpt_neox": ("gpt_neox.layers", "gpt_neox.final_layer_norm"),
    "llama": ("model.layers", "model.norm"),
    "gpt2": ("transformer.h", "transformer.ln_f"),
}
MODEL_TYPE_TO_ARCH = {"gpt_neox": "gpt_neox", "llama": "llama", "mistral": "llama", "qwen2": "llama",
                      "gemma": "llama", "gemma2": "llama", "olmo": "llama", "gpt2": "gpt2"}


def torch_modules():
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as e:  # pragma: no cover
        raise MemprobeError('Install torch, transformers and peft with pip install -e .[lm]') from e
    import torch
    import transformers
    return torch, transformers


def resolve_dtype(profile: ModelProfile):
    torch, _ = torch_modules()
    dt = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[profile.dtype]
    if dt is torch.bfloat16:
        if not torch.cuda.is_available():
            raise MemprobeError('bfloat16 requires a CUDA GPU. For CPU use a separate '
                                'float32 profile and keep runs separate by precision (SRS §6.3).')
        if not torch.cuda.is_bf16_supported():
            raise MemprobeError('GPU lacks BF16 support. Use float16 in a separate run.')
    return dt


def device():
    torch, _ = torch_modules()
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------- tiny local model
TINY_SPECIALS = ["<pad>", "<eos>", "<unk>"]


def _tiny_vocab_words(cfg: Config) -> list[str]:
    from ..data.splits import DataPaths
    vocab = read_json(DataPaths(cfg).vocab)
    words = set(["is", ".", "What", "color", "?", "Answer", ":", "+", "=", "because", "and"])
    for k in ("names", "categories", "colors"):
        words.update(vocab.get(k, []))
    words.update(str(d) for d in range(10))
    return TINY_SPECIALS + sorted(words)


def build_tiny(cfg: Config, out_dir: Path) -> None:
    """Create a tiny random GPT-NeoX and word tokenizer for tests."""
    torch, transformers = torch_modules()
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    words = _tiny_vocab_words(cfg)
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Whitespace(),
                                                 pre_tokenizers.Digits(individual_digits=True)])
    tok.decoder = decoders.WordPiece(prefix="##", cleanup=False)  # Restore spaces between tokens.
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>",
                                                unk_token="<unk>")
    spec = cfg.model.tiny or {}
    conf = transformers.GPTNeoXConfig(vocab_size=len(words), hidden_size=spec.get("hidden_size", 64),
                                      num_hidden_layers=spec.get("num_hidden_layers", 2),
                                      num_attention_heads=spec.get("num_attention_heads", 4),
                                      intermediate_size=spec.get("intermediate_size", 128),
                                      max_position_embeddings=512, bos_token_id=1, eos_token_id=1,
                                      pad_token_id=0, tie_word_embeddings=False)
    torch.manual_seed(derive_seed("tiny-model", cfg.model.id))
    model = transformers.GPTNeoXForCausalLM(conf)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    fast.save_pretrained(out_dir)


def base_model_dir(cfg: Config) -> Path:
    return cfg.root / "artifacts" / "base_models" / cfg.active_model


# ----------------------------------------------------------------------------- loading
def load_tokenizer(cfg: Config):
    _, transformers = torch_modules()
    p = cfg.model
    if p.source == "local_random":
        d = base_model_dir(cfg)
        if not (d / "config.json").exists():
            build_tiny(cfg, d)
        tok = transformers.AutoTokenizer.from_pretrained(d)
    else:
        tok = transformers.AutoTokenizer.from_pretrained(p.id, revision=p.tokenizer_revision or p.revision,
                                                         trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token  # See tokenizer_info()["pad_is_eos"].
    tok.padding_side = p.extraction.padding_side
    return tok


def load_base_model(cfg: Config, for_training: bool = False):
    torch, transformers = torch_modules()
    p = cfg.model
    dt = resolve_dtype(p)
    if p.source == "local_random":
        d = base_model_dir(cfg)
        if not (d / "config.json").exists():
            build_tiny(cfg, d)
        model = transformers.AutoModelForCausalLM.from_pretrained(d, torch_dtype=dt)
    else:
        if p.revision is None and cfg.phase == "confirmatory":
            raise MemprobeError('Main experiment requires a revision')
        model = transformers.AutoModelForCausalLM.from_pretrained(p.id, revision=p.revision, torch_dtype=dt,
                                                                  trust_remote_code=False)
    model.to(device())
    if not for_training:
        model.eval()
    return model


def model_identity(cfg: Config, model, tokenizer) -> dict[str, Any]:
    """Record model revision and tokenizer hash in lineage."""
    p = cfg.model
    if p.source == "local_random":
        d = base_model_dir(cfg)
        rev = "local:" + sha256_file(next(d.glob("*.safetensors")))[:16]
    else:
        rev = getattr(model.config, "_commit_hash", None) or p.revision or "UNRESOLVED"
    try:
        tok_state = tokenizer.backend_tokenizer.to_str()
    except AttributeError:
        tok_state = json.dumps(tokenizer.get_vocab(), sort_keys=True)
    return {"model_id": p.id, "requested_revision": p.revision, "resolved_revision": rev,
            "tokenizer_sha256": sha256_text(tok_state), "eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.pad_token_id, "pad_is_eos": tokenizer.pad_token_id == tokenizer.eos_token_id,
            "padding_side": tokenizer.padding_side, "model_type": model.config.model_type,
            "hidden_dim": int(model.config.hidden_size), "n_layers": int(model.config.num_hidden_layers),
            "dtype": p.dtype}


def resolve_arch(cfg: Config, model) -> str:
    a = cfg.model.architecture
    if a != "auto":
        return a
    mt = model.config.model_type
    if mt not in MODEL_TYPE_TO_ARCH:
        raise MemprobeError(f'Unknown block path for model_type={mt}. Update ARCH_PATHS/MODEL_TYPE_TO_ARCH in lm/models.py '
                            'or specify profile.architecture.')
    return MODEL_TYPE_TO_ARCH[mt]


def unwrap(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def get_blocks(cfg: Config, model):
    arch = resolve_arch(cfg, model)
    blocks_path, norm_path = ARCH_PATHS[arch]
    base = unwrap(model)
    blocks = base.get_submodule(blocks_path)
    norm = base.get_submodule(norm_path)
    return blocks, norm, blocks_path, norm_path


def resolve_layer_index(cfg: Config, n_layers: int, layer) -> int:
    if layer == "last":
        return n_layers - 1
    li = int(layer)
    if li < 0:
        li = n_layers + li
    if not (0 <= li < n_layers):
        raise MemprobeError(f'Layer {layer} out of range (n_layers={n_layers})')
    return li


def find_lora_targets(cfg: Config, model) -> list[str]:
    torch, _ = torch_modules()
    targets = set(cfg.model.lora_target_modules)
    found = [n for n, m in model.named_modules() if n.split(".")[-1] in targets and isinstance(m, torch.nn.Linear)]
    if not found:
        raise MemprobeError(f'No Linear modules match LoRA targets {sorted(targets)}. '
                            'Check named_modules() for actual names before using LLaMA names such as q_proj (SRS §9.2).')
    return found


def attach_lora(cfg: Config, model):
    from peft import LoraConfig, TaskType, get_peft_model
    found = find_lora_targets(cfg, model)
    lc = LoraConfig(r=cfg.lora.rank, lora_alpha=cfg.lora.alpha, lora_dropout=cfg.lora.dropout,
                    target_modules=list(cfg.model.lora_target_modules), task_type=TaskType.CAUSAL_LM, bias="none")
    pm = get_peft_model(model, lc)
    trainable = sum(p.numel() for p in pm.parameters() if p.requires_grad)
    total = sum(p.numel() for p in pm.parameters())
    lora_modules = [n for n, _ in pm.named_modules() if n.endswith("lora_A")]
    if trainable == 0 or not lora_modules:
        raise MemprobeError('LoRA disconnected (trainable=0)')
    info = {"target_module_names": found, "n_target_modules": len(found), "n_lora_modules": len(lora_modules),
            "trainable_params": int(trainable), "total_params": int(total)}
    return pm, info


def load_adapted(cfg: Config, adapter_dir: Path):
    from peft import PeftModel
    base = load_base_model(cfg)
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.to(device())
    model.eval()
    return model


def adapter_hash(adapter_dir: Path) -> str:
    f = Path(adapter_dir) / "adapter_model.safetensors"
    if not f.exists():
        raise MemprobeError(f'Missing adapter file: {f}')
    return sha256_file(f)
