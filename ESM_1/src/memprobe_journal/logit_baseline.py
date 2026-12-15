"""One training-free baseline per LM seed. Compare first-token logits for space-prefixed M and G using saved final-block activations, final norm and head. Check against a direct forward pass. Any collision triggers sequence log probability differences over all answer tokens appended without special tokens."""
from __future__ import annotations

import numpy as np

from memprobe.manifest import MemprobeError


def sequence_logprob_diff(model, tok, prompts: dict[str, str], rows) -> np.ndarray:
    import torch
    dev = next(model.parameters()).device
    ans_ids: dict[str, list[int]] = {}
    out = np.empty(len(rows))
    with torch.inference_mode():
        for i, r in enumerate(rows.itertuples(index=False)):
            p_ids = tok(prompts[r.row_uid], add_special_tokens=False)["input_ids"]
            seqs = []
            for a in (r.memorized_answer, r.context_answer):
                if a not in ans_ids:
                    ans_ids[a] = tok(" " + a, add_special_tokens=False)["input_ids"]
                seqs.append(p_ids + ans_ids[a])
            L = max(len(s) for s in seqs)
            pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
            ids = torch.full((2, L), pad, dtype=torch.long)
            att = torch.zeros((2, L), dtype=torch.long)
            for j, s in enumerate(seqs):
                ids[j, :len(s)] = torch.tensor(s)
                att[j, :len(s)] = 1
            logp = torch.log_softmax(model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits.float(), dim=-1)
            tot = []
            for j, a in enumerate((r.memorized_answer, r.context_answer)):
                a_ids = ans_ids[a]
                pos = torch.arange(len(p_ids) - 1, len(p_ids) - 1 + len(a_ids), device=dev)
                tot.append(float(logp[j, pos, torch.tensor(a_ids, device=dev)].sum()))
            out[i] = tot[0] - tot[1]
    if not np.all(np.isfinite(out)):
        raise MemprobeError('Sequence log probability baseline: nonfinite score')
    return out


def baseline_scores(cfg, lm_seed: int, splits: list[str], method: str) -> dict:
    """Map split to SplitData, z and auxiliary records. Log access before passing probe_test."""
    import torch

    from memprobe.data.splits import load_prompts
    from memprobe.dataset import load_split
    from memprobe.lm.models import get_blocks, load_adapted, load_tokenizer
    from memprobe.output_logits import answer_tokens, audit_cached_logits, logits_from_residual
    from memprobe.paths import LMPaths
    lp = LMPaths(cfg, lm_seed)
    tok = load_tokenizer(cfg)
    model = load_adapted(cfg, lp.adapter())
    _, norm, *_ = get_blocks(cfg, model)
    res = {}
    try:
        for sp in splits:
            sd = load_split(cfg, lp, sp, _allow_test=sp == "probe_test")
            info = answer_tokens(tok, sd.rows)
            z_first = logits_from_residual(model, norm, sd.X, info)
            audit = audit_cached_logits(cfg, model, tok, norm, sd, sd.X, info, z_first)
            extra = {"audit": audit, "same_first_token_fraction": float(info["same_first_token"].mean()),
                     "either_multi_token_fraction": float(((info.M_n_tokens > 1) | (info.G_n_tokens > 1)).mean()),
                     "z_first_token": z_first}
            if method == "first_token":
                z = z_first
            elif method == "sequence_logprob":
                prompts = {r["row_uid"]: r["prompt"] for r in load_prompts(cfg, sp)}
                z = sequence_logprob_diff(model, tok, prompts, sd.rows)
            else:
                raise ValueError(method)
            res[sp] = (sd, z, extra)
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return res
