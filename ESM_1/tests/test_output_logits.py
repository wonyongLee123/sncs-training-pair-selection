"""Output baseline: token policy, real head reconstruction, guards, and NA handling."""

from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
from conftest import make_cfg

from memprobe.manifest import MemprobeError
from memprobe.output_logits import (
    _strict_seed_mean,
    answer_tokens,
    audit_cached_logits,
    evaluate_output_logits,
    logits_from_residual,
)


class Tokenizer:
    answers: ClassVar = {" red": [2], " blue": [3], " teal": [4, 5], " crimson": [4, 6]}
    prompts: ClassVar = {"p0": [7, 8, 9], "p1": [10, 11], "p2": [12, 13, 14, 15]}

    def encode(self, text, add_special_tokens):
        assert add_special_tokens is False
        return self.answers[text]

    def __call__(self, text, **kwargs):
        import torch

        ids = torch.tensor([self.prompts[text]])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def rows():
    return pd.DataFrame(
        {
            "row_uid": ["u0", "u1", "u2"],
            "memorized_answer": ["red", "teal", "blue"],
            "context_answer": ["blue", "crimson", "teal"],
        }
    )


def test_token_policy_keeps_multitoken_and_collisions():
    info = answer_tokens(Tokenizer(), rows())
    assert info.row_uid.tolist() == ["u0", "u1", "u2"]
    assert info.M_n_tokens.tolist() == [1, 2, 1]
    assert info.G_n_tokens.tolist() == [1, 2, 2]
    assert info.same_first_token.tolist() == [False, True, False]


@pytest.mark.lm
def test_real_head_matches_padded_full_forward_and_audit(monkeypatch):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from memprobe.lm.collect import ActivationHook

    torch.manual_seed(22)
    model = transformers.GPTNeoXForCausalLM(
        transformers.GPTNeoXConfig(
            vocab_size=32,
            hidden_size=24,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            max_position_embeddings=64,
            hidden_dropout=0.0,
            attention_dropout=0.0,
        )
    ).eval()
    tok = Tokenizer()
    ids = torch.tensor([[0, 7, 8, 9], [0, 0, 10, 11], [12, 13, 14, 15]])
    att = (ids != 0).long()
    hook = ActivationHook(model.gpt_neox.layers[-1], "baseline-test")
    try:
        with torch.inference_mode():
            out = model(
                input_ids=ids,
                attention_mask=att,
                position_ids=(att.cumsum(1) - 1).clamp(min=0),
                use_cache=False,
            )
        raw = hook.value[:, -1].float().numpy().copy()
    finally:
        hook.remove()
    info = answer_tokens(tok, rows())
    scores = logits_from_residual(model, model.gpt_neox.final_layer_norm, raw, info)
    direct = np.array(
        [
            float(out.logits[i, -1, m] - out.logits[i, -1, g])
            for i, (m, g) in enumerate(zip(info.M_first_token_id, info.G_first_token_id))
        ]
    )
    np.testing.assert_allclose(scores, direct, atol=1e-6)
    assert scores[1] == 0  # shared first token is retained, not discarded
    cfg = SimpleNamespace(model=SimpleNamespace(architecture="gpt_neox", dtype="float32"))
    sd = SimpleNamespace(split="pilot", rows=rows())
    monkeypatch.setattr(
        "memprobe.output_logits.load_prompts",
        lambda cfg, split: [{"row_uid": f"u{i}", "prompt": f"p{i}"} for i in range(3)],
    )
    audit = audit_cached_logits(cfg, model, tok, model.gpt_neox.final_layer_norm, sd, raw, info, scores)
    assert audit["passed"] and len(audit["row_uids"]) == 3
    wrong = raw.copy()
    wrong[0, 0] += 0.01
    with pytest.raises(MemprobeError, match="forward"):
        audit_cached_logits(cfg, model, tok, model.gpt_neox.final_layer_norm, sd, wrong, info, scores)


def test_O_negatives_and_ties_use_same_calibration():
    from memprobe.calibration import calibrate
    from memprobe.config import CalibrationConfig
    from memprobe.formulas import FormulaSet

    cfg = CalibrationConfig(target_fpr=0.0, negative_labels=["G", "O"])
    F = FormulaSet()
    thr = calibrate(np.array([0.0, 0.0, 8.0, 9.0]), np.array(["G", "G", "O", "M"]), cfg, F)
    assert thr["n_negative"] == 3
    assert thr["threshold_value"] > 8
    assert F.decide_positive(
        np.array([0.0, 8.0, 9.0]), thr["threshold_kind"], thr["threshold_value"]
    ).tolist() == [False, False, True]


def test_na_seed_is_not_silently_dropped():
    assert (
        _strict_seed_mean(
            {"11": {"values": {"mm_recall": 0.5}}, "23": {"values": {"mm_recall": None}}}, "mm_recall"
        )
        is None
    )


def test_split_guards_before_reading_or_loading_models(tmp_path):
    cfg = make_cfg(tmp_path)
    for split in ["probe_test", "probe_tune", "probe_calibration", "probe_pool"]:
        with pytest.raises(MemprobeError):
            evaluate_output_logits(cfg, split=split, dry_run=True)
    with pytest.raises(MemprobeError, match='Simulated'):
        evaluate_output_logits(cfg)
    assert not (tmp_path / "runs").exists()


def test_report_uses_recorded_target_and_interval(tmp_path):
    from memprobe.manifest import atomic_write_json
    from memprobe.report import output_logit_section

    directory = tmp_path / "controls" / "output_logit" / "pilot"
    values = {"mm_recall": 0.7, "transition_m_recall": 0.8, "fpr_all": 0.09, "auroc_all": 0.95}
    atomic_write_json(
        directory / "summary.json",
        {
            "split": "pilot",
            "mean_metrics": values,
            "per_seed": {"11": {"values": values, "threshold": {"target_fpr": 0.10}}},
        },
    )
    atomic_write_json(directory / "lineage_key.json", {})
    pd.DataFrame(
        [
            {
                "contrast": "C-output_logit",
                "stat": stat,
                "estimate": -0.2,
                "ci_low": -0.3,
                "ci_high": -0.1,
                "ci_status": "ok",
                "ci_level": 0.95,
            }
            for stat in ["mm_recall", "fpr_all"]
        ]
    ).to_csv(directory / "bootstrap.csv", index=False)
    output = tmp_path / "reports"
    text = "\n".join(output_logit_section(tmp_path, output, "pilot"))
    assert "FPR 10%" in text and "95% CI" in text
    assert '0.9500' in text  # keep AUROC precision instead of displaying 1.00
    assert "-20.00 [-30.00, -10.00]" in text
    assert (output / "table_output_logit.csv").exists()
    assert output_logit_section(tmp_path, output, "probe_test") == []
