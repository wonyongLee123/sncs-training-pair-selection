"""Training failure must preserve the last resumable checkpoint."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from conftest import make_cfg  # noqa: E402
from memprobe.lm import train as training  # noqa: E402
from memprobe.manifest import EventLog, MemprobeError, read_jsonl  # noqa: E402
from memprobe.paths import LMPaths  # noqa: E402


class BadGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return value.clone()

    @staticmethod
    def backward(ctx, gradient):
        return torch.full_like(gradient, float("nan"))


class FailingLora(torch.nn.Module):
    def __init__(self, failure):
        super().__init__()
        self.lora_weight = torch.nn.Parameter(torch.tensor([0.3]))
        self.failure = failure
        self.calls = 0

    def forward(self, input_ids, attention_mask, labels, use_cache):
        assert use_cache is False
        self.calls += 1
        loss = (self.lora_weight - 1).square().mean()
        if self.calls == 2:
            loss = loss * float("nan") if self.failure == "loss" else BadGradient.apply(loss)
        return SimpleNamespace(loss=loss)


@pytest.fixture
def failing_training(tmp_path, monkeypatch):
    cfg = make_cfg(tmp_path, model="tiny-random", training={
        "micro_batch_size": 1, "gradient_accumulation_steps": 1,
        "gradient_checkpointing": False, "epoch_candidates": [1],
        "save_state_every_steps": 1,
    })
    corpus = [{"row_uid": str(i), "prompt": "p", "target": "a", "branch": "M"} for i in range(4)]
    identity = {"model_id": "test-model", "resolved_revision": "fixed-revision", "tokenizer_sha256": "fixed-tokenizer",
                "dtype": "float32", "n_layers": 1, "hidden_dim": 1, "eos_token_id": 0,
                "pad_token_id": 1, "padding_side": "right"}
    monkeypatch.setattr(training, "build_corpus", lambda *_: (corpus, {"n_examples": 4, "n_M_target": 4}))
    monkeypatch.setattr(training, "_tokenize", lambda *_: [([1, 2], [-100, 2])] * 4)
    monkeypatch.setattr(training, "load_tokenizer", lambda *_: SimpleNamespace(pad_token_id=1, padding_side="right"))
    monkeypatch.setattr(training, "load_base_model", lambda *a, **kw: object())
    monkeypatch.setattr(training, "model_identity", lambda *_: dict(identity))
    monkeypatch.setattr(training, "device", lambda: torch.device("cpu"))
    log = EventLog(tmp_path / "events.jsonl", echo=False)

    def run(failure="loss", resume=False):
        model = FailingLora(failure)
        monkeypatch.setattr(training, "attach_lora", lambda *_: (model, {"target_module_names": ["lora_weight"]}))
        training.train_lm(cfg, 11, 0.3, resume=resume, log=log)

    return cfg, run, tmp_path / "events.jsonl"


@pytest.mark.parametrize("failure", ["loss", "gradient"])
def test_nonfinite_keeps_last_complete_checkpoint(failing_training, failure):
    cfg, run, _ = failing_training
    message = 'loss is nonfinite' if failure == "loss" else 'Gradient norm check failed'
    with pytest.raises(MemprobeError, match=message):
        run(failure)
    state = LMPaths(cfg, 11, ratio=0.3, epoch=1).train_state / "state.pt"
    ck = torch.load(state, map_location="cpu", weights_only=False)
    assert ck["state"]["opt_step"] == 1
    assert ck["state"]["position"] == 1
    assert torch.isfinite(ck["model_trainable"]["lora_weight"]).all()
    assert all(int(value["step"]) == 1 for value in ck["optimizer"]["state"].values())
    assert ck["base"]["resolved_revision"] == "fixed-revision"
    assert len(ck["source_sha256"]) == 64


def test_resume_rejects_different_base_without_replacing_checkpoint(failing_training):
    cfg, run, _ = failing_training
    with pytest.raises(MemprobeError):
        run()
    state = LMPaths(cfg, 11, ratio=0.3, epoch=1).train_state / "state.pt"
    ck = torch.load(state, map_location="cpu", weights_only=False)
    ck["base"]["resolved_revision"] = "another-model-revision"
    torch.save(ck, state)
    before = state.read_bytes()
    with pytest.raises(MemprobeError, match='base model/tokenizer identity differs'):
        run(resume=True)
    assert state.read_bytes() == before


def test_legacy_checkpoint_remains_loadable_with_identity_warning(failing_training):
    cfg, run, log = failing_training
    with pytest.raises(MemprobeError):
        run()
    state = LMPaths(cfg, 11, ratio=0.3, epoch=1).train_state / "state.pt"
    ck = torch.load(state, map_location="cpu", weights_only=False)
    ck.pop("base")
    ck.pop("source_sha256")
    torch.save(ck, state)
    with pytest.raises(MemprobeError, match='loss is nonfinite'):
        run(resume=True)
    events = read_jsonl(log)
    assert any(r["event"] == "train_resume_legacy_identity_unchecked" for r in events)
    assert torch.load(state, map_location="cpu", weights_only=False)["state"]["opt_step"] == 2
