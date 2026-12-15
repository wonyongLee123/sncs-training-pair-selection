"""CPU tests on a tiny random GPT-NeoX. Skip when torch is unavailable."""
import shutil

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from memprobe.manifest import EventLog, MemprobeError  # noqa: E402
from memprobe.paths import LMPaths  # noqa: E402

from conftest import make_cfg  # noqa: E402

pytestmark = pytest.mark.lm


@pytest.fixture(scope="module")
def tiny_ws(data_ws, tmp_path_factory):
    ws = tmp_path_factory.mktemp("ws_tiny")
    shutil.copytree(data_ws, ws, dirs_exist_ok=True)
    cfg = make_cfg(ws, model="tiny-random")
    from memprobe.lm.train import train_lm
    meta = train_lm(cfg, 11, 0.5, log=EventLog(ws / "t.jsonl", echo=False))
    return ws, cfg, meta


def test_lora_attached_TEST05(tiny_ws):
    _, cfg, meta = tiny_ws
    assert meta["lora"]["n_target_modules"] > 0 and meta["lora"]["trainable_params"] > 0
    assert meta["adapter_effect_max_abs"] > 0
    from memprobe.lm.models import find_lora_targets, load_base_model
    bad = make_cfg(tiny_ws[0], model="tiny-random", model_profiles={"tiny-random": {"lora_target_modules": ["q_proj"]}})
    with pytest.raises(MemprobeError):
        find_lora_targets(bad, load_base_model(bad))


def test_last_nonpad_index_TEST06():
    from memprobe.lm.collect import last_nonpad_index
    m = np.array([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    assert last_nonpad_index(m).tolist() == [4, 4, 2]


def test_batch_matches_batch1_TEST07(tiny_ws):
    _, cfg, _ = tiny_ws
    from memprobe.data.splits import load_prompts
    from memprobe.lm.collect import ActivationHook, _extract_batch
    from memprobe.lm.models import device, get_blocks, load_adapted, load_tokenizer
    lp = LMPaths(cfg, 11)
    tok = load_tokenizer(cfg)
    model = load_adapted(cfg, lp.adapter())
    blocks, *_ = get_blocks(cfg, model)
    h = ActivationHook(blocks[len(blocks) - 1], "last")
    prompts = [r["prompt"] for r in load_prompts(cfg, "probe_tune")[:6]]
    batched, _ = _extract_batch(model, tok, prompts, [h], device())
    single = np.concatenate([_extract_batch(model, tok, [p], [h], device())[0][0] for p in prompts])
    h.remove()
    assert np.allclose(batched[0], single, atol=1e-4)


def test_collect_cache_and_resume_TEST16_17(tiny_ws):
    ws, cfg, _ = tiny_ws
    from memprobe.lm.collect import collect
    lp = LMPaths(cfg, 11)
    log = EventLog(ws / "c.jsonl", echo=False)
    s1 = collect(cfg, 11, "probe_tune", log=log)
    first = lp.labels("probe_tune").read_text(encoding="utf-8")
    # Simulate interruption by removing the last shard marker. Only that shard should rerun.
    work = lp.collect_work("probe_tune")
    markers = sorted(work.glob("shard_*.done.json"))
    markers[-1].unlink()
    s2 = collect(cfg, 11, "probe_tune", log=log)
    assert s1["rows"] == s2["rows"]
    assert lp.labels("probe_tune").read_text(encoding="utf-8").replace("elapsed_ms", "") .count("row_uid") == \
        first.count("row_uid")
    # Invalidate cache after adapter changes.
    import json
    key = work / "cache_key.json"
    d = json.loads(key.read_text(encoding="utf-8"))
    d["adapter_sha256"] = "different"
    key.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(MemprobeError):
        collect(cfg, 11, "probe_tune", log=log)
