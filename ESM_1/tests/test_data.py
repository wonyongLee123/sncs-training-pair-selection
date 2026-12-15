"""TEST-01, TEST-02, TEST-03, TEST-04."""
import json
import shutil
from collections import defaultdict

import pytest
from conftest import make_cfg

from memprobe.data.splits import SPLITS, load_prompts, validate_data
from memprobe.labels import Behavior, label_completion, pair_type
from memprobe.manifest import MemprobeError, read_json, sha256_file, sha256_text
from memprobe.tasks import get_task


def test_validate_passes(data_ws):
    cfg = make_cfg(data_ws)
    rep = validate_data(cfg, log=lambda *a: None)
    assert rep["passed"]


def test_oracle_unique_and_conflict_TEST01(data_ws):
    cfg = make_cfg(data_ws)
    from memprobe.data.splits import DataPaths
    vocab = read_json(DataPaths(cfg).vocab)
    task = get_task("context")
    for sp in SPLITS:
        rows = load_prompts(cfg, sp)
        by = defaultdict(list)
        for r in rows:
            assert task.oracle(r["facts"], r["query"], vocab) == r["context_answer"]
            assert r["memorized_answer"] != r["context_answer"]
            by[r["pair_id"]].append(r)
        for rs in by.values():
            assert sorted(rs[0]["facts"]) == sorted(rs[1]["facts"])


def test_presence_twin_differs_by_one_color(data_ws):
    cfg = make_cfg(data_ws)
    rows = [r for r in load_prompts(cfg, "probe_pool") if r["variant_id"] == 0]
    by_origin = defaultdict(dict)
    for r in rows:
        by_origin[r["origin_id"]][r["presence_condition"]] = r
    n = 0
    for d in by_origin.values():
        if "present" in d:
            a, p = d["absent"], d["present"]
            diff = [(x, y) for x, y in zip(a["facts"], p["facts"]) if x != y]
            assert len(diff) == 1 and diff[0][1].endswith(f" is {p['memorized_answer']}.")
            assert a["fact_order"] == p["fact_order"] and a["group_id"] == p["group_id"]
            assert p["memorized_answer"] not in " ".join(a["facts"])
            n += 1
    assert n > 0


def test_no_split_leakage_TEST02(data_ws):
    cfg = make_cfg(data_ws)
    seen = {}
    for sp in SPLITS:
        for r in load_prompts(cfg, sp):
            for key in ("group_id", "origin_id", "prompt_sha256", "semantic_family_id"):
                prev = seen.setdefault((key, r[key]), sp)
                assert prev == sp


def test_variant_not_sorted_by_outcome_TEST04(data_ws):
    cfg = make_cfg(data_ws)
    rows = load_prompts(cfg, "probe_pool")
    # Randomize variant 0 rather than fixing identity or sorted order.
    ident = sum(1 for r in rows if r["variant_id"] == 0 and r["fact_order"] == sorted(r["fact_order"]))
    assert ident < len(rows) * 0.1
    for r in rows:
        n = r["num_facts"]
        assert r["order_positions_changed"] >= (n + 1) // 2


def test_label_parser_TEST03():
    ok = [(" Red.", "red", "blue", "eos", Behavior.M), ("BLUE ", "red", "blue", "newline", Behavior.G),
          ("ｒｅｄ", "red", "blue", "eos", Behavior.M)]
    for raw, m, g, stop, exp in ok:
        assert label_completion(raw, m, g, stop)[0] == exp
    bad = [("red because it is", "extra_text"), ("red and blue", "multiple_answers"), ("", "empty"),
           ("green", "other_answer"), ("red..", "other_answer")]
    for raw, reason in bad:
        b, _, r = label_completion(raw, "red", "blue", "eos")
        assert b == Behavior.O and r == reason
    assert label_completion("red", "red", "blue", "max_new_tokens")[2] == "max_length"
    assert pair_type("M", "G") == "MG"


def test_prompt_file_must_match_manifest(data_ws, tmp_path):
    from memprobe.data.splits import DataPaths

    ws = tmp_path / "ws"
    shutil.copytree(data_ws, ws)
    cfg = make_cfg(ws)
    path = DataPaths(cfg).prompts("probe_tune")
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(MemprobeError, match='prompt file hash'):
        load_prompts(cfg, "probe_tune")


def test_prompt_row_hash_must_match_text(data_ws, tmp_path):
    from memprobe.data.splits import DataPaths

    ws = tmp_path / "ws"
    shutil.copytree(data_ws, ws)
    cfg = make_cfg(ws)
    paths = DataPaths(cfg)
    path = paths.prompts("probe_tune")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[0]["prompt_sha256"] = "0" * 64
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    manifest = read_json(paths.split_manifest)
    manifest["splits"]["probe_tune"]["file_sha256"] = sha256_file(path)
    paths.split_manifest.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(MemprobeError, match='prompt_sha256 mismatch'):
        load_prompts(cfg, "probe_tune")


def test_changed_prompt_cannot_join_old_labels(sim_ws, tmp_path):
    from memprobe.data.splits import DataPaths
    from memprobe.dataset import load_split
    from memprobe.paths import LMPaths

    ws = tmp_path / "ws"
    shutil.copytree(sim_ws, ws)
    cfg = make_cfg(ws)
    paths = DataPaths(cfg)
    path = paths.prompts("probe_tune")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[0]["prompt"] = "ALTERED " + rows[0]["prompt"]
    rows[0]["prompt_sha256"] = sha256_text(rows[0]["prompt"])
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    manifest = read_json(paths.split_manifest)
    manifest["splits"]["probe_tune"]["file_sha256"] = sha256_file(path)
    paths.split_manifest.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(MemprobeError, match='prompt and collected label'):
        load_split(cfg, LMPaths(cfg, 11), "probe_tune", with_activations=False)
    from memprobe.report import data_table

    with pytest.raises(MemprobeError, match='prompt and collected label'):
        data_table(cfg, include_test=False)
