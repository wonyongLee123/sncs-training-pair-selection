"""Freeze and verify registration (SRS §§8.2, 20.1)."""
import shutil

import pytest

from memprobe.config import load_config
from memprobe.manifest import MemprobeError, atomic_write_text

from conftest import ROOT


def _confirmatory(ws, freeze=None, **extra):
    shutil.copy(ROOT / "configs" / "smoke.yaml", ws / "configs" / "smoke.yaml") if (ws / "configs").exists() else None
    ov = {"workspace": str(ws), "phase": "confirmatory", "active_model": "hf",
          "model_profiles": {"hf": {"id": "EleutherAI/pythia-410m", "revision": "a" * 40,
                                    "tokenizer_revision": "a" * 40, "dtype": "float32"}}}
    if freeze:
        ov["freeze"] = freeze
    ov.update(extra)
    return load_config(ws / "configs" / "smoke.yaml", overrides=ov, allow_unfrozen=freeze is None)


def test_freeze_and_verify(data_ws, tmp_path):
    ws = tmp_path / "ws"
    shutil.copytree(data_ws, ws)
    atomic_write_text(ws / "env" / "requirements.lock.txt", "numpy==x\n")
    cfg = _confirmatory(ws)
    from memprobe.governance import freeze
    out = freeze(cfg, log=lambda *a: None)
    with pytest.raises(MemprobeError):  # Preserve existing registration documents.
        freeze(cfg, log=lambda *a: None)
    fz = {"environment_lock_sha256": out["environment_lock_sha256"],
          "split_manifest_sha256": out["split_manifest_sha256"],
          "preregistration_sha256": out["preregistration_sha256"]}
    cfg2 = _confirmatory(ws, freeze=fz)
    from memprobe.pipeline import verify_freeze

    class Ctx:
        pass
    c = Ctx()
    c.cfg = cfg2
    verify_freeze(c)  # Pass
    # Reject configuration changes.
    c.cfg = _confirmatory(ws, freeze=fz, calibration={"target_fpr": 0.1})
    with pytest.raises(MemprobeError):
        verify_freeze(c)
    # Reject environment lock changes.
    c.cfg = cfg2
    atomic_write_text(ws / "env" / "requirements.lock.txt", "numpy==y\n")
    with pytest.raises(MemprobeError):
        verify_freeze(c)
    atomic_write_text(ws / "env" / "requirements.lock.txt", "numpy==x\n")
    from memprobe.data.splits import DataPaths

    prompt_path = DataPaths(cfg2).prompts("probe_tune")
    prompt_path.write_text(prompt_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(MemprobeError, match='prompt file hash'):
        verify_freeze(c)


def test_confirmatory_rejects_nulls(data_ws):
    with pytest.raises(MemprobeError):
        load_config(ROOT / "configs" / "confirmatory.yaml", overrides={"workspace": str(data_ws),
                    "training": {"selected_epoch": None}, "freeze": {"preregistration_sha256": None}})


def test_freeze_records_future_scope_baseline_and_partial_literature(data_ws, tmp_path):
    from types import SimpleNamespace

    from memprobe.governance import freeze
    from memprobe.manifest import read_json
    from memprobe.pipeline import verify_freeze

    ws = tmp_path / "ws"
    shutil.copytree(data_ws, ws)
    atomic_write_text(ws / "env" / "requirements.lock.txt", "numpy==x\n")
    atomic_write_text(ws / "docs" / "novelty_matrix.csv",
                      "paper_id,status\ncomplete,paper_checked\nlimited,partial_primary_access\n")
    implementation = ws / "src" / "memprobe" / "analysis.py"
    atomic_write_text(implementation, "VALUE = 1\n")
    cfg = _confirmatory(ws, evaluation={"hypothesis_scheme": "retained_2026_10_04",
                        "interval": "percentile_97_5", "independent_model_scope": "future_work"},
                        selection={"conditions": ["A", "B", "C_0.125", "C_0.25", "C"]},
                        controls={"output_logit_baseline": True})
    hashes = freeze(cfg, log=lambda *a: None)
    doc = read_json(ws / "docs" / "preregistration.json")
    assert 'Future work' in doc["hypotheses"]["H4"]
    assert doc["analysis_protocol"]["output_logit_baseline"]["O"].startswith("Negative")
    assert doc["novelty_matrix"]["review_complete"] is False
    assert doc["novelty_matrix"]["status_counts"]["partial_primary_access"] == 1
    assert doc["novelty_matrix"]["unresolved"] == [{"paper_id": "limited", "status": "partial_primary_access"}]
    frozen = load_config(ws / "configs" / "smoke.yaml", overrides={**cfg.hash_payload(), "freeze": hashes})
    verify_freeze(SimpleNamespace(cfg=frozen))
    atomic_write_text(implementation, "VALUE = 2\n")
    with pytest.raises(MemprobeError, match='Implementation changed'):
        verify_freeze(SimpleNamespace(cfg=frozen))


def test_env_check_can_load_before_freeze(data_ws):
    from memprobe.cli import _cfg, build_parser
    # env-check is the prerequisite of freeze, so it must accept unfilled freeze hashes.
    args = build_parser().parse_args(["env-check", "--config", str(ROOT / "configs" / "confirmatory.yaml"),
                                     "--workspace", str(data_ws)])
    assert _cfg(args).phase == "confirmatory"
