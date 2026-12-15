"""Workspace relocation must pass while all original integrity guards remain effective."""
import importlib.util
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from memprobe.config import load_config
from memprobe.manifest import MemprobeError

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('release_reproduce', ROOT / 'reproduce.py')
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


@pytest.fixture
def portable_workspace(tmp_path, monkeypatch):
    root = tmp_path / 'relocated checkout'
    # These tests need the bytes bound to the historical registration.
    # Only the fixture source changes. The launcher and all assertions remain active.
    rel = Path('data/manifests/context/e71f84ab1056/split_manifest.json')
    names = ['configs/confirmatory.yaml', 'docs/preregistration.json', 'env/requirements.lock.txt']
    names.extend(p.relative_to(ROOT).as_posix() for p in (ROOT / 'src/memprobe').rglob('*.py'))
    with zipfile.ZipFile(ROOT.parent / 'provenance/originals.zip') as snapshot:
        for name in names:
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(snapshot.read('ESM_1/' + name))
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(snapshot.read('ESM_1/results/' + rel.as_posix()))
    # The full generated-data check is exercised by CI separately. Here, isolate
    # the configuration/source/registration guards and record every prompt check.
    from memprobe.data import splits
    calls = []
    monkeypatch.setattr(splits, 'load_prompts', lambda cfg, split: calls.append((cfg.root, split)))
    return root, calls


def test_workspace_relocation_preserves_original_guards(portable_workspace):
    from memprobe.pipeline import verify_freeze
    root, calls = portable_workspace
    cfg = load_config(root / 'configs/confirmatory.yaml')
    # Before installing the adapter, the original verifier rejects relocation.
    original = getattr(verify_freeze, '_registered_verify', verify_freeze)
    with pytest.raises(MemprobeError, match='config_sha256'):
        original(SimpleNamespace(cfg=cfg))
    verify = launcher.install_portable_verification()
    result = verify(SimpleNamespace(cfg=cfg))
    assert result['config']['workspace'] != str(root)
    assert calls and all(path == root for path, _ in calls)
    assert len(calls) == 7


@pytest.mark.parametrize('change', ['setting', 'implementation', 'lock', 'manifest', 'registration'])
def test_relocation_does_not_accept_experimental_changes(portable_workspace, change):
    root, calls = portable_workspace
    cfg = load_config(root / 'configs/confirmatory.yaml')
    if change == 'setting':
        cfg = load_config(root / 'configs/confirmatory.yaml', overrides={'calibration': {'target_fpr': 0.1}})
    else:
        path = root / {
            'implementation': 'src/memprobe/pipeline.py',
            'lock': 'env/requirements.lock.txt',
            'manifest': 'data/manifests/context/e71f84ab1056/split_manifest.json',
            'registration': 'docs/preregistration.json',
        }[change]
        path.write_bytes(path.read_bytes() + b'\n')
    with pytest.raises(MemprobeError):
        launcher.install_portable_verification()(SimpleNamespace(cfg=cfg))
    assert not calls


def test_generated_prompt_validation_is_not_skipped(portable_workspace, monkeypatch):
    from memprobe.data import splits
    root, _ = portable_workspace
    def reject(*_):
        raise MemprobeError('prompt hash mismatch')
    monkeypatch.setattr(splits, 'load_prompts', reject)
    cfg = load_config(root / 'configs/confirmatory.yaml')
    with pytest.raises(MemprobeError, match='prompt hash mismatch'):
        launcher.install_portable_verification()(SimpleNamespace(cfg=cfg))
