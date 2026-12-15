"""Reject altered releases and ensure supplement archives contain only verified distribution files."""
import hashlib
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verify_release import verify
from package_release import package


def small_release(tmp_path):
    root = tmp_path / 'release'
    root.mkdir()
    (root / 'README.md').write_bytes(b'verified release\n')
    expected = hashlib.sha256((root / 'README.md').read_bytes()).hexdigest()
    (root / 'SHA256SUMS.txt').write_text(f'{expected}  README.md\n', encoding='utf-8')
    return root


def test_modified_and_unlisted_files_fail(tmp_path):
    root = small_release(tmp_path)
    (root / 'README.md').write_bytes(b'changed\n')
    (root / 'unreviewed.txt').write_bytes(b'not in the release manifest')
    _, errors = verify(root, strict=True)
    assert 'MISMATCH README.md' in errors
    assert 'UNLISTED unreviewed.txt' in errors


@pytest.mark.parametrize('name', ['../outside.txt', '/absolute.txt', 'C:/outside.txt', 'src/../README.md', '.git/config'])
def test_manifest_rejects_paths_outside_release(tmp_path, name):
    root = small_release(tmp_path)
    (root / 'SHA256SUMS.txt').write_text(f'{"0" * 64}  {name}\n', encoding='utf-8')
    with pytest.raises(ValueError):
        verify(root)


def test_archive_excludes_history_and_rerun_outputs(tmp_path):
    root = small_release(tmp_path)
    for name in ['.git/config', 'data/private-run.txt', '__pycache__/module.pyc']:
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b'must not be packaged')
    one, two = tmp_path / 'one.zip', tmp_path / 'two.zip'
    checksum, _ = package(root, one)
    package(root, two)
    assert one.read_bytes() == two.read_bytes()
    with zipfile.ZipFile(one) as archive:
        assert set(archive.namelist()) == {'README.md', 'SHA256SUMS.txt'}
        extracted = tmp_path / 'extracted'
        archive.extractall(extracted)
        assert verify(extracted, strict=True)[1] == []
    assert checksum == hashlib.sha256(one.read_bytes()).hexdigest()
    assert one.with_name('one.zip.sha256').read_text().split()[0] == checksum


def test_archive_refuses_tampering_and_replacement(tmp_path):
    root = small_release(tmp_path)
    destination = tmp_path / 'code.zip'
    destination.write_bytes(b'previous artifact')
    with pytest.raises(ValueError, match='Refusing to replace'):
        package(root, destination)
    assert destination.read_bytes() == b'previous artifact'
    (root / 'README.md').write_bytes(b'changed')
    with pytest.raises(ValueError, match='verification failed'):
        package(root, tmp_path / 'new.zip')
