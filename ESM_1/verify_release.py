"""Verify the release SHA-256 manifest using only Python's standard library."""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import re
from pathlib import Path, PurePosixPath


def manifest(root):
    entries = {}
    for number, line in enumerate((root / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines(), 1):
        match = re.fullmatch(r'([0-9a-f]{64})  (.+)', line)
        if not match:
            raise ValueError(f'Invalid manifest line {number}')
        expected, name = match.groups()
        rel = PurePosixPath(name)
        if (rel.is_absolute() or '..' in rel.parts or '.git' in rel.parts or '\\' in name or ':' in name
                or name in entries or name != rel.as_posix() or name == 'SHA256SUMS.txt'):
            raise ValueError(f'Unsafe or duplicate manifest path: {name}')
        entries[name] = expected
    if not entries:
        raise ValueError('The manifest is empty')
    return entries


def generated(name):
    parts = PurePosixPath(name).parts
    if name in {'SHA256SUMS.txt', '.release_build', 'docs/test_access_log.jsonl',
                'docs/rerun_compatibility.jsonl', 'docs/freeze_snippet.yaml',
                'reports/journal_prereg/access_log.jsonl'}:
        return True
    if any(p in {'.git', '__pycache__', '.pytest_cache', '.ruff_cache', '.venv'}
           or p.endswith('.egg-info') for p in parts):
        return True
    if parts[0] in {'artifacts', 'runs', 'data', 'dist'}:
        return True
    if parts[0] == 'reports' and (len(parts) < 2 or parts[1] != 'journal_prereg'):
        return True
    return any(fnmatch.fnmatch(name, pattern) for pattern in ('*.pyc', '*.parquet', '*.npz', '*.safetensors'))


def verify(root, strict=False):
    root = Path(root).resolve()
    entries = manifest(root)
    errors = []
    for name, expected in entries.items():
        path = root / name
        if not path.resolve().is_relative_to(root) or path.is_symlink():
            errors.append(f'UNSAFE {name}')
        elif not path.is_file():
            errors.append(f'MISSING {name}')
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            errors.append(f'MISMATCH {name}')
    if strict:
        for path in root.rglob('*'):
            name = path.relative_to(root).as_posix()
            if path.is_file() and name not in entries and not generated(name):
                errors.append(f'UNLISTED {name}')
    return entries, errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', nargs='?', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--strict', action='store_true', help='also reject unexpected distribution files')
    args = parser.parse_args(argv)
    try:
        entries, errors = verify(args.root, args.strict)
    except (ValueError, OSError) as exc:
        print(f'FAIL {exc}')
        return 1
    for error in errors:
        print(error)
    print(f'SHA256: {len(entries) - sum(not e.startswith("UNLISTED") for e in errors)}/{len(entries)} matched; '
          f'{len(errors)} errors')
    return int(bool(errors))


if __name__ == '__main__':
    raise SystemExit(main())
