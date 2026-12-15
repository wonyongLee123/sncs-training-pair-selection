"""Create a deterministic, verified code supplement without Git history or generated outputs."""
from __future__ import annotations

import argparse
import hashlib
import io
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_release import verify


def package(root, destination):
    root, destination = Path(root).resolve(), Path(destination).resolve()
    if destination.is_relative_to(root):
        raise ValueError('Write the archive outside the release checkout')
    entries, errors = verify(root, strict=True)
    if errors:
        raise ValueError('Release verification failed: ' + '; '.join(errors))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted([*entries, 'SHA256SUMS.txt']):
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, (root / name).read_bytes(), compresslevel=9)
    data = buffer.getvalue()
    if len(data) > 100_000_000:
        raise ValueError('The supplementary ZIP exceeds 100 MB')
    checksum = hashlib.sha256(data).hexdigest()
    sidecar = destination.with_name(destination.name + '.sha256')
    checksum_text = f'{checksum}  {destination.name}\n'
    for path, content in ((destination, data), (sidecar, checksum_text.encode('utf-8'))):
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f'Refusing to replace a different existing artifact: {path}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    sidecar.write_bytes(checksum_text.encode('utf-8'))
    return checksum, len(data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        checksum, size = package(args.root, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')
    print(f'{args.output}: {size} bytes\nSHA256 {checksum}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
