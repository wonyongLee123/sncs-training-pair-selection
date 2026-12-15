"""Verify the English release and reconstruct the original public files (Python 3.11)."""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
ASSET = "ESM_2_EN.zip"
ORIGINALS = ROOT / "provenance/originals.zip"


def relative(name):
    path = PurePosixPath(name)
    if (not path.parts or path.is_absolute() or ".." in path.parts or "\\" in name
            or ":" in name or path.as_posix() != name or ".git" in path.parts):
        raise ValueError(f"Unsafe path {name!r}")
    return path


def check(directory, full=True):
    seen = set()
    for line in (directory / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        if name == ASSET and not full:
            continue
        path = directory / relative(name)
        if name in seen or path.is_symlink() or not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError(f"Unsafe or duplicate path {name}")
        with path.open("rb") as src:
            actual = hashlib.file_digest(src, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")
        seen.add(name)
    if not seen:
        raise ValueError("Empty manifest")
    print(f"{directory.name}: verified {len(seen)} file hashes.", flush=True)


def restore(dest, full):
    """Write to a new directory only. Unchanged follow-up files come from the release asset."""
    dest.mkdir(parents=True, exist_ok=False)
    with ZipFile(ORIGINALS) as originals:
        def write(archive, name):
            path = relative(name)
            if path.parts[0] not in ("ESM_1", "ESM_2"):
                raise ValueError(name)
            target = dest / path
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as src, target.open("xb") as out:
                shutil.copyfileobj(src, out)

        for name in originals.namelist():
            if name.startswith("ESM_1/"):
                write(originals, name)
        if full:
            with ZipFile(ROOT / ASSET) as release:
                replacements = set(originals.namelist())
                for name in release.namelist():
                    if not name.startswith("ESM_2/"):
                        raise ValueError(name)
                    write(originals if name in replacements else release, name)
    check(dest / "ESM_1")
    if full:
        check(dest / "ESM_2")
    subprocess.run([sys.executable, "-I", "-B", "verify_preregistration.py"],
                   cwd=dest / "ESM_1", check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help=f"Also check {ASSET} beside this script.")
    parser.add_argument("--restore", type=Path, help="Retain original public files in a new directory.")
    args = parser.parse_args()
    if args.full and not (ROOT / ASSET).is_file():
        parser.error(f"Download {ASSET} from the matching release and place it beside this script.")
    check(ROOT, args.full)
    check(ROOT / "ESM_1")
    if args.restore:
        restore(args.restore, args.full)
        print(f"Restored original files in {args.restore}")
    else:
        with tempfile.TemporaryDirectory() as temp:
            restore(Path(temp) / "original", args.full)
    print("Verification passed.")


if __name__ == "__main__":
    main()
