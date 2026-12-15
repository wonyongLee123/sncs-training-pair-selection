"""Track lineage, hashes and atomic storage. Stage writes in the destination directory, replace atomically and reject incompatible reuse."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

IMPLEMENTATION_VERSION = "1.0.0"

SECRET_KEY_HINTS = ("token", "secret", "password", "api_key", "apikey", "credential", "hf_")


class StageState(str, Enum):
    PLANNED = "PLANNED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    INVALID = "INVALID"


class MemprobeError(RuntimeError):
    """Invalid input or research contract violation with a corrective message."""


class InsufficientPoolError(MemprobeError):
    """INSUFFICIENT_POOL: stop without replacement, reducing N or borrowing test inputs."""


# ----------------------------------------------------------------------------- hashing
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def canonical_json(obj: Any) -> str:
    return json.dumps(to_jsonable(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_json(obj: Any) -> str:
    return sha256_text(canonical_json(obj))


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def derive_seed(*parts: Any) -> int:
    """Derive a deterministic seed across platforms and processes."""
    key = "|".join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big") % (2**32)


def short(h: str, n: int = 12) -> str:
    return h[:n]


# ----------------------------------------------------------------------------- json helpers
def to_jsonable(obj: Any) -> Any:
    """Convert NumPy, pandas, paths and enums to JSON values. Map nonfinite floats to None."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    return obj


def dumps_strict(obj: Any, indent: int | None = 2) -> str:
    return json.dumps(to_jsonable(obj), indent=indent, ensure_ascii=False, allow_nan=False, sort_keys=False)


def redact(obj: Any) -> Any:
    """Redact sensitive fields by key before logging."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if any(h in str(k).lower() for h in SECRET_KEY_HINTS):
                out[k] = "***REDACTED***"
            else:
                out[k] = redact(v)
        return out
    if isinstance(obj, list):
        return [redact(v) for v in obj]
    return obj


# ----------------------------------------------------------------------------- atomic writes
def _atomic_replace(path: Path, writer) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp_path = Path(tmp)
    try:
        writer(tmp_path)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def atomic_write_text(path: Path, text: str) -> None:
    def w(p: Path) -> None:
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)

    _atomic_replace(path, w)


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, dumps_strict(obj) + "\n")


def atomic_write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    n = 0
    lines = []
    for r in rows:
        lines.append(dumps_strict(r, indent=None))
        n += 1
    atomic_write_text(path, "\n".join(lines) + ("\n" if lines else ""))
    return n


def atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    if arr.dtype == object:
        raise MemprobeError('Object dtype arrays cannot be saved (SRS §16.5).')

    def w(p: Path) -> None:
        with open(p, "wb") as f:
            np.save(f, arr, allow_pickle=False)

    _atomic_replace(path, w)


def atomic_save_npz(path: Path, **arrays: np.ndarray) -> None:
    def w(p: Path) -> None:
        with open(p, "wb") as f:
            np.savez(f, **arrays)

    _atomic_replace(path, w)


def atomic_write_parquet(path: Path, df) -> None:  # df: pandas.DataFrame
    def w(p: Path) -> None:
        df.to_parquet(p, index=False)

    _atomic_replace(path, w)


def read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def iter_jsonl(path: Path) -> Iterator[dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_npy(path: Path) -> np.ndarray:
    return np.load(path, allow_pickle=False)


# ----------------------------------------------------------------------------- code provenance
def git_info(repo_dir: Path | None = None) -> dict:
    repo_dir = repo_dir or Path.cwd()
    info: dict[str, Any] = {"commit": None, "dirty": None, "patch_sha256": None}
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_dir, capture_output=True, text=True,
                                timeout=10)
        if commit.returncode != 0:
            info["note"] = 'Outside a Git repository. Use Git for version tracking.'
            return info
        info["commit"] = commit.stdout.strip()
        diff = subprocess.run(["git", "diff", "HEAD"], cwd=repo_dir, capture_output=True, text=True, timeout=30)
        info["dirty"] = bool(diff.stdout.strip())
        info["patch_sha256"] = sha256_text(diff.stdout) if diff.stdout.strip() else None
    except (OSError, subprocess.SubprocessError) as e:  # Git unavailable
        info["note"] = f"git unavailable: {type(e).__name__}"
    return info


def package_source_hash() -> str:
    """Hash the memprobe package sources for change detection."""
    root = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        h.update(p.relative_to(root).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


# ----------------------------------------------------------------------------- event log & stage status
class EventLog:
    """Write JSONL and human-readable console logs."""

    def __init__(self, path: Path, echo: bool = True):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.echo = echo

    def log(self, event: str, level: str = "INFO", **fields: Any) -> None:
        rec = {"ts": now_iso(), "level": level, "event": event, **redact(fields)}
        line = dumps_strict(rec, indent=None)
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")
        if self.echo:
            extras = " ".join(f"{k}={v}" for k, v in fields.items() if not isinstance(v, (dict, list)))
            print(f"[{rec['ts']}] {level:5s} {event} {extras}", file=sys.stderr, flush=True)


@dataclass
class StageTracker:
    path: Path
    log: EventLog
    status: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if Path(self.path).exists():
            self.status = read_json(self.path)

    def set(self, stage: str, state: StageState, **info: Any) -> None:
        self.status[stage] = {"state": state.value, "updated": now_iso(), **to_jsonable(info)}
        atomic_write_json(self.path, self.status)
        self.log.log("stage_status", stage=stage, state=state.value)

    def get(self, stage: str) -> str | None:
        rec = self.status.get(stage)
        return rec["state"] if rec else None


class Stage:
    """Record RUNNING, SUCCEEDED or FAILED on entry and exit."""

    def __init__(self, tracker: StageTracker, name: str, **info: Any):
        self.tracker, self.name, self.info = tracker, name, info

    def __enter__(self) -> "Stage":
        self.tracker.set(self.name, StageState.RUNNING, **self.info)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc is None:
            self.tracker.set(self.name, StageState.SUCCEEDED, **self.info)
        else:
            self.tracker.set(self.name, StageState.FAILED, error=f"{exc_type.__name__}: {exc}", **self.info)
        return False


def guard_existing(path: Path, expected_key: dict, what: str) -> bool:
    """Return False for new outputs and True for matching lineage. Reject mismatches without overwriting."""
    key_path = Path(path) / "lineage_key.json"
    if not key_path.exists():
        return False
    old = read_json(key_path)
    if sha256_json(old) != sha256_json(expected_key):
        diff = sorted(k for k in set(old) | set(expected_key) if old.get(k) != expected_key.get(k))
        raise MemprobeError(
            f'{what}: prior output {path} has incompatible lineage. Differences: {diff}. '
            'Preserving prior outputs. Change run_name or model profile.'
        )
    return True


def write_lineage(path: Path, key: dict) -> None:
    atomic_write_json(Path(path) / "lineage_key.json", key)


def environment_brief() -> dict:
    return {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine()}
