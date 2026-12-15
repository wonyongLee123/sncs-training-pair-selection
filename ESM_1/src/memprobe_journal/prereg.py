"""Register specification sections, code hashes and decisions before execution. Verify inputs and log evaluation access."""
from __future__ import annotations

import json
import platform
import re
from pathlib import Path

from memprobe.manifest import MemprobeError, package_source_hash

from .common import now, sha, write_json

SPEC_NAME = "journal_experiment_spec_A1-A4.md"
REG_DIR = Path("reports") / "journal_prereg"
SECTIONS = {
    "A1": ["0.", "A1.", "5.", "6.", "7.", "8.", 'Finalized'],
    "A2": ["0.", "A2.", "5.", "7.", 'Finalized'],
    "A3": ["0.", "A3.", "5.", "7.", 'Finalized'],
    "A4": ["0.", "A4.", "5.", "7.", "8.", 'Finalized'],
}


def _norm(text: str) -> str:
    return text.replace("\r\n", "\n").strip() + "\n"


def spec_sections(root: Path) -> dict[str, str]:
    """Split at level-two headings and key each section by its first word."""
    text = (root / SPEC_NAME).read_text(encoding="utf-8").replace("\r\n", "\n")
    parts = re.split(r"(?m)^## ", text)
    out = {}
    for p in parts[1:]:
        key = p.split(None, 1)[0]
        out[key] = _norm("## " + p)
    return out


def section_hashes(root: Path, experiment: str) -> dict[str, str]:
    secs = spec_sections(root)
    import hashlib
    return {k: hashlib.sha256(secs[k].encode("utf-8")).hexdigest() for k in SECTIONS[experiment] if k in secs}


def code_hashes(root: Path, scripts: list[Path]) -> dict[str, str]:
    files = sorted({Path(s).resolve() for s in scripts} |
                   set((root / "src" / "memprobe_journal").resolve().glob("*.py")))
    out = {p.relative_to(root.resolve()).as_posix(): sha(p) for p in files}
    out["src/memprobe (package_source_hash)"] = package_source_hash()
    return out


def _env() -> dict:
    env = {"python": platform.python_version(), "platform": platform.platform()}
    for mod in ("numpy", "pandas", "sklearn", "scipy", "torch", "transformers", "peft"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001 — check availability only
            env[mod] = None
    return env


def reg_path(root: Path, experiment: str) -> Path:
    return root / REG_DIR / experiment / "prereg.json"


def register(root: Path, experiment: str, scripts: list[Path], criteria: dict, extra: dict | None = None) -> Path:
    p = reg_path(root, experiment)
    if p.exists():
        raise MemprobeError(f'{p} exists. Preserve the registration. For changes, move the directory to '
                            'archive, record the reason and register again.')
    spec = root / SPEC_NAME
    rec = {"experiment": experiment, "registered": now(), "spec": SPEC_NAME, "spec_sha256": sha(spec),
           "spec_section_sha256": section_hashes(root, experiment), "code_sha256": code_hashes(root, scripts),
           "criteria": criteria, "environment": _env(), **(extra or {})}
    write_json(p, rec)
    (p.parent / "spec_snapshot.md").write_text(spec.read_text(encoding="utf-8"), encoding="utf-8")
    log(root, experiment, "preregistered", spec_sha256=rec["spec_sha256"])
    return p


def verify(root: Path, experiment: str, scripts: list[Path]) -> dict:
    p = reg_path(root, experiment)
    if not p.exists():
        raise MemprobeError(f'Missing registration {p}. Run scripts/journal/preregister.py first.')
    rec = json.loads(p.read_text(encoding="utf-8"))
    problems = []
    cur_sec = section_hashes(root, experiment)
    for k, v in rec["spec_section_sha256"].items():
        if cur_sec.get(k) != v:
            problems.append(f'Specification section {k} changed after registration')
    # Rehash all registered files and require the current script to be registered.
    registered = [root / k for k in rec["code_sha256"] if not k.startswith("src/memprobe (") and (root / k).exists()]
    cur_code = code_hashes(root, registered + [Path(s) for s in scripts])
    for k, v in rec["code_sha256"].items():
        if cur_code.get(k) != v:
            problems.append(f'Code {k} changed or missing after registration')
    for k in cur_code:
        if k not in rec["code_sha256"]:
            problems.append(f'Unregistered code {k} (added later or from another experiment)')
    if problems:
        raise MemprobeError('Preregistration verification failed: ' + "; ".join(problems))
    return rec


def log(root: Path, experiment: str, event: str, **fields) -> None:
    p = root / REG_DIR / "access_log.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts": now(), "experiment": experiment, "event": event, **fields}
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


# ----------------------------------------------------------------------------- §A3-0
A3_0_TERMS = ["mlp", "MLP", "probe type", "classifier"]


def a3_0_check(root: Path) -> dict:
    """Check whether the original registration listed an MLP for test evaluation under §A3-0."""
    p = root / "docs" / "preregistration.json"
    out = {"file": "docs/preregistration.json", "terms": A3_0_TERMS, "matches": []}
    if not p.exists():
        out.update({"listed_for_test": False, "eval_split": "pilot", "reason": 'No registration document. Conservative default'})
        return out
    out["sha256"] = sha(p)
    lines = p.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines, 1):
        hits = [t for t in A3_0_TERMS if t in line]
        if hits:
            out["matches"].append({"line": i, "terms": hits, "text": line.strip()})
    pre = json.loads("\n".join(lines))
    cfg = pre.get("config", {})
    probe_type = cfg.get("probe", {}).get("type")
    planned = list(pre.get("planned_extensions", []))
    mlp_ext = cfg.get("extensions", {}).get("mlp_probe", {})
    listed = ("mlp" in str(probe_type).lower()) or any("mlp" in str(x).lower() for x in planned)
    out.update({"probe_type": probe_type, "planned_extensions": planned,
                "extensions.mlp_probe.enabled": mlp_ext.get("enabled"),
                "listed_for_test": bool(listed), "eval_split": "probe_test" if listed else "pilot",
                "reason": ('MLP listed among test probe families' if listed else
                           'Primary probe logistic_l2, extension mlp_probe disabled and absent from planned_extensions. '
                           'Evaluate the MLP as exploratory on the pilot split only.')})
    return out
