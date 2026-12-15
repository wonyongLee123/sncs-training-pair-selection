"""Check that the code, specification, configuration, and data manifests in this repository match the
hash-locked preregistration records. Read-only: the script only reads files and prints a report.

usage: python verify_preregistration.py [repo_root] [--all]

What is checked
  Main experiment (Pythia-1.4B; docs/preregistration.json, locked 2026-10-09)
    - sha256 of docs/preregistration.json equals the value stored in configs/confirmatory.yaml (freeze block)
    - the 41 implementation files under src/memprobe/ match their registered sha256
    - environment lock (env/requirements.lock.txt) and split manifest match their registered sha256
      (the shipped manifest in results/data/, and a regenerated one in data/ if present)
  Additional experiments A1-A4 (reports/journal_prereg/<exp>/prereg.json, registered 2026-10-18)
    - every registered specification section ("## " heading) matches journal_experiment_spec_A1-A4.md
    - registered code files and the hash of the whole src/memprobe package match
    - registered configurations and recorded inputs (A2/A3 summaries, A4 data manifest, A1 tokenizer
      prechecks) match
  The superseded first A1 registration (reports/journal_prereg/archive/) is also checked; its
  a1_evaluate.py hash is expected to differ (see ARCHIVE_REASON.json).

Status: OK = byte-identical; EXPECTED = documented change after registration; NOT INCLUDED = internal
planning document hashed at registration but not distributed; EOL = same content, different line endings.
Result files and logs are looked up first at the repository root and then under results/.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

args = [a for a in sys.argv[1:] if not a.startswith("--")]
ROOT = Path(args[0]).resolve() if args else Path(__file__).resolve().parent
SPEC = "journal_experiment_spec_A1-A4.md"
EXPECTED_MISMATCH = {
    ("archive/A1_20261018T203319Z", "scripts/journal/a1_evaluate.py"):
        "edited after the first registration; re-registered at 2026-10-18T20:57:17Z (ARCHIVE_REASON.json)",
}
# After LM-setting selection the runner wrote the selected (r, epoch) into the A1 configs
# (results/reports/journal_runs/run_log.jsonl, event 'config_filled'). This repository ships the configs as
# registered (null); if a rerun has filled them in, setting the two values back to null reproduces the hash.
RUNNER_FILLED = ("selected_memory_target_ratio", "selected_epoch")
REDACTION_MARK = "[public release: earlier draft title and venue removed"

results: list[tuple[str, str, str]] = []


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha(p: Path) -> str | None:
    return sha_bytes(p.read_bytes()) if p.exists() else None


def find(rel: str) -> Path:
    for base in (ROOT, ROOT / "results"):
        if (base / rel).exists():
            return base / rel
    return ROOT / rel


def check_file(item: str, path: Path, expected: str, scope: str = "*", optional: str | None = None) -> None:
    got = sha(path)
    if got == expected:
        results.append(("OK", item, ""))
    elif got is None:
        results.append(("NOT INCLUDED", item, optional) if optional else ("MISSING", item, ""))
    else:
        b = path.read_bytes()
        lf, crlf = b.replace(b"\r\n", b"\n"), b.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        why = EXPECTED_MISMATCH.get((scope, item))
        if expected in (sha_bytes(lf), sha_bytes(crlf)):
            results.append(("EOL", item, "same content, different line endings (check .gitattributes)"))
        elif why:
            results.append(("EXPECTED", item, why))
        else:
            results.append(("MISMATCH", item, f"expected {expected[:12]}…, got {got[:12]}…"))


def package_source_hash(pkg: Path) -> str:
    """Same as memprobe.manifest.package_source_hash, computed on the files in this repository."""
    h = hashlib.sha256()
    for p in sorted(pkg.rglob("*.py")):
        h.update(p.relative_to(pkg).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def spec_sections(text: str) -> dict[str, str]:
    """Same as memprobe_journal.prereg.spec_sections."""
    text = text.replace("\r\n", "\n")
    return {part.split(None, 1)[0]: ("## " + part).strip() + "\n" for part in re.split(r"(?m)^## ", text)[1:]}


def freeze_block(cfg_path: Path) -> dict:
    out, inside = {}, False
    for line in cfg_path.read_text(encoding="utf-8").splitlines():
        if re.match(r"^freeze:\s*$", line):
            inside = True
            continue
        if inside:
            m = re.match(r"^\s+(\w+):\s*['\"]?([0-9a-f]{64})['\"]?\s*$", line)
            if m:
                out[m.group(1)] = m.group(2)
            elif line and not line.startswith((" ", "\t")):
                break
    return out


# ------------------------------------------------------------------ main experiment
pre_p = ROOT / "docs" / "preregistration.json"
pre = json.loads(pre_p.read_text(encoding="utf-8"))
check_file("docs/preregistration.json (vs configs/confirmatory.yaml freeze)", pre_p,
           freeze_block(ROOT / "configs" / "confirmatory.yaml").get("preregistration_sha256", "?"))
check_file("env/requirements.lock.txt", ROOT / "env" / "requirements.lock.txt", pre["environment_lock_sha256"])
man_rel = "data/manifests/context/e71f84ab1056/split_manifest.json"
present = [(p, label) for p, label in ((ROOT / "results" / man_rel, "results/"), (ROOT / man_rel, ""))
           if p.exists()]
if not present:
    results.append(("MISSING", man_rel, ""))
for p, label in present:  # shipped copy and, after `make-data`, the regenerated one
    check_file(f"{label}{man_rel}", p, pre["split_manifest_sha256"])
for rel, h in pre["implementation"].items():
    check_file(rel, ROOT / rel, h)
note = "internal planning document hashed at registration; not distributed"
for name, h in pre["analysis_protocol"].get("supporting_documents", {}).items():
    check_file(f"docs/{name}", ROOT / "docs" / name, h, optional=note)
check_file("docs/novelty_matrix.csv", ROOT / "docs" / "novelty_matrix.csv", pre["novelty_matrix"]["sha256"],
           optional=note)
n_main = len(results)

# ------------------------------------------------------------------ additional experiments A1-A4
spec_text = (ROOT / SPEC).read_text(encoding="utf-8")
spec_now = spec_sections(spec_text)
pkg_hash = package_source_hash(ROOT / "src" / "memprobe")
for exp, sub in (("A1", "A1"), ("A2", "A2"), ("A3", "A3"), ("A4", "A4"), ("A1", "archive/A1_20261018T203319Z")):
    d = ROOT / "reports" / "journal_prereg" / sub
    rec = json.loads((d / "prereg.json").read_text(encoding="utf-8"))
    tag = f"[{sub}]"
    for k, h in rec["spec_section_sha256"].items():
        ok = k in spec_now and sha_bytes(spec_now[k].encode("utf-8")) == h
        results.append(("OK" if ok else "MISMATCH", f"{tag} spec section '{k}'", ""))
    snap = d / "spec_snapshot.md"  # full specification at registration; kept in the original project only
    if snap.exists():
        check_file(f"{tag} spec_snapshot.md", snap, rec["spec_sha256"])
    else:
        results.append(("NOT INCLUDED", f"{tag} spec_snapshot.md (whole-file copy)",
                        "the registered sections are checked above"))
    for rel, h in rec["code_sha256"].items():
        if rel.startswith("src/memprobe ("):
            results.append(("OK" if pkg_hash == h else "MISMATCH", f"{tag} {rel}", ""))
        else:
            check_file(rel, ROOT / rel, h, scope=sub)
            s, i, dt = results.pop()
            results.append((s, f"{tag} {i}", dt))
    for name, v in (rec.get("section5_inputs") or {}).items():
        rel = f"reports/{'A3_mlp' if name == 'A3' else 'A2_nested_cv'}/summary.json"
        check_file(f"{tag} {name} {rel}", find(rel), v["summary_sha256"])
    if rec.get("a4_data"):
        rel = rec["a4_data"]["manifest"]
        shipped, regen = ROOT / "results" / rel, ROOT / rel
        if shipped.exists() or not regen.exists():
            check_file(f"{tag} results/{rel}" if shipped.exists() else f"{tag} {rel}",
                       shipped if shipped.exists() else regen, rec["a4_data"]["manifest_sha256"])
        if regen.exists():  # regenerated by a4_make_data.py: compare the problems file it describes
            check_file(f"{tag} {rel}", regen, rec["a4_data"]["manifest_sha256"])
            s, i, dt = results.pop()
            if s == "MISMATCH":
                m = json.loads(regen.read_text(encoding="utf-8"))
                if m.get("file_sha256") == rec["a4_data"]["problems_sha256"] and m.get("seed") == rec["a4_data"]["seed"]:
                    s, dt = "OK", "regenerated: same problems file (sha256) and seed; only the creation time differs"
            results.append((s, i, dt))
    for cfg_name, m in (rec.get("models") or {}).items():
        cfg_p = ROOT / "configs" / cfg_name
        check_file(f"{tag} configs/{cfg_name}", cfg_p, m["config_sha256"])
        s, i, dt = results.pop()
        if s == "MISMATCH":
            text = cfg_p.read_bytes().decode("utf-8")
            for key in RUNNER_FILLED:
                text = re.sub(rf"(?m)^([ \t]+{key}:[ \t]*)([^\s#]+)", lambda mm: mm.group(1) + "null", text, count=1)
            if sha_bytes(text.encode("utf-8")) == m["config_sha256"]:
                s, dt = "OK", "after setting the runner-filled selected_* values back to null"
        results.append((s, i, dt))
        out_dir = "A1_olmo" if "olmo" in cfg_name else "A1b_pythia410m"
        rel = f"reports/{out_dir}/precheck_tokenizer.json"
        check_file(f"{tag} {rel}", find(rel), m["precheck_sha256"])

# ------------------------------------------------------------------ report
width = max(len(i) for _, i, _ in results)
for status, item, detail in results:
    if status != "OK" or detail or "--all" in sys.argv:
        print(f"{status:12s} {item:{width}s} {detail}")
counts: dict[str, int] = {}
for s, _, _ in results:
    counts[s] = counts.get(s, 0) + 1
print(f"\nmain experiment: {n_main} checks; additional experiments: {len(results) - n_main} checks")
print("summary:", ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
if REDACTION_MARK in spec_text.split("\n## ", 1)[0]:
    print("note: one header line of the specification above the first section (outside every registered "
          "section) was edited for the public release")
sys.exit(1 if counts.get("MISMATCH") or counts.get("MISSING") else 0)
