"""Assign whole structure families to splits before generating examples within each split. Check leakage by group and problem identity and keep both order variants together."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..config import Config
from ..manifest import (MemprobeError, atomic_write_json, atomic_write_jsonl, derive_seed, read_json, read_jsonl,
                        sha256_file, sha256_text)
from ..tasks.base import PROMPT_REQUIRED_FIELDS, get_task

SPLITS = ["lm_train", "lm_dev", "pilot", "probe_pool", "probe_tune", "probe_calibration", "probe_test"]
SIZE_FIELD = {"lm_dev": "lm_dev_pairs", "pilot": "pilot_pairs", "probe_pool": "probe_pool_pairs",
              "probe_tune": "probe_tune_pairs", "probe_calibration": "probe_calibration_pairs",
              "probe_test": "probe_test_pairs"}


class DataPaths:
    def __init__(self, cfg: Config):
        key = cfg.data_key()
        task = cfg.data.task
        base = cfg.root / "data"
        self.vocab = base / "vocabulary" / task / key / "vocabulary.json"
        self.prompts_dir = base / "prompts" / task / key
        self.manifest_dir = base / "manifests" / task / key
        self.split_manifest = self.manifest_dir / "split_manifest.json"
        self.audit = self.manifest_dir / "data_audit.json"
        self.key = key

    def prompts(self, split: str) -> Path:
        return self.prompts_dir / f"{split}.jsonl"


def split_problem_targets(cfg: Config) -> dict[str, int]:
    s = cfg.data.sizes
    t = {sp: getattr(s, f) for sp, f in SIZE_FIELD.items()}
    t["lm_train"] = int(math.ceil(s.lm_train_prompts / 2))  # Two prompts per problem
    return t


def assign_families(families: list[dict], fractions: dict[str, float], seed: int) -> dict[str, list[dict]]:
    """Stratify families by applicability and allocate counts by largest remainder."""
    rng = np.random.default_rng(seed)
    out: dict[str, list[dict]] = {sp: [] for sp in SPLITS}
    for applicable in (True, False):
        stratum = [f for f in families if f["presence_applicable"] == applicable]
        stratum.sort(key=lambda f: f["family_id"])
        rng.shuffle(stratum)
        n = len(stratum)
        raw = {sp: fractions[sp] * n for sp in SPLITS}
        cnt = {sp: int(math.floor(v)) for sp, v in raw.items()}
        rem = n - sum(cnt.values())
        for sp in sorted(SPLITS, key=lambda s: (-(raw[s] - cnt[s]), SPLITS.index(s)))[:rem]:
            cnt[sp] += 1
        i = 0
        for sp in SPLITS:
            out[sp].extend(stratum[i:i + cnt[sp]])
            i += cnt[sp]
    for sp in SPLITS:
        if not out[sp]:
            raise MemprobeError(f'Split {sp} received zero structure groups out of {len(families)}. '
                                'Adjust data.group_fractions or widen fact_count_range (SRS §7.3).')
    return out


def generate_split(cfg: Config, split: str, fams: list[dict], vocab: dict, n_problems: int,
                   na_fraction: float) -> tuple[list[dict], Counter]:
    task = get_task(cfg.data.task)
    rng = np.random.default_rng(derive_seed("generate", cfg.seeds.data, cfg.data_key(), split))
    app = [f for f in fams if f["presence_applicable"]]
    na = [f for f in fams if not f["presence_applicable"]]
    rows: list[dict] = []
    discards: Counter = Counter()
    seen_pairs: set[str] = set()
    pairs = 0
    q_na = (2 * na_fraction / (1 + na_fraction)) if cfg.data.presence_pairs else 0.0
    tries = 0
    while pairs < n_problems:
        tries += 1
        if tries > n_problems * 50 + 1000:
            raise MemprobeError(f'{split}: failed to generate {n_problems} unique problems ({pairs}). Insufficient groups or vocabulary.')
        remaining = n_problems - pairs
        use_na = (not app) or (na and (remaining == 1 or rng.random() < q_na))
        if use_na and not na:
            use_na = False
        fam = na[int(rng.integers(len(na)))] if use_na else app[int(rng.integers(len(app)))]
        presence = cfg.data.presence_pairs and not use_na
        new_rows, disc = task.generate_origin(fam, vocab, rng, split, presence, cfg.data.min_order_diff_fraction,
                                              cfg.data.generator_version, cfg.seeds.data)
        discards.update(disc)
        pids = sorted({r["pair_id"] for r in new_rows})
        if any(p in seen_pairs for p in pids):
            discards["duplicate_pair"] += 1
            continue
        if len(pids) > remaining:  # Keep pairs intact.
            discards["overflow_twin"] += 1
            continue
        if any(len(r["prompt"]) > cfg.data.max_prompt_chars for r in new_rows):
            discards["too_long"] += 1  # DATA-010: exclude and count excessive lengths at generation.
            continue
        for r in new_rows:
            r["group_id"] = "g_" + r["semantic_family_id"][2:]
        seen_pairs.update(pids)
        pairs += len(pids)
        rows.extend(new_rows)
    rows.sort(key=lambda r: (r["pair_id"], r["variant_id"]))
    return rows, discards


def make_data(cfg: Config, log=print) -> dict:
    paths = DataPaths(cfg)
    task = get_task(cfg.data.task)
    if paths.split_manifest.exists():
        man = read_json(paths.split_manifest)
        log(f'Data already exist (data_key={paths.key}). Skipping regeneration: {paths.split_manifest}')
        return man
    vocab = task.build_vocabulary(derive_seed("vocab", cfg.seeds.data))
    atomic_write_json(paths.vocab, vocab)
    families = task.enumerate_families(vocab, tuple(cfg.data.fact_count_range))
    by_split = assign_families(families, cfg.data.group_fractions, derive_seed("split", cfg.seeds.split))
    n_app_total = sum(f["presence_applicable"] for f in families)
    global_na = 1 - n_app_total / len(families)
    na_frac = cfg.data.not_applicable_fraction if cfg.data.not_applicable_fraction is not None else global_na
    targets = split_problem_targets(cfg)
    manifest: dict = {"data_key": paths.key, "task": cfg.data.task, "n_families": len(families),
                      "global_not_applicable_family_fraction": global_na, "target_not_applicable_fraction": na_frac,
                      "splits": {}}
    audit: dict = {"discards": {}, "splits": {}}
    for sp in SPLITS:
        fams = by_split[sp]
        rows, disc = generate_split(cfg, sp, fams, vocab, targets[sp], na_frac)
        atomic_write_jsonl(paths.prompts(sp), rows)
        pc = Counter()
        for r in rows:
            if r["variant_id"] == 0:
                pc[r["presence_condition"]] += 1
        manifest["splits"][sp] = {
            "families": sorted(f["family_id"] for f in fams), "n_groups": len(fams),
            "n_problems": len({r["pair_id"] for r in rows}), "n_rows": len(rows),
            "n_origins": len({r["origin_id"] for r in rows}), "presence_counts": dict(pc),
            "file": paths.prompts(sp).relative_to(cfg.root).as_posix(), "file_sha256": sha256_file(paths.prompts(sp)),
        }
        audit["discards"][sp] = dict(disc)
        log(f"make-data {sp}: groups={len(fams)} problems={manifest['splits'][sp]['n_problems']} "
            f"presence={dict(pc)}")
    manifest["split_manifest_sha256_note"] = 'freeze.split_manifest_sha256 = sha256(this file)'
    audit.update(audit_data(cfg, paths, task, vocab))
    atomic_write_json(paths.audit, audit)
    atomic_write_json(paths.split_manifest, manifest)
    log(f"split_manifest sha256 = {sha256_file(paths.split_manifest)}")
    return manifest


def audit_data(cfg: Config, paths: DataPaths, task, vocab: dict) -> dict:
    """Audit near-duplicate clusters and normalized text keys before treating observations as independent."""
    out: dict = {"near_duplicate": {}}
    for sp in SPLITS:
        p = paths.prompts(sp)
        if not p.exists():
            continue
        rows = read_jsonl(p)
        coarse = Counter(task.normalized_text_key(r, vocab) for r in rows if r["variant_id"] == 0)
        groups = Counter(r["group_id"] for r in rows if r["variant_id"] == 0)
        out["near_duplicate"][sp] = {
            "n_groups": len(groups), "largest_group_problems": max(groups.values()) if groups else 0,
            "n_coarse_text_clusters": len(coarse),
            "largest_coarse_cluster": max(coarse.values()) if coarse else 0,
        }
    return out


# ----------------------------------------------------------------------------- validation
def validate_data(cfg: Config, tokenizer=None, log=print) -> dict:
    """Run TEST-01/02/04 data checks and raise MemprobeError on failure."""
    paths = DataPaths(cfg)
    if not paths.split_manifest.exists():
        raise MemprobeError('Missing data. Run make-data first.')
    task = get_task(cfg.data.task)
    vocab = read_json(paths.vocab)
    man = read_json(paths.split_manifest)
    problems: list[str] = []
    seen = {"group_id": {}, "prompt_sha256": {}, "origin_id": {}, "semantic_family_id": {}}
    report: dict = {"splits": {}, "max_token_length": None}
    max_tok = 0
    for sp in SPLITS:
        p = paths.prompts(sp)
        if sha256_file(p) != man["splits"][sp]["file_sha256"]:
            problems.append(f'{sp}: file hash differs from manifest. Preserve original files.')
        rows = read_jsonl(p)
        by_pair: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            for f in PROMPT_REQUIRED_FIELDS:
                if f not in r:
                    problems.append(f"{sp}:{r.get('row_uid')}: missing field {f}")
            if r["prompt_sha256"] != sha256_text(r["prompt"]) or "GENERATE" in r["prompt_sha256"]:
                problems.append(f"{sp}:{r['row_uid']}: prompt_sha256 mismatch or placeholder")
            if r["split"] != sp:
                problems.append(f"{sp}:{r['row_uid']}: split field mismatch")
            by_pair[r["pair_id"]].append(r)
            for key in seen:
                prev = seen[key].setdefault(r[key], sp)
                if prev != sp:
                    problems.append(f'Leakage: {key}={r[key]} appears in both {prev} and {sp} (TEST-02)')
            if tokenizer is not None:
                n_tok = len(tokenizer(r["prompt"] + " " + max([r["memorized_answer"], r["context_answer"]], key=len))
                            ["input_ids"]) + 1
                max_tok = max(max_tok, n_tok)
                if n_tok > cfg.model.max_sequence_length:
                    problems.append(f"{sp}:{r['row_uid']}: token length {n_tok} > {cfg.model.max_sequence_length} "
                                    '(DATA-010: no truncation)')
        for pid, rs in by_pair.items():
            vids = sorted(r["variant_id"] for r in rs)
            if vids != [0, 1]:
                problems.append(f'{sp}:{pid}: incomplete variants 0/1 {vids}')
                continue
            r0, r1 = sorted(rs, key=lambda r: r["variant_id"])
            if sorted(r0["facts"]) != sorted(r1["facts"]) or r0["query"] != r1["query"]:
                problems.append(f'{sp}:{pid}: different fact multisets or questions across orders (DATA-008)')
            if r0["fact_order"] == r1["fact_order"]:
                problems.append(f'{sp}:{pid}: identical orders')
            if r0["memorized_answer"] == r0["context_answer"]:
                problems.append(f'{sp}:{pid}: M answer == G answer (DATA-002)')
            try:
                for r in (r0, r1):
                    if task.oracle(r["facts"], r["query"], vocab) != r["context_answer"]:
                        problems.append(f'{sp}:{pid}: oracle mismatch (DATA-001)')
            except ValueError as e:
                problems.append(f'{sp}:{pid}: oracle error {e}')
            n = r0["num_facts"]
            need = math.ceil(cfg.data.min_order_diff_fraction * n) if cfg.data.task == "context" else 1
            if r0["order_positions_changed"] < need:
                problems.append(f"{sp}:{pid}: order difference {r0['order_positions_changed']} < {need}")
            banned = ("M/G", "pair_type", "condition", "label")
            if any(b in r0["prompt"] for b in banned):
                problems.append(f'{sp}:{pid}: prohibited prompt marker (DATA-009)')
        report["splits"][sp] = {"n_rows": len(rows), "n_pairs": len(by_pair)}
    report["max_token_length"] = max_tok if tokenizer is not None else None
    report["problems"] = problems[:200]
    report["n_problems"] = len(problems)
    report["passed"] = not problems
    if problems:
        for pmsg in problems[:20]:
            log("  - " + pmsg)
        raise MemprobeError(f'validate-data failed with {len(problems)} issues. See above.')
    log(f"validate-data PASS (data_key={paths.key}, max_token_length={report['max_token_length']})")
    return report


def load_prompts(cfg: Config, split: str) -> list[dict]:
    paths = DataPaths(cfg)
    p = paths.prompts(split)
    if not p.exists():
        raise MemprobeError(f'Missing prompt file {p}. Run make-data first.')
    if not paths.split_manifest.exists():
        raise MemprobeError(f'Missing split manifest {paths.split_manifest}. Run make-data first.')
    manifest = read_json(paths.split_manifest)
    entry = manifest.get("splits", {}).get(split)
    if manifest.get("data_key") != paths.key or not isinstance(entry, dict) or not entry.get("file_sha256"):
        raise MemprobeError(f'{split}: invalid split manifest data_key or file hash.')
    if sha256_file(p) != entry["file_sha256"]:
        raise MemprobeError(f'{split}: prompt file hash differs from split manifest: {p}')
    rows = read_jsonl(p)
    if len(rows) != entry.get("n_rows"):
        raise MemprobeError(f'{split}: prompt row count differs from split manifest: {p}')
    for row in rows:
        prompt = row.get("prompt")
        if not isinstance(prompt, str) or row.get("prompt_sha256") != sha256_text(prompt):
            raise MemprobeError(f"{split}: prompt_sha256 mismatch (row_uid={row.get('row_uid')})")
    return rows


def split_manifest_hash(cfg: Config) -> str:
    p = DataPaths(cfg).split_manifest
    return sha256_file(p)
