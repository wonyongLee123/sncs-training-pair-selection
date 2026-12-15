"""A1-3 and A1-4. Use --mode select on seed 11 and lm_dev. Search epochs 1,3,5 then r=0.1,0.3,0.5 within each epoch. Stop at the first eligible checkpoint on the five-epoch schedule. Require M and G ≥5% each, O≤30% and every pair type. Record training.selected_* and run --mode train-selected on 23 and 47. Use --mode collect across all three seeds, preserving the test seal."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--mode", required=True, choices=["select", "train-selected", "collect"])
ap.add_argument("--config", default="configs/journal_olmo2.yaml")
ap.add_argument("--out", default=None)
ap.add_argument("--no-prereg", action="store_true", help='Small-model or simulation checks only')
args = ap.parse_args()
ROOT = Path(args.root).resolve()
sys.path.insert(0, str(ROOT / "src"))

from memprobe.config import load_config  # noqa: E402
from memprobe.governance import _pairs_from_labels, _rates  # noqa: E402
from memprobe.lm.collect import collect  # noqa: E402
from memprobe.manifest import EventLog, MemprobeError, read_json, read_jsonl  # noqa: E402
from memprobe.paths import LMPaths  # noqa: E402
from memprobe_journal import prereg  # noqa: E402
from memprobe_journal.common import a1_out, now, write_json  # noqa: E402
from memprobe_journal.lmrun import train_until  # noqa: E402

SCRIPT = Path(__file__).resolve()
cfg = load_config(ROOT / args.config)
if args.no_prereg:
    if cfg.model.source == "huggingface":
        raise MemprobeError('Use --no-prereg only for small-model or simulation checks.')
else:
    prereg.verify(ROOT, "A1", [SCRIPT])
if cfg.model.source == "huggingface" and cfg.model.revision in (None, "main", "master"):
    raise MemprobeError('Pin the model revision to a commit SHA (§A1-2.1).')
OUT = Path(args.out) if args.out else a1_out(ROOT, cfg)[0]
SEL_FILE = OUT / "lm_setting_selection.json"
SEED0 = cfg.seeds.lm[0]
tr = cfg.training
t0 = time.time()


def log_path(seed: int, ratio: float) -> Path:
    return LMPaths(cfg, seed, ratio, max(tr.epoch_candidates)).adapter_root / "events.jsonl"


def rule(labels: list[dict]) -> dict:
    rt = _rates(labels)
    pt = _pairs_from_labels(cfg, "lm_dev", labels)["pair_type"].value_counts().to_dict()
    n_s = pt.get("MG", 0) + pt.get("GM", 0)
    ok = rt["M"] >= 0.05 and rt["G"] >= 0.05 and rt["O"] <= 0.30 and pt.get("MM", 0) > 0 and pt.get("GG", 0) > 0 \
        and n_s > 0
    return {"M": rt["M"], "G": rt["G"], "O": rt["O"], "pair_types": pt, "feasible": bool(ok)}


if args.mode == "select":
    if SEL_FILE.exists():
        raise MemprobeError(f'{SEL_FILE} exists. Preserving the selection record.')
    table, chosen = [], None
    for ep in sorted(tr.epoch_candidates):
        for ratio in sorted(tr.memory_target_ratio_candidates):
            t1 = time.time()
            st = train_until(cfg, SEED0, ratio, ep, log_path(SEED0, ratio))
            collect(cfg, SEED0, "lm_dev", ratio, ep, resume=True)
            row = {"epoch": ep, "ratio": ratio, "train": st["status"], "elapsed_s": round(time.time() - t1, 1),
                   **rule(read_jsonl(LMPaths(cfg, SEED0, ratio, ep).labels("lm_dev")))}
            table.append(row)
            print(f"  epoch={ep} ratio={ratio} M={row['M']:.3f} G={row['G']:.3f} O={row['O']:.3f} "
                  f"types={row['pair_types']} feasible={row['feasible']}", flush=True)
            if row["feasible"]:
                chosen = row
                break
        if chosen:
            break
    out = {"created": now(), "lm_seed": SEED0, "model_key": cfg.model_key(), "split": "lm_dev",
           "rule": 'M≥5%, G≥5%, O≤30%, at least one MM, GG and switching pair. Search by increasing epoch then r and stop at the first match.',
           "order_checked": table,
           "selected": chosen and {"selected_memory_target_ratio": chosen["ratio"], "selected_epoch": chosen["epoch"]},
           "note": 'Selection excludes probe results. The lm_dev split was used for selection and cannot establish performance.'}
    write_json(SEL_FILE, out)
    prereg.log(ROOT, "A1", "lm_setting_selected", selected=out["selected"], n_checked=len(table))
    print("selected:", out["selected"], '→ Enter in training.selected_* in the configuration', flush=True)
    if chosen is None:
        print('No eligible setting. Report task or training setup failure and stop.', flush=True)

elif args.mode == "train-selected":
    sel = read_json(SEL_FILE)["selected"]
    if not sel:
        raise MemprobeError('No setting selected.')
    if (tr.selected_memory_target_ratio, tr.selected_epoch) != (sel["selected_memory_target_ratio"],
                                                                sel["selected_epoch"]):
        raise MemprobeError(f'Configured training.selected_* differs from selection record {sel}.')
    for r in cfg.seeds.lm:
        st = train_until(cfg, r, tr.selected_memory_target_ratio, tr.selected_epoch,
                         log_path(r, tr.selected_memory_target_ratio))
        print(f"  seed {r}: {st['status']} ({time.time() - t0:.0f}s)", flush=True)
    prereg.log(ROOT, "A1", "lm_seeds_trained", seeds=list(cfg.seeds.lm), setting=sel)

else:  # collect
    if tr.selected_memory_target_ratio is None or tr.selected_epoch is None:
        raise MemprobeError('Missing training.selected_*.')
    splits = ["probe_pool", "probe_tune", "probe_calibration", "pilot", "probe_test"]
    for r in cfg.seeds.lm:
        for sp in splits:
            res = collect(cfg, r, sp, resume=True)
            print(f"  seed {r} {sp}: rows={res.get('rows')} ({time.time() - t0:.0f}s)", flush=True)
    prereg.log(ROOT, "A1", "collected", seeds=list(cfg.seeds.lm), splits=splits)
print("done", round(time.time() - t0, 1), "s", flush=True)
