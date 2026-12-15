"""Run A4 followed by A1 for OLMo and optionally 410M after registration. Repeat the command to resume completed or interrupted steps. Use --stop-before-test to pause before A1 test access."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--a1-config", action="append", default=None,
                help='A1 configuration (repeatable, run in order). Default configs/journal_olmo2.yaml')
ap.add_argument("--a4-config", default="configs/confirmatory.yaml")
ap.add_argument("--skip-a4", action="store_true")
ap.add_argument("--stop-before-test", action="store_true", help='Stop immediately before A1 test access')
ap.add_argument("--reason", default='Initial registered A1 evaluation', help='Reason for A1 test access')
ap.add_argument("--retries", type=int, default=2)
ap.add_argument("--retry-wait", type=float, default=60.0)
ap.add_argument("--no-prereg", action="store_true", help='Small-model or simulation checks only (passed to each script)')
args = ap.parse_args()
ROOT = Path(args.root).resolve()
sys.path.insert(0, str(ROOT / "src"))

from memprobe.config import load_config  # noqa: E402
from memprobe.manifest import read_json  # noqa: E402
from memprobe.paths import LMPaths  # noqa: E402

from memprobe_journal import prereg  # noqa: E402
from memprobe_journal.common import a1_out, now, write_json  # noqa: E402

J = ROOT / "scripts" / "journal"
RUN_DIR = ROOT / "reports" / "journal_runs"
STATE = RUN_DIR / "state.json"
LOG = RUN_DIR / "run_log.jsonl"
A1_CONFIGS = args.a1_config or ["configs/journal_olmo2.yaml"]
EXTRA = ["--no-prereg"] if args.no_prereg else []


def say(msg: str) -> None:
    print(f"\n[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def log(event: str, **fields) -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": now(), "event": event, **fields}, ensure_ascii=False) + "\n")


def stop(msg: str) -> None:
    log("runner_stopped", reason=msg)
    say('Stopped: ' + msg)
    sys.exit(1)


def state() -> dict:
    return read_json(STATE) if STATE.exists() else {}


def mark_done(key: str) -> None:
    st = state()
    st[key] = now()
    tmp = STATE.with_suffix(".tmp")
    write_json(tmp, st)
    os.replace(tmp, STATE)          # Protect state.json against interrupted writes.


LOCK_FH = None


def take_lock() -> None:
    """Prevent concurrent runners with an OS lock released on exit."""
    global LOCK_FH
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    LOCK_FH = open(RUN_DIR / "runner.lock", "a+")
    try:
        if sys.platform == "win32":
            import msvcrt
            LOCK_FH.seek(0)
            msvcrt.locking(LOCK_FH.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(LOCK_FH.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        say('Stopped because another runner is active. '
            'Wait for it to finish or stop before retrying.')
        sys.exit(1)


def check_json(path: Path) -> None:
    try:
        json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError):
        stop(f'{path.relative_to(ROOT).as_posix()} appears truncated after an interrupted write. '
             'Remove this incomplete file and rerun the same command to repeat the step.')


def quarantine_incomplete_adapters(cfg_rel: str) -> None:
    """Move an incomplete adapter aside when safetensors exists without checkpoint_meta.json. Resume from training state."""
    cfg = load_config(ROOT / cfg_rel)
    tr = cfg.training
    for r in cfg.seeds.lm:
        for ratio in tr.memory_target_ratio_candidates:
            for e in tr.epoch_candidates:
                lp = LMPaths(cfg, r, ratio, e)
                if lp.adapter_root is None:
                    return
                ad = lp.adapter(e)
                if (ad / "adapter_model.safetensors").exists() and not (ad / "checkpoint_meta.json").exists():
                    dst = ad.with_name(f"{ad.name}.incomplete_{time.strftime('%Y%m%dT%H%M%S')}")
                    ad.rename(dst)
                    log("adapter_quarantined", config=cfg_rel, path=ad.relative_to(ROOT).as_posix(),
                        moved_to=dst.relative_to(ROOT).as_posix())
                    say(f'Moved incomplete adapter: {ad.relative_to(ROOT).as_posix()} → {dst.name} '
                        '(regenerating from training state)')


def run_step(key: str, script: str, *script_args: str, done_file: Path | None = None) -> None:
    """Skip completed stages and retry failures from the saved checkpoint."""
    if key in state():
        say(f'Skipping completed step {key}')
        return
    if done_file is not None and done_file.exists():   # Completed before a state update
        if done_file.suffix == ".json":
            check_json(done_file)
        mark_done(key)
        say(f'Skipping existing result {done_file.relative_to(ROOT)}: {key}')
        return
    cmd = [sys.executable, "-I", str(J / script), str(ROOT), *script_args, *EXTRA]
    for attempt in range(1, args.retries + 2):
        say(f'Starting {key} (attempt {attempt}/{args.retries + 1})')
        log("step_started", step=key, attempt=attempt, args=[script, *script_args, *EXTRA])
        t0 = time.time()
        rc = subprocess.run(cmd, cwd=ROOT).returncode
        log("step_finished", step=key, attempt=attempt, returncode=rc, elapsed_s=round(time.time() - t0, 1))
        if rc == 0:
            mark_done(key)
            say(f'Completed {key} ({(time.time() - t0) / 60:.1f} min)')
            return
        if attempt <= args.retries:
            say(f'{key} failed (exit {rc}). Retrying from checkpoint in {args.retry_wait:.0f} s.')
            time.sleep(args.retry_wait)
    stop(f'{key} failed on all {args.retries + 1} attempts. Check the error above. '
         'Resolve it and rerun the same command to resume here.')


def set_config_value(path: Path, key: str, value) -> None:
    """Update one YAML value while preserving comments, line breaks and other entries."""
    text = path.read_bytes().decode("utf-8")
    pat = re.compile(rf"(?m)^([ \t]+{re.escape(key)}:[ \t]*)([^\s#]+)")
    if len(pat.findall(text)) != 1:
        stop(f'No unique entry in {path.name} for key {key}. Edit it manually.')
    path.write_bytes(pat.sub(lambda m: m.group(1) + str(value), text, count=1).encode("utf-8"))


def fill_selected(cfg_rel: str) -> None:
    p = ROOT / cfg_rel
    cfg = load_config(p)
    sel = read_json(a1_out(ROOT, cfg)[0] / "lm_setting_selection.json")["selected"]
    if not sel:
        stop(f'{cfg_rel}: no eligible (r, epoch) setting. Report task or training setup failure '
             'and stop under §A1-3.')
    want = {"selected_memory_target_ratio": sel["selected_memory_target_ratio"], "selected_epoch": sel["selected_epoch"]}
    have = {k: getattr(cfg.training, k) for k in want}
    if have == want:
        return
    for k in want:
        if have[k] is not None and have[k] != want[k]:
            stop(f'{cfg_rel}: training.{k} = {have[k]} differs from selection record ({want[k]}). Check manually.')
    for k, v in want.items():
        if have[k] is None:
            set_config_value(p, k, v)
    now_vals = {k: getattr(load_config(p).training, k) for k in want}
    if now_vals != want:
        stop(f'{cfg_rel} reread as {now_vals} after writing selection {want}. Values differ.')
    log("config_filled", config=cfg_rel, **want)
    prereg.log(ROOT, "A1", "config_filled", config=cfg_rel, source="lm_setting_selection.json", **want)
    say(f'{cfg_rel}: training.selected_* ← {want} (from selection record)')


def fill_n(cfg_rel: str) -> None:
    p = ROOT / cfg_rel
    cfg = load_config(p)
    n = read_json(a1_out(ROOT, cfg)[0] / "pool_check.json")["decided_N"]
    if n is None:
        stop(f'{cfg_rel}: infeasible with 64 pairs. Report A1 as infeasible under §A1-5.')
    if cfg.selection.n_pairs == n:
        return
    old = cfg.selection.n_pairs
    set_config_value(p, "n_pairs", n)
    if load_config(p).selection.n_pairs != n:
        stop(f'{cfg_rel}: reread value differs after writing N = {n}.')
    log("config_filled", config=cfg_rel, n_pairs=n, previous=old)
    prereg.log(ROOT, "A1", "config_filled", config=cfg_rel, source="pool_check.json", n_pairs=n, previous=old)
    say(f'{cfg_rel}: selection.n_pairs {old} → {n} (§A1-5 decision)')


def keep_awake() -> None:
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | SYSTEM_REQUIRED
        except Exception:  # noqa: BLE001 — sleep prevention is optional
            say('Unable to prevent sleep. Disable sleep in power settings.')


def main() -> None:
    if not args.no_prereg:
        need = (["A4"] if not args.skip_a4 else []) + ["A1"]
        missing = [e for e in need if not prereg.reg_path(ROOT, e).exists()]
        if missing:
            stop(f"Missing registration for {', '.join(missing)}. Run preregister.py --experiment first.")
    take_lock()
    if STATE.exists():
        check_json(STATE)
    keep_awake()
    log("runner_started", a1_configs=A1_CONFIGS, skip_a4=args.skip_a4, stop_before_test=args.stop_before_test,
        no_prereg=args.no_prereg)
    if not args.skip_a4:
        a4 = ["--config", args.a4_config]
        run_step("A4:collect", "a4_collect.py", *a4)
        cnt = ROOT / "reports" / "A4_orders" / "mmk_count.json"
        if "A4:count" not in state() and cnt.exists():
            check_json(cnt)
        run_step("A4:count", "a4_evaluate.py", *a4, "--count-only")
        run_step("A4:evaluate", "a4_evaluate.py", *a4, done_file=ROOT / "reports" / "A4_orders" / "summary.json")
    for c in A1_CONFIGS:
        name, cc = Path(c).stem, ["--config", c]
        out = a1_out(ROOT, load_config(ROOT / c))[0]
        if f"{name}:collect" not in state():
            quarantine_incomplete_adapters(c)
        run_step(f"{name}:select", "a1_train_select.py", *cc, "--mode", "select",
                 done_file=out / "lm_setting_selection.json")
        fill_selected(c)
        run_step(f"{name}:train-selected", "a1_train_select.py", *cc, "--mode", "train-selected")
        run_step(f"{name}:collect", "a1_train_select.py", *cc, "--mode", "collect")
        run_step(f"{name}:pool-check", "a1_pool_check.py", *cc, done_file=out / "pool_check.json")
        fill_n(c)
        run_step(f"{name}:prepare", "a1_evaluate.py", *cc, "--prepare-only")
        if args.stop_before_test:
            say(f'{name}: stopping before test access (--stop-before-test). Omit the option to resume.')
            continue
        run_step(f"{name}:test", "a1_evaluate.py", *cc, "--reason", args.reason, done_file=out / "summary.json")
        run_step(f"{name}:nested-cv", "a2_nested_cv.py", *cc, "--experiment", "A1",
                 done_file=out / "nested_cv" / "summary.json")
    log("runner_finished")
    outs = ([] if args.skip_a4 else ["reports/A4_orders/"]) + \
        [a1_out(ROOT, load_config(ROOT / c))[0].relative_to(ROOT).as_posix() + "/" for c in A1_CONFIGS]
    say('All stages complete. Results: ' + ", ".join(outs))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("runner_interrupted")
        say('Interrupted by Ctrl+C. Repeat the command to resume.')
        sys.exit(130)
