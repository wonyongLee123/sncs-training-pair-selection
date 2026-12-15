"""Dispatch python -m memprobe <command> --config <yaml>. Use --dry-run to preview a command."""
from __future__ import annotations

import argparse
import json
import sys

from .config import Config, load_config
from .manifest import EventLog, MemprobeError, dumps_strict

COMMANDS_HELP = """Commands in execution order
  env-check              Audit the environment and record the dependency lock
  make-data              Generate vocabulary, groups, splits and prompts
  validate-data          Validate generated inputs (--with-tokenizer for lengths)
  train-lm               Train LoRA (--lm-seed, --m-ratio)
  collect                Generate and extract activations (--lm-seed, --split, --m-ratio, --epoch)
  select-lm-setting      Recommend a checkpoint using lm_dev
  pilot-audit            Assess pilot yields and precision
  freeze                 Register the study in docs/preregistration.json
  select                 Draw training pairs
  fit-probes             Train and tune probes (--family)
  calibrate              Set thresholds
  evaluate               Evaluate, bootstrap and apply decision rules (--split, --reason)
  analyze-pairs          Decompose scores and check weight-level formulas
  controls               Run permuted-label and surface-feature controls
  output-logit-baseline  Calibrate and compare the first-token baseline
  report                 Write tables, figures and reports
  extend                 Run an optional extension (--name)
  toy                    Simulate the geometric example
  check-formulas         Check identities and gradients
  formula-calc           Evaluate one formula (--name --args JSON)
  run-stage              Run grouped commands (--stage data|lm|probes|evaluate|all)
  show                   Inspect records (--what status|events|metrics|claims|formulas|files|models)
"""


def _cfg(args) -> Config:
    ov = {"workspace": args.workspace} if getattr(args, "workspace", None) else None
    return load_config(args.config, model=args.model, overrides=ov,
                       allow_unfrozen=args.command in ("env-check", "freeze", "show", "check-formulas", "formula-calc"))


def _seeds(cfg: Config, v: int | None) -> list[int]:
    return [v] if v is not None else list(cfg.seeds.lm)


def _sels(cfg: Config, v: int | None) -> list[int]:
    return [v] if v is not None else list(cfg.seeds.selection)


def _print(obj) -> None:
    print(dumps_strict(obj))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m memprobe", description='MEMPROBE experiment pipeline',
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=COMMANDS_HELP)
    p.add_argument("command")
    p.add_argument("--config", required=True)
    p.add_argument("--model", help='Profile in model_profiles (switch models)')
    p.add_argument("--workspace", help='Override workspace (default: parent of configs/)')
    p.add_argument("--lm-seed", type=int)
    p.add_argument("--selection-seed", type=int)
    p.add_argument("--split")
    p.add_argument("--m-ratio", type=float)
    p.add_argument("--epoch", type=int)
    p.add_argument("--family", default="activation")
    p.add_argument("--conditions", help='Comma-separated (default: selection.conditions)')
    p.add_argument("--reason", help='Reason for probe_test access (evaluate)')
    p.add_argument("--name", help='Target name for extend or formula-calc')
    p.add_argument("--args", help='JSON arguments for formula-calc')
    p.add_argument("--stage", help='Target for run-stage')
    p.add_argument("--what", default="status")
    p.add_argument("--limit", type=int, help='collect: first N pairs only for smoke tests')
    p.add_argument("--with-tokenizer", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return dispatch(args)
    except MemprobeError as e:
        print(f'\n[memprobe error] {e}\n', file=sys.stderr)
        return 2


def dispatch(args) -> int:
    cmd = args.command
    cfg = _cfg(args)
    conds = args.conditions.split(",") if args.conditions else list(cfg.selection.conditions)

    if cmd == "env-check":
        from .environment import env_check
        env_check(cfg)
    elif cmd == "make-data":
        from .data.splits import DataPaths, make_data
        if args.dry_run:
            _print({"data_key": cfg.data_key(), "prompts_dir": str(DataPaths(cfg).prompts_dir),
                    "sizes": cfg.data.sizes.model_dump()})
            return 0
        make_data(cfg)
    elif cmd == "validate-data":
        from .data.splits import validate_data
        tok = None
        if args.with_tokenizer:
            from .lm.models import load_tokenizer
            tok = load_tokenizer(cfg)
        validate_data(cfg, tokenizer=tok)
    elif cmd == "train-lm":
        from .lm.train import train_lm
        ratios = [args.m_ratio] if args.m_ratio is not None else (
            [cfg.training.selected_memory_target_ratio] if cfg.training.selected_memory_target_ratio is not None
            else list(cfg.training.memory_target_ratio_candidates))
        for r in _seeds(cfg, args.lm_seed):
            for ratio in ratios:
                _print(train_lm(cfg, r, ratio, resume=args.resume, dry_run=args.dry_run))
    elif cmd == "collect":
        from .lm.collect import collect
        if not args.split:
            raise MemprobeError('Specify --split')
        if args.split == "lm_train":
            raise MemprobeError('lm_train is ineligible for collection')
        for r in _seeds(cfg, args.lm_seed):
            _print(collect(cfg, r, args.split, args.m_ratio, args.epoch, resume=True, dry_run=args.dry_run,
                           limit=args.limit))
    elif cmd == "select-lm-setting":
        from .governance import select_lm_setting
        for r in _seeds(cfg, args.lm_seed):
            select_lm_setting(cfg, r)
    elif cmd == "pilot-audit":
        from .governance import pilot_audit
        pilot_audit(cfg)
    elif cmd == "freeze":
        from .governance import freeze
        _print(freeze(cfg))
    elif cmd in ("select", "fit-probes", "calibrate"):
        from .pipeline import DesignCache, stage_calibrate, stage_fit, stage_select
        from .runctx import RunContext
        if args.dry_run:
            _print({"command": cmd, "seeds": _seeds(cfg, args.lm_seed), "selection_seeds": _sels(cfg, args.selection_seed),
                    "conditions": conds, "family": args.family, "model_key": cfg.model_key()})
            return 0
        ctx = RunContext(cfg, echo=not args.quiet)
        dc = DesignCache(ctx)
        for r in _seeds(cfg, args.lm_seed):
            for s in _sels(cfg, args.selection_seed):
                if cmd == "select":
                    stage_select(ctx, r, s, conds, dc)
                elif cmd == "fit-probes":
                    stage_fit(ctx, r, s, args.family, conds, dc)
                else:
                    stage_calibrate(ctx, r, s, args.family, conds, dc)
    elif cmd == "evaluate":
        from .pipeline import DesignCache, eval_split_for, stage_evaluate
        from .runctx import RunContext
        ctx = RunContext(cfg, echo=not args.quiet)
        if args.dry_run:
            _print({"split": eval_split_for(ctx, args.split), "family": args.family, "conditions": conds})
            return 0
        res = stage_evaluate(ctx, args.family, conds, args.split, args.reason, DesignCache(ctx),
                             primary=args.family == "activation")
        _print({"dir": res["dir"], "H1": res["claims"].get("H1", {}).get("status"),
                "H2": res["claims"].get("H2", {}).get("status"), "H3": res["claims"].get("H3", {}).get("status")})
    elif cmd == "analyze-pairs":
        from .pipeline import DesignCache, stage_analyze_pairs
        from .runctx import RunContext
        ctx = RunContext(cfg, echo=not args.quiet)
        _print(stage_analyze_pairs(ctx, args.family, args.split, DesignCache(ctx)))
    elif cmd == "controls":
        from .pipeline import (
            DesignCache,
            stage_calibrate,
            stage_evaluate,
            stage_fit,
            stage_label_permutation,
            stage_select,
        )
        from .runctx import RunContext
        ctx = RunContext(cfg, echo=not args.quiet)
        dc = DesignCache(ctx)
        if args.dry_run:
            _print({"label_permutations": cfg.controls.label_permutations, "surface": cfg.controls.surface_levels})
            return 0
        stage_label_permutation(ctx, conds, dc)
        if cfg.controls.surface_baseline:
            for level in cfg.controls.surface_levels:
                fam = f"surface_{level}"
                for r in cfg.seeds.lm:
                    for s in cfg.seeds.selection:
                        stage_select(ctx, r, s, conds, dc)
                        stage_fit(ctx, r, s, fam, conds, dc)
                        stage_calibrate(ctx, r, s, fam, conds, dc)
                stage_evaluate(ctx, fam, conds, args.split, args.reason, dc, primary=False)
    elif cmd == "output-logit-baseline":
        from .output_logits import evaluate_output_logits
        result = evaluate_output_logits(cfg, args.split, args.reason, args.dry_run, echo=not args.quiet)
        _print(result if args.dry_run else {"dir": result["dir"], "cached": result["cached"],
                                         "mean_metrics": result["summary"]["mean_metrics"]})
    elif cmd == "report":
        from .report import build_report
        build_report(cfg, args.split)
    elif cmd == "extend":
        from .experiments import REGISTRY, run_extension
        from .runctx import RunContext
        if not args.name or args.dry_run:
            _print({k: v[0] for k, v in REGISTRY.items()})
            return 0
        ctx = RunContext(cfg, echo=not args.quiet)
        for name in args.name.split(","):
            _print(run_extension(ctx, name, {"split": args.split}))
    elif cmd == "toy":
        from .formulas import FormulaSet
        from .toy import run_toy
        out = cfg.root / "reports" / "toy"
        run_toy(out, FormulaSet(cfg.formulas.overrides))
    elif cmd == "check-formulas":
        from .formulas import FormulaSet
        from .formulas.checks import format_results, run_all_checks
        F = FormulaSet(cfg.formulas.overrides)
        res = run_all_checks(F)
        print(format_results(res))
        overridden = [s.name for s in F.specs.values() if s.origin != "default"]
        if overridden:
            print(f'\nOverridden formulas: {overridden}')
        from .manifest import atomic_write_json, now_iso
        atomic_write_json(cfg.root / "reports" / "formula_checks.json",
                          {"created": now_iso(), "overridden": overridden, "results": [r.as_dict() for r in res],
                           "formulas": F.manifest()})
        return 0 if all(r.passed for r in res) else 1
    elif cmd == "formula-calc":
        import numpy as np

        from .formulas import FormulaSet
        F = FormulaSet(cfg.formulas.overrides)
        if not args.name:
            for m in F.manifest():
                print(f"{m['name']:34s} 0922{m['eq_0922']:>14s} 0921 {m['eq_0921']:<12s} {m['summary'][:70]}")
            return 0
        kw = json.loads(args.args or "{}")
        kw = {k: (np.asarray(v, float) if isinstance(v, list) else v) for k, v in kw.items()}
        _print({"formula": args.name, "result": getattr(F, args.name)(**kw)})
    elif cmd == "run-stage":
        run_stage(cfg, args, conds)
    elif cmd == "show":
        show(cfg, args)
    else:
        raise MemprobeError(f'Unknown command {cmd}.\n{COMMANDS_HELP}')
    return 0


def run_stage(cfg: Config, args, conds: list[str]) -> None:
    """Run the prespecified Cartesian product and detect missing seed/split combinations."""
    from .paths import LMPaths
    st = args.stage or "all"
    log = EventLog(cfg.root / cfg.run_root / cfg.run_name / "run_stage_events.jsonl")
    base = ["--config", args.config] + (["--model", args.model] if args.model else []) + \
        (["--workspace", args.workspace] if args.workspace else [])
    eval_split = "probe_test" if cfg.phase == "confirmatory" else cfg.evaluation.exploratory_eval_split
    collect_splits = ["probe_pool", "probe_tune", "probe_calibration", eval_split]
    plan: list[list[str]] = []
    if st in ("data", "all"):
        plan += [["make-data"], ["validate-data"]]
    if st in ("lm", "all"):
        for r in cfg.seeds.lm:
            plan.append(["train-lm", "--lm-seed", str(r)] + (["--resume"] if args.resume else []))
            for sp in collect_splits:
                plan.append(["collect", "--lm-seed", str(r), "--split", sp])
    if st in ("probes", "all"):
        missing = [(r, sp) for r in cfg.seeds.lm for sp in collect_splits[:3]
                   if not LMPaths(cfg, r).labels(sp).exists()]
        if missing and st == "probes":
            raise MemprobeError(f'Missing seed/split labels: {missing}. Run collect first.')
        plan += [["select"], ["fit-probes"], ["calibrate"]]
    if st in ("evaluate", "all"):
        plan += [["evaluate"] + (["--reason", args.reason] if args.reason else []), ["analyze-pairs"],
                 ["controls"], ["report"]]
    if args.dry_run:
        for c in plan:
            print("python -m memprobe " + " ".join(c + base))
        return
    for c in plan:
        log.log("run_stage_step", command=" ".join(c))
        rc = main(c + base + (["--quiet"] if args.quiet else []))
        if rc != 0:
            raise MemprobeError(f"run-stage stopped: {' '.join(c)} failed (exit {rc})")


def show(cfg: Config, args) -> None:
    import pandas as pd
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    w = args.what
    if w == "models":
        for name, prof in cfg.model_profiles.items():
            mark = "*" if name == cfg.active_model else " "
            print(f"{mark} {name:22s} id={prof.id} source={prof.source} dtype={prof.dtype} "
                  f"model_key={cfg.with_model(name).model_key()}")
        return
    from .records import RunRecords
    rr = RunRecords(cfg)
    if w == "status":
        print(rr.status().to_string(index=False))
    elif w == "events":
        print(rr.events(tail=40).to_string(index=False))
    elif w == "metrics":
        cols = ["condition", "lm_seed", "selection_seed", "mm_recall", "fpr_all", "auroc_all", "retained_pair_auroc",
                "n_MM_pairs"]
        print(rr.metrics(args.split, args.family)[cols].to_string(index=False))
    elif w == "bootstrap":
        print(rr.bootstrap(args.split, args.family).to_string(index=False))
    elif w == "claims":
        print(json.dumps(rr.claims(args.split), ensure_ascii=False, indent=2))
    elif w == "formulas":
        ft = rr.formula_tables()
        print(ft[["table", "rows", "saved"]].to_string(index=False) if len(ft) else '(no formula results)')
    elif w == "files":
        print(rr.files().to_string(index=False))
    else:
        raise MemprobeError('--what accepts status, events, metrics, bootstrap, claims, formulas, files or models')


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
