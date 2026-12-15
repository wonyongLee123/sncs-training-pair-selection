"""Register each experiment once before execution. Hash relevant specification sections and code, record decision rules and A3 eligibility evidence, and use A2/A3 decisions for A1/A4. Preserve prior registrations."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--experiment", choices=["A1", "A2", "A3", "A4"])
ap.add_argument("--show", choices=["A1", "A2", "A3", "A4"])
ap.add_argument("--note", default=None)
args = ap.parse_args()
ROOT = Path(args.root).resolve()
sys.path.insert(0, str(ROOT / "src"))

from memprobe_journal import prereg  # noqa: E402
from memprobe_journal.common import RHO_GRID, sha  # noqa: E402
from memprobe_journal.mlp import MLP_PARAMS  # noqa: E402

J = ROOT / "scripts" / "journal"
SCRIPTS = {
    "A3": [J / "a3_mlp.py"],
    "A2": [J / "a2_nested_cv.py"],
    "A1": [J / "a1_tokenizer_check.py", J / "a1_train_select.py", J / "a1_pool_check.py", J / "a1_evaluate.py",
           J / "a2_nested_cv.py"],
    "A4": [J / "a4_make_data.py", J / "a4_collect.py", J / "a4_evaluate.py"],
}

CRITERIA = {
    "A3": {
        "eval_split": '§A3-0 check (a3_0_check.eval_split)', "ci_level": 0.95, "n_boot": 5000,
        "probe": MLP_PARAMS,
        "gap_reproduced": 'MLP D_A = MM recall(A) − switching M recall(A), upper 95% bound < 0',
        "composition_reproduced": 'MLP Δ = MM recall(C) − MM recall(A), lower 95% bound > 0 and upper 95% FPR(C − A) bound ≤ 2 pp',
        "M4": 'MLP fit failure (nonfinite loss or scores, or exception) or any of five conditions with '
              'mean tuning AUROC ≤ 0.55 over 15 MLPs (decision #9)',
        "M3prime": 'Composition effect unconfirmed and MLP Δ point estimate ≥ 5 pp → M3′ (inconclusive), below 5 pp → M3 (R1)',
        "class": 'Priority M4 → M1 (both) → M2 (composition only) → M3′ → M3',
        "manuscript": 'Label MLP results exploratory. Reference [1] leaves the validation split unspecified. We used '
                      'tuning balanced accuracy for early stopping (R5). Training size 1,024 < [1], about 25.18 million parameters (R4)',
    },
    "A2": {
        "E": 'probe_tune ∪ probe_calibration ∪ pilot (30 structure groups), excluding probe_test',
        "folds": 'Five outer folds stratified by source split (two groups per split per fold). Divide the remaining groups equally by source between U′ and V′.',
        "fold_seed": "derive_seed('journal-A2-folds', seeds.split)", "grid": RHO_GRID,
        "selection": 'ρ*(LM seed, fold) maximizes overall M recall on U′∪V′ averaged over sampling seeds. Break ties toward lower ρ. Sensitivity analysis uses MM recall.',
        "ci_level": 0.95, "n_boot": 5000,
        "better_than_C": 'ρ* − C MM recall lower 95% bound > 0 and FPR difference upper 95% bound ≤ 2 pp',
        "equivalent_to_B": 'Entire 95% interval for ρ* − B MM recall strictly inside (−5, +5) pp',
        "worse_than_B": 'ρ* − B MM recall upper 95% bound < −5 pp',
        "classes": 'G3 (no advantage over C) / G1 (equivalent) / G2 (worse than B) / G1-superior (above B by >5 pp, treat as G1) / '
                   'undetermined-vs-B (treat as G2)',
        "S": 'At least 4 distinct values among 15 ρ* selections (LM seed × fold) and modal share < 1/2',
    },
}


def show(exp: str) -> None:
    p = prereg.reg_path(ROOT, exp)
    rec = json.loads(p.read_text(encoding="utf-8"))
    print(json.dumps({k: rec[k] for k in ("experiment", "registered", "spec_sha256", "spec_section_sha256")},
                     indent=1, ensure_ascii=False))
    try:
        prereg.verify(ROOT, exp, SCRIPTS[exp])
        print('Current specification sections and code match the registered hashes.')
    except Exception as e:  # noqa: BLE001
        print('Mismatch:', e)


if args.show:
    show(args.show)
    sys.exit(0)
if not args.experiment:
    ap.error('Specify --experiment or --show')
exp = args.experiment
missing = [str(p) for p in SCRIPTS[exp] if not p.exists()]
if missing:
    raise SystemExit(f'Missing registration scripts: {missing}')
extra = {"note": args.note, "scripts": [p.relative_to(ROOT).as_posix() for p in SCRIPTS[exp]]}
criteria = dict(CRITERIA.get(exp, {}))
if exp == "A3":
    extra["a3_0_check"] = prereg.a3_0_check(ROOT)
    print("§A3-0:", extra["a3_0_check"]["reason"])
if exp in ("A1", "A4"):
    dec = {}
    for name, d in (("A3", ROOT / "reports" / "A3_mlp"), ("A2", ROOT / "reports" / "A2_nested_cv")):
        s = d / "summary.json"
        if not s.exists():
            raise SystemExit(f'Missing {name} results ({s}). Under §5, finalize A1 and A4 registrations after reviewing A2 and A3 results.')
        js = json.loads(s.read_text(encoding="utf-8"))
        dec[name] = {"summary_sha256": sha(s),
                     "class": (js["decision_rule_5_1"]["class"] if name == "A3"
                               else js["judgement_primary"]["class"]),
                     "handling": (js["decision_rule_5_1"]["class"] if name == "A3"
                                  else js["judgement_primary"]["handling_for_A1_A4"]),
                     "S": None if name == "A3" else js["instability_S"]["S"]}
    extra["section5_inputs"] = dec
    sec8 = prereg.spec_sections(ROOT).get("8.", "")
    if '(complete)' in sec8:
        raise SystemExit('Complete the pending fields in §8 (A1 and A4 decisions) using A2 and A3 results before registration.')
    from memprobe_journal.decisions import plan
    extra["plan"] = plan(dec)
    print('§5 plan:', json.dumps(extra["plan"][exp], ensure_ascii=False))
    criteria["section5_decision"] = 'See §5 table, §5-4 and §8. The basis is recorded in section5_inputs and plan.'
    if exp == "A1":
        from memprobe.config import load_config
        from memprobe_journal.common import a1_out
        extra["models"] = {}
        for cfg_name in ("journal_olmo2.yaml", "journal_pythia410m.yaml"):
            cfg_p = ROOT / "configs" / cfg_name
            out_dir, role = a1_out(ROOT, load_config(cfg_p))
            pre = out_dir / "precheck_tokenizer.json"
            if not pre.exists():
                raise SystemExit(f'Missing A1-2 precheck ({pre}). Run a1_tokenizer_check.py --config configs/{cfg_name}')
            extra["models"][cfg_name] = {"role": role, "config_sha256": sha(cfg_p), "precheck_sha256": sha(pre),
                                         "precheck_decision": json.loads(pre.read_text(encoding="utf-8"))["decision"]}
    if exp == "A4":
        mans = sorted((ROOT / "data" / "journal_A4").glob("*/manifest.json"))
        if len(mans) != 1:
            raise SystemExit('Missing or ambiguous A4 dataset. Run a4_make_data.py first.')
        m = json.loads(mans[0].read_text(encoding="utf-8"))
        extra["a4_data"] = {"manifest": mans[0].relative_to(ROOT).as_posix(), "manifest_sha256": sha(mans[0]),
                            "problems_sha256": m["file_sha256"], "K": m["K"], "n_problems": m["n_problems"],
                            "seed": m["seed"]}
p = prereg.register(ROOT, exp, SCRIPTS[exp], criteria, extra)
print("registered:", p)
print(json.dumps(prereg.section_hashes(ROOT, exp), indent=1, ensure_ascii=False))
