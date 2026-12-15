# Online Resource 1

**English edition.** This tree contains translated source and documentation. The numerical results and model settings are unchanged. Use this directory for the diagnostics below. To check historical hashes or run frozen evaluations, run `python -B verify_public.py --restore work/registered` from the [repository root](../README.md), then follow Sections 1–3 from `work/registered/ESM_1`.

**Article:** Training-Pair Selection Shapes Probe Recall in a Controlled Knowledge-Conflict Task

**Authors:** Won-Yong Lee, Geon Park, Yejin Kim, and Hye-Young Kim (Hongik University)

Run the commands in this guide from the ESM_1 directory. Paths in the archived result index retain the original numbering.

This directory provides the code, aggregate results, preregistration records, and
instructions for reproducing the experiments. Its figure identifiers refer
to the original experiment reports. Manuscript Figures 1, 2, and 3 correspond
to figures 4, D1, and 3 in the archive, respectively.

## SN Computer Science manuscript

Tables 3, 11 and 13 and the additional sensitivity analyses use the scripts below.
The experiment identifiers and internal report numbers in the original records are unchanged.
In particular, the archived tables A5 and A6 mentioned below use the numbering of the original experiment reports.

### Additional diagnostics

In the ESM_1 directory, use Python 3.11 with NumPy 2.4.6, pandas 3.0.6 and PyArrow 25.0.1. PyArrow 19.0.0 failed to read the Parquet metadata in a compatibility test. Use the versions in the follow-up requirements if a reader reports a repetition-level histogram error.

~~~sh
python paper/analysis/sn_diagnostics.py ../ESM_2_EN.zip --out diagnostics.json
~~~

The first argument can also be the directory containing `additional_experiments`.
The reference output is `paper/analysis/sn_diagnostics.json`. The script computes proportions and differences of proportions. Multiply these by 100 to obtain percentages and percentage points, respectively. AUROC remains on the zero-to-one scale.

- The two-order estimates use the G8 and A1 aggregate files. Table 3 pairs each probe's MM recall, overall FPR and input AUROC with the corresponding recall change and upper bound for the FPR change. The logit reference uses one score per input and adaptation seed. The two OLMo-2 free-text notes for H4a and H4b in `claims.json` say 97.5%. The structured fields and bootstrap files use 98.33% as in the manuscript. The historical records have been preserved.
- The secondary difference in gains is the stored `generalization_gap` contrast `C-A`. It uses the joint bootstrap distribution. The alternative seed weights and the checks against different margins are post hoc. For the latter, compare the stored bounds in G8, A1 and `results/reports/A4_orders/summary.json` with the alternative margins in Appendix B. A4's summary already uses percentage points.
- Table 11 uses 15 probe-level rates per condition. For each probe, the denominator outside GG equals the number of negative inputs minus twice the GG pair count. The calculation subtracts false positives on GG inputs before division.
- The post hoc holdout diagnostic counts test inputs with no eligible training target assigned the same learned color after holding out the corresponding fold. This check uses the candidate pool before sampling.
- Table 13 uses the matched N = 428 probes in Online Resource 2. The post hoc analysis keeps the archived decisions fixed, resamples the same 19 structure groups across conditions and seeds, and computes the mean paired change and its unadjusted percentile interval. It includes only MG and GM test pairs. The script sets the random seed to 9001 and uses 5,000 draws. The verification program in Online Resource 2 checks the original follow-up comparisons.

### Manuscript Figure 3

From this directory, run `python paper/figures/make_sn_figure3.py results` with the main scientific Python dependencies to write `Fig3.pdf` in the working directory. The script uses the same generated data, settings and representative repetition as the original Figure 3 script. It checks MM recall against `results/reports/toy/toy_results.csv` and reads averages over ten repetitions from `toy_summary.csv`. The panel descriptions and mean recall values appear in the caption and accompanying text. This simulation uses no language model predictions.

## Layout

| Path | What it is |
|---|---|
| `src/memprobe/` | Main package: data generator, LoRA training, behaviour labelling, activation collection, probes, calibration, cluster bootstrap. Original implementation frozen for the main experiment (41 files hashed in `docs/preregistration.json`). |
| `src/memprobe_journal/`, `scripts/journal/` | Additional experiments A1–A4 (independent model family and smaller model, nested CV of the selection procedure, MLP probe, six sentence orders). |
| `scripts/exploratory_rho_sweep*.py` | Exploratory retained-share sweep on the pilot split. |
| `configs/` | `confirmatory.yaml`: main experiment (its `freeze:` block holds the preregistration hashes). `pilot_1p4b.yaml`: LM-setting selection and pilot. `journal_olmo2.yaml`, `journal_pythia410m.yaml`: A1, as registered. `smoke.yaml`: tests. |
| `tests/` | CPU tests (`pytest -m "not lm"`). |
| `docs/preregistration.json` | Main-experiment preregistration: configuration, hypotheses, decision rules, bootstrap, failure policy, and implementation hashes. Locked before any test-split label or activation was read. |
| `reports/journal_prereg/` | A1–A4 registrations (`prereg.json`: specification section hashes, code hashes, decision plan) and the superseded first A1 registration with its reason (`archive/`). |
| `journal_experiment_spec_A1-A4.md` | Specification of A1–A4, registered by section. Read by the A1–A4 scripts. |
| `rho_sweep_analysis_spec.md` | Specification of the exploratory sweep. Read by `scripts/exploratory_rho_sweep.py`. |
| `results/` | The original outputs and logs (CSV/JSON), under their original relative paths; see [Where each result is](#where-each-result-is). Kept apart from the ESM_1 root so that a rerun starts from a clean state. |
| `paper/figures/` | `make_figures.py` draws Figures 1, 4, 5, and D1 from result files; `make_toy_figure.py` draws Figure 3 from the two-dimensional toy example (`reports/toy/`) and checks the redrawn repetition against the stored results; `plotted_values.csv` lists every plotted value with its source (its `figure` column gives the archived report number). The paper calls the training sets ρ = 0, 0.125, 0.25, 0.5, and Random; the result files and registration records label them `A`, `C_0.125`, `C_0.25`, `C`, and `B`, and the selected share `rho_star`. |
| `paper/analysis/` | `pair_type_distribution.py` computes Table A5, a post hoc, non-preregistered description of pair-type composition in the probe pool; `pair_type_distribution.json` is its original output. `presence_breakdown.py` computes Table A6, a post hoc, non-preregistered breakdown of the composition effect by color presence; `presence_breakdown_plan.md` (English translation here) is its analysis plan, fixed by SHA-256 before any subgroup estimate was computed, and `presence_breakdown.json` and `presence_breakdown_access.json` are its original output and access record. |
| `verify_preregistration.py` | Read-only check of all registration hashes. |
| `verify_release.py` | Standard-library check of all distributed file hashes. |
| `reproduce.py` | Workspace-portable launcher for the unchanged main-experiment implementation; see `REPRODUCIBILITY.md`. |
| `package_release.py` | Verified code-supplement ZIP and SHA-256 sidecar. |
| `release_tests/` | Release integrity and portability tests. |
| `env/` | `requirements.lock.txt` (hashed in the preregistration) and `environment_report.json` (hardware and versions; interpreter path redacted). |

The original specifications, code, and records are available in the restored snapshot. Hashes in the historical records refer to that snapshot. The instructions below refer to the original public files.

## 1. Check the preregistration records (no GPU, standard library only)

```bash
python verify_release.py --strict
python verify_preregistration.py
```

Expected: `EXPECTED 1, NOT INCLUDED 9, OK 143`, exit code 0.

- **OK (143):** code, registered specification sections, configurations, environment lock, split manifest,
  and recorded registration inputs are byte-identical to the registered hashes.
- **EXPECTED (1):** the superseded first A1 registration. `scripts/journal/a1_evaluate.py` was edited two
  minutes after it, so A1 was re-registered before any A1 training or evaluation
  (`reports/journal_prereg/archive/A1_20261018T203319Z/ARCHIVE_REASON.json`).
- **NOT INCLUDED (9):** four internal planning documents hashed at registration (study feature list,
  related-work comparison, literature evidence table, novelty matrix) and five whole-file copies of the specification. The A1–A4 registrations lock
  the specification by section, and every registered section is checked.

Edits made for this public release (none touches registered content):
- One header line of `journal_experiment_spec_A1-A4.md`, above the first section and therefore outside
  every registered section, was edited to remove the title and venue of an earlier, unsubmitted draft.
- In `rho_sweep_analysis_spec.md` (exploratory analysis, not preregistered), three internal notes about
  manuscript drafting were removed; the analysis rules are unchanged. Its hash therefore differs from
  `spec_sha256` in `results/reports/exploratory_rho_sweep/run_record.json`.
- `configs/journal_*.yaml` are shipped as registered. During the run, the runner wrote the selected
  setting (r = 0.3, 1 epoch) into `training.selected_*` after selection
  (`results/reports/journal_runs/run_log.jsonl`, event `config_filled`).

Hashes are over raw bytes; `.gitattributes` disables newline conversion.

## 2. Install

Use Python 3.11 in a fresh environment. For CPU checks:

```bash
python -m pip install -r env/requirements-cpu.txt
python -m pip install --no-deps -e .
python -m pytest -m "not lm" tests release_tests
```

For GPU training, install the recorded Torch/CUDA build and use
`env/requirements-lm.txt` as described in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
The original `env/requirements.lock.txt` is preserved as registration evidence;
its machine-local editable path makes it unsuitable as a direct install recipe.

The experiments ran on one NVIDIA RTX 4060 Laptop GPU (8 GB), about 40 GPU hours in total
(LoRA training 31.2 h, behaviour labelling and activation collection 8.2 h, six-order collection 0.6 h).

## 3. Rerun

Run from the ESM_1 root. Outputs are written to `data/`, `artifacts/`, `runs/`, `reports/`, and
`docs/test_access_log.jsonl`. Evaluation commands check the registration hashes first and refuse to run if
they do not match; every opening of a test split is logged.

### 3.1 Data (CPU)

```bash
python reproduce.py make-data     --config configs/confirmatory.yaml
python reproduce.py validate-data --config configs/confirmatory.yaml
python verify_preregistration.py   # now also checks the regenerated data/manifests/.../split_manifest.json
```

Before evaluation, run `python reproduce.py check-freeze --config configs/confirmatory.yaml`.
The new launcher allows workspace relocation while retaining every other freeze check;
the original implementation remains unchanged. The generator is deterministic;
the regenerated split manifest is byte-identical to the registered one.

### 3.2 Main experiment (Pythia-1.4B)

```bash
# LM-setting selection on the LM-dev split (LM seed 11; r in {0.1, 0.3, 0.5}; epochs 1, 3, 5)
python reproduce.py train-lm --config configs/pilot_1p4b.yaml --lm-seed 11
for R in 0.1 0.3 0.5; do for E in 1 3 5; do
  python reproduce.py collect --config configs/pilot_1p4b.yaml --lm-seed 11 --split lm_dev --m-ratio $R --epoch $E
done; done
python reproduce.py select-lm-setting --config configs/pilot_1p4b.yaml --lm-seed 11
# pilot: three LM seeds and the yield audit used to fix N
python reproduce.py run-stage   --config configs/pilot_1p4b.yaml --stage lm
python reproduce.py pilot-audit --config configs/pilot_1p4b.yaml
# main run under the frozen configuration
python reproduce.py run-stage --config configs/confirmatory.yaml --stage lm
python reproduce.py run-stage --config configs/confirmatory.yaml --stage probes     # select, fit, calibrate
python reproduce.py evaluate              --config configs/confirmatory.yaml --reason "<why>"
python reproduce.py output-logit-baseline --config configs/confirmatory.yaml --reason "<why>"
python reproduce.py controls              --config configs/confirmatory.yaml --reason "<why>"
python reproduce.py analyze-pairs --config configs/confirmatory.yaml
python reproduce.py report        --config configs/confirmatory.yaml
python reproduce.py toy           --config configs/confirmatory.yaml
```

`configs/pilot_1p4b.yaml` and `configs/confirmatory.yaml` contain the selected setting (r = 0.3, 1 epoch).
To repeat the selection from scratch, set `training.selected_*` in `pilot_1p4b.yaml` to `null` first.

### 3.3 Additional experiments A1–A4

`<cfg>` is `configs/journal_olmo2.yaml` (OLMo-2-0425-1B, confirmatory) or `configs/journal_pythia410m.yaml`
(Pythia-410M, secondary). The scripts verify the registrations in `reports/journal_prereg/` before running.

```bash
# A3 (MLP probe) and A2 (nested CV) use the main-experiment probes and activations
python -I scripts/journal/a3_mlp.py .
python -I scripts/journal/a2_nested_cv.py .
# A1
python -I scripts/journal/a1_tokenizer_check.py . --config <cfg>
python -I scripts/journal/a1_train_select.py . --config <cfg> --mode select
#   copy the selected setting (reports/<model>/lm_setting_selection.json) into training.selected_* of <cfg>
python -I scripts/journal/a1_train_select.py . --config <cfg> --mode train-selected
python -I scripts/journal/a1_train_select.py . --config <cfg> --mode collect
python -I scripts/journal/a1_pool_check.py . --config <cfg>
python -I scripts/journal/a1_evaluate.py . --config <cfg> --prepare-only
python -I scripts/journal/a1_evaluate.py . --config <cfg> --reason "<why>"
python -I scripts/journal/a2_nested_cv.py . --config <cfg> --experiment A1
# A4: six sentence orders on new problems from the test structure groups
python -I scripts/journal/a4_make_data.py .
python -I scripts/journal/a4_collect.py .
python -I scripts/journal/a4_evaluate.py . --count-only     # counts MM-6 problems before any probe score
python -I scripts/journal/a4_evaluate.py .
```

`scripts/journal/run_a4_a1.py` runs the A1 and A4 steps unattended, including the config update after
selection; it is the runner that produced the original A1/A4 results.

### 3.4 Exploratory sweep, figures, and Tables A5–A6

```bash
python -I scripts/exploratory_rho_sweep.py .
python paper/figures/make_figures.py results    # from the shipped results
python paper/figures/make_figures.py .          # from your rerun
python paper/figures/make_toy_figure.py results # Figure 3, from the shipped toy results
python paper/analysis/pair_type_distribution.py .   # Table A5, from your rerun
python paper/analysis/presence_breakdown.py . presence_rerun   # Table A6, from your rerun
```

`pair_type_distribution.py` reads the probe-pool prompts and behaviour labels and the stored training-set
selections (`runs/.../selection/*/selection.parquet`). None of these is included, so it runs only after the
data, labelling, and probe stages have been rerun. It never reads the tuning, calibration, or test splits, or
any probe score, and it fits nothing.

`presence_breakdown.py` reads the stored activation-probe test predictions and pair scores
(`eval_probe_test/activation/*.parquet`) and `bootstrap.csv` of the three models, so it runs only after the
main and A1 evaluations have been rerun. It first checks the plan's hash, then stops unless the unsplit
estimates reproduce the stored bootstrap table; it never rescores, refits, or changes thresholds. Give it an
output folder as above: it never overwrites an existing access record, and appends a rerun only with a reason.

## Where each result is

All paths below are under `results/`. `summary.json` files store values rounded to four decimals;
`bootstrap.csv` and `results.csv` hold full precision.

| Result in the paper | Files |
|---|---|
| Main result, Pythia-1.4B, two orders (gap, composition effect, all conditions and contrasts) | `result/g8_evaluation/pythia-1-4b__58c11a73c6/2026-10-09_g8_v1/` (`claims.json`, `bootstrap.csv`, `per_seed_contrasts.csv`, `metrics_table.csv`) |
| Independent family, OLMo-2-0425-1B | `reports/A1_olmo/` (`summary.json`, `results.csv`, `yields.csv`, `eval_probe_test/activation/`) |
| Six-order definition (MM-6) | `reports/A4_orders/` (`summary.json`, `results.csv`, `mmk_count.json`, `retention_table.csv`) |
| Selection procedure, nested CV | `reports/A2_nested_cv/`, `reports/A1_olmo/nested_cv/`, `reports/A1b_pythia410m/nested_cv/` |
| MLP probe | `reports/A3_mlp/`, `reports/A1_olmo/eval_probe_test/mlp_journal/`, `reports/A1b_pythia410m/eval_probe_test/mlp_journal/`, `reports/A4_orders/summary.json` (`secondary.mlp`) |
| Smaller model, Pythia-410M | `reports/A1b_pythia410m/` |
| Controls: output-logit baseline, surface-feature probes, label permutation | `result/g8_evaluation/…/output_logit_summary.json`, `result/g8_evaluation/…/label_permutation*.csv`, `reports/confirmatory_v1/pythia-1-4b__58c11a73c6/r0.3_e1/table_controls.csv`, `reports/A1_olmo/eval_probe_test/{output_logit,surface_*}/`, `reports/A1b_pythia410m/eval_probe_test/{output_logit,surface_*}/` |
| Data, splits, generator audit | `data/manifests/context/e71f84ab1056/` (`split_manifest.json`, `data_audit.json`) |
| Pair-decomposition checks | `result/g9_report/pythia-1-4b__58c11a73c6/2026-10-09_g9_v1/` |
| LM-setting selection, choice of N, behaviour yields | `reports/dev/pythia-1-4b__58c11a73c6/lm_setting_selection_seed11.json`, `reports/pilot/pythia-1-4b__58c11a73c6/pilot_audit.json`, `reports/A1_olmo/{lm_setting_selection,pool_check,precheck_tokenizer}.json`, same for `reports/A1b_pythia410m/` |
| Training-set composition (retained share of condition B) | `runs/*/*/r0.3_e1/seed_*/sel_*/selection/selection_audit.json` |
| Exploratory retained-share sweep (pilot split) | `reports/exploratory_rho_sweep/` |
| Two-dimensional toy example | `reports/toy/` |
| Test-split openings and execution history | `docs/test_access_log.jsonl` (main experiment), `reports/A1_olmo/test_access_log.jsonl`, `reports/A1b_pythia410m/test_access_log.jsonl`, `reports/journal_prereg/access_log.jsonl`, `reports/journal_runs/run_log.jsonl`; the later post hoc reread for Table A6 is recorded in `paper/analysis/presence_breakdown_access.json` (ESM_1 root) |
| Figures 1, 3, 4, 5, D1 | `paper/figures/plotted_values.csv` (ESM_1 root) |
| Table A5, pair-type composition of the probe pool (post hoc, non-preregistered) | `paper/analysis/pair_type_distribution.json` (ESM_1 root) |
| Table A6, composition effect by color presence (post hoc, non-preregistered) | `paper/analysis/presence_breakdown.json`, with `presence_breakdown_plan.md` and `presence_breakdown_access.json` (ESM_1 root) |

## What is not included

| Artefact | Size | How to obtain |
|---|---|---|
| Generated prompts (`data/prompts/`) | 97 MB | Section 3.1; hashes in the split manifest |
| Six-order problems (`data/journal_A4/*/problems.jsonl`) | 12 MB | `scripts/journal/a4_make_data.py` (seed and sha256 in `results/data/journal_A4/*/manifest.json`) |
| Behaviour labels (`data/labels/`) | 187 MB | Rerun labelling; yields are in the result files |
| Per-input predictions and pair scores (`*.parquet`) | ≈ 290 MB | Rerun evaluation |
| Training-set selections (`runs/.../selection/*/selection.parquet`, 225 files) | ≈ 10 MB | Rerun the probe stage; selection summaries are in `results/runs/.../selection_audit.json` |
| LoRA adapters, activations, probe coefficients | ≈ 34 GB | Rerun training and collection |
