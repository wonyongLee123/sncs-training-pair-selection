# Post hoc analysis plan by color presence (presence breakdown)

Written on 2026-10-25 before inspecting subgroup results or the stored estimates by presence (`by_presence` in `metrics.json`) during this analysis. This plan makes no claim about whether the authors had previously seen those values.
This is a descriptive, non-preregistered post hoc analysis. It does not change the confirmatory decisions (H1–H5) or abstract estimates. On 2026-10-25, before viewing the results, we agreed with the author to include the analysis in the appendix regardless of the outcome.

## 1. Objective

In the present variant, a distractor fact contains the memorized color. It is therefore unclear whether an M output reflects the learned association or selection of a color from context.

The two inputs of a switch pair contain the same facts. Presence is thus constant within the pair and provides no information about which input has which label. For retained pairs, presence correlates with the label. In the Pythia-1.4B probe pool, 57.6% of MM pairs and 39.7% of GG pairs are present (Table A5). We examine whether the C−A gain also occurs when the context omits the memorized color.

## 2. Existing outputs

- During Pythia-1.4B test evaluation, the registered pipeline (`metrics_by_presence` in `src/memprobe/metrics.py`, frozen on 2026-10-09) stored point estimates by detector and presence. We had not inspected those estimates during this analysis when drafting this plan. This analysis does not read that file.
- Stored input predictions (`predictions.parquet`) and pair scores (`pair_scores.parquet`) contain `presence_condition`. Use only the stored decisions (`det0`, `det1`, `predicted_M`) without rescoring, refitting, or changing thresholds.

## 3. Data and scope

| Model | Input files relative to the study directory |
|---|---|
| Pythia-1.4B | `runs/confirmatory_v1/pythia-1-4b__58c11a73c6/r0.3_e1/eval_probe_test/activation/{pair_scores,predictions}.parquet` |
| OLMo-2 | `reports/A1_olmo/eval_probe_test/activation/{pair_scores,predictions}.parquet` |
| Pythia-410M | `reports/A1b_pythia410m/eval_probe_test/activation/{pair_scores,predictions}.parquet` |

- Also read `bootstrap.csv` in the same directory for replication checks.
- Restrict the analysis to conditions A and C of the linear activation probe.
- Exclude surface features, MLPs, output logits, condition B, intermediate fractions, and the six-order evaluation. Six-order items have no present variant.

## 4. Subgroups

Classify pairs. Verify that both inputs in every pair share the same presence condition before computation. Stop on any mismatch.

- **P**: present.
- **N** includes original items whose context omits the memorized color. Pool absent and not_applicable.
- For absent and not_applicable separately, report only MM counts.

Filter pair metrics by pair-level `presence_condition` and FPR by input-level `presence_condition`. Retain all 19 original structure families before filtering so that subgroups share resampling weights.

## 5. Metrics and estimators

Use the definitions in Eq. (4) and the existing implementation (`rep_stat`).

- Compute MM recall, switch M recall, and FPR (G and O inputs in the subgroup) for A and C and their respective C−A differences.
- Compute (C−A)_P − (C−A)_N for MM recall and FPR.
- Average over sampling seeds, then weight LM seeds equally (existing `aggregate`).
- Use the same paired bootstrap over 19 test structure families as in the main analysis (5,000 replicates, seed 9001). Share resamples across subgroups. Report unadjusted 95% percentile intervals for this post hoc analysis.
- Withhold intervals if fewer than 95% of replicates are valid, as in the original rule.

## 6. Sample adequacy

Apply the registered six-order criteria. Report subgroup MM recall and the between-subgroup contrast only if the subgroup has at least 60 MM pairs across LM seeds and at least 10 distinct families with MM pairs across the three LM seeds. Otherwise report counts only. For switch M recall and FPR, apply only the rule in Section 5.

## 7. Procedure

1. Record the SHA-256 digest and timestamp of this plan in `README_manuscripts.md`.
2. Record the SHA-256 digests of the inputs.
3. **Replication check** — Use the same code without stratification to reproduce the following results. Stop before computing subgroup results on any mismatch.
   - Match the MM recall, switch M recall, and FPR rows in the corresponding `bootstrap.csv` (estimates and interval endpoints for A, C, and C−A) within 1e-9 in absolute value.
   - Match MM recall for A and C in Tables C1, C4, and C5 and the C−A recall and FPR differences and intervals in Table 3 to two decimal places (97.5% for Pythia-1.4B, 98.33% for OLMo-2 and Pythia-410M).
4. Count subgroup observations, apply Section 6, and estimate the metrics.
5. Save results to `analysis/presence_breakdown.json`.

## 8. Interpretation and reporting

Fix these rules before inspecting results and apply them separately to each model.

- This analysis does not test hypotheses. Avoid the terms “support” and “reject.”
- If the MM recall C−A interval in N lies above zero, report that the gain is also observed when the memorized color is absent from context.
- If it includes zero, report that the gain in N is inconclusive and add one sentence to Section 8 (Limitations).
- If it lies below zero, report that C has lower MM recall than A in N and add one sentence to Section 8 (Limitations).
- If N fails Section 6, report counts only and state that the gain in N cannot be assessed for this model.
- If the subgroup contrast interval excludes zero, describe its direction. Otherwise state that the difference is inconclusive.
- Include one table in Appendix A labeled “post hoc, non-preregistered” and one sentence in Section 6.1. Leave the abstract and confirmatory results unchanged.

## 9. Access log

- Leave existing test access logs (`docs/test_access_log.jsonl`, `reports/*/test_access_log.jsonl`) unchanged.
- Create `analysis/presence_breakdown_access.json` to record files read, SHA-256 digests, timestamps, and purpose ("read-only post hoc breakdown of stored test predictions; no rescoring, refitting, or threshold change").
- Document this post hoc access in one sentence in Appendix H.
