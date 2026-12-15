# Additional experiments for the journal study (A1–A4)

Manuscript: [public release: earlier draft title and venue removed. This line lies outside the registered sections.]

Purpose: evaluate questions about generalization, selection and measurement raised during manuscript preparation.

| ID | Experiment | Research question | Resources |
|---|---|---|---|
| A1 | OLMo-2 1B replication | Does the effect extend beyond Pythia? | GPU, about two days |
| A2 | Nested CV for Algorithm 1 | Compare with B on data held out from selection. | CPU |
| A3 | MLP probe | Does the result extend to the nonlinear probe in [1]? | GPU recommended, about two hours. CPU slower (§7-4). |
| A4 | K sentence orders | Does the two-order definition generalize? | GPU inference |

**Sequence.** Run A3 and A2, use the results to finalize A1 and A4 registrations, then run A1 training and A4 inference in parallel before analysis.

---

## 0. Common rules

1. **Registration.** Record the following before each experiment.
   - Specification, code hashes and decision criteria.
   - Log hashes at each evaluation as in the original registration.
2. **Existing Pythia-1.4B test split.** Keep sealed unless A3 confirms that MLP test evaluation was registered (§A3-0).
   - The 2026-10-18 check ruled out this exception. Keep the original Pythia test split closed throughout A1–A4.
3. **Fixed settings from the main experiment.**
   - N = 512 balanced pairs
   - Sampling seeds: 101, 202, 303, 404, 505
   - LM seed: 11, 23, 47
   - Fit scaling statistics on selected training inputs only.
   - Use L2 logistic regression with L-BFGS, tolerance 1e−6 and 5,000 iterations. Select C_reg from {0.01, 0.1, 1, 10} by tuning AUROC. Prefer smaller values in ties.
   - Choose the lowest feasible threshold with calibration FPR ≤ 5% on G and O.
   - Sample without replacement and exclude pairs containing O.
4. **Uncertainty.**
   - Confirmatory analyses use 5,000 paired structure-group bootstrap replicates and 97.5% intervals for two Bonferroni-adjusted hypotheses.
   - Exploratory analyses use 95% intervals.
   - Average sampling seeds first, then weight LM seeds equally.
5. **Reporting.** Apply prespecified rules and report unmet criteria as well.

---

## A1. Independent family replication with OLMo-2 1B

### A1-1. Model selection

| Item | Pythia-1.4B (original) | **OLMo-2-0425-1B (selected)** | TinyLlama-1.1B (fallback) | SmolLM2-1.7B (reference) |
|---|---|---|---|---|
| Developer | EleutherAI | Ai2 | TinyLlama project | Hugging Face |
| Parameters | 1.4B | About 1.5B | 1.1B | 1.7B |
| Layers / width | 24 / 2,048 | 16 / **2,048** | 22 / 2,048 | Unverified |
| Architecture | GPT-NeoX | OLMo-2 (RMSNorm, SwiGLU, RoPE) | Llama-2 | Llama family |
| License | Apache 2.0 | Apache 2.0 | Apache 2.0 | Apache 2.0 |
| Training data | Public (Pile) | Public (Ai2) | Public sources (SlimPajama, StarCoderData) | Partial |
| Intermediate checkpoints | Yes | Yes | Yes | Unverified |

**Rationale for OLMo-2 1B**
- Weights, training data, intermediate checkpoints and code are publicly available, as for Pythia.
- Matching the 2,048-dimensional input controls probe width across models.
- Different architecture, data and tokenizer support a cross-family replication.
- Register TinyLlama-1.1B as fallback for technical issues such as tokenizer incompatibility.

### A1-2. Pretraining checks before examining outcomes

1. Pin the model commit hash.
2. Check tokenization separately for OLMo-2.
   - Count tokens for 26 names and 24 colors.
   - Report the proportion of multi-token answers.
   - Count within-problem first-token collisions between learned and contextual colors for the logit reference.
   - Register a switch to the difference in full sequence log probabilities if any collision occurs.
3. Reuse the exact Pythia problems, splits and both orders.

### A1-3. LoRA adaptation

- Match Pythia hyperparameters.
  - rank 8, alpha 32, dropout 0.1
  - AdamW, lr 5×10⁻⁵, weight decay 0.01
  - effective batch 16, gradient clipping 1.0, warmup 5%
  - Use answer-only loss and bfloat16.
- Target q_proj, k_proj and v_proj in every layer.
  - These correspond to the fused Pythia query_key_value projection.
  - The 2026-10-18 check found 16 KV heads without GQA and three 2,048→2,048 projections. OLMo has 16 × 3 × 8 × (2,048 + 2,048) = 1,572,864 LoRA parameters. Pythia has 24 × 8 × (2,048 + 6,144) = 1,572,864.
- Assign the learned answer with probability r and the contextual answer otherwise. Both orders share the target.
- Select (r, epoch) under the Pythia rule.
  - Grid: r ∈ {0.1, 0.3, 0.5}, epoch ∈ {1, 3, 5}.
  - Use LM seed 11 on the LM development split.
  - Take the first eligible setting in ascending order of epoch and then r.
    - M ≥ 5%, G ≥ 5%, O ≤ 30%
    - Require at least one MM, GG and switching pair each.
- Check candidates in priority order and stop immediately on success.
  1. (1 epoch, r = 0.1) → (1, 0.3) → (1, 0.5)
  2. If none qualifies, resume each r to epoch 3 and then epoch 5 in the same order.
  3. Continue from checkpoints without restarting.
  4. **Required schedule check (2026-10-18).** Before A1 registration, verify whether the selected Pythia adapter used a five-epoch schedule stopped after one epoch or a one-epoch schedule. Match that schedule during OLMo selection and final training. Revise the statement below if necessary.
     Use a five-epoch schedule as for Pythia. The adapter at epoch e corresponds to that checkpoint of the full run. A small CPU float32 test confirmed bitwise equivalence after a pause and restart (§7-3).
     - Check on 2026-10-18: train_meta.json, events.jsonl and checkpoint_meta.json for seeds 11, 23 and 47 confirmed a five-epoch schedule and epoch-one selection.
       - Of 15,625 steps (3,125 per epoch), 781 were warmup (5%). The learning rate reached 5×10⁻⁵ at step 780.
       - The epoch-one checkpoint at step 3,125 had a learning rate of 4.21×10⁻⁵ during decay.
       - Training continued through step 15,625 with final learning rate zero.
- Train seeds 11, 23 and 47 at the chosen setting, reusing seed 11.
- Exclude probe results from this decision.

### A1-4. Behavioral labels and activations

- Greedy decoding, up to 16 tokens. Apply NFKC, trim, lowercase and remove one final period.
- Label exact learned answers M, contextual answers G and all others O.
- Extract the 2,048-dimensional final prompt token at the last decoder block output before final normalization.
  - Match Pythia by using a forward hook. HF hidden_states[-1] can follow final normalization.
- Collect pool, tuning, calibration, pilot and test splits.
- Report M/G/O and MM/GG/switching yields by split and seed.

### A1-5. Feasibility from pool counts before fitting

- C requires 128 MM and 128 GG. A and C₀.₁₂₅ require 512 and 448 switching pairs respectively.
- Retain N=512 if every seed has sufficient candidates.
- Otherwise record the largest feasible multiple of 64 shared by all conditions and seeds before examining any probe outcomes.

### A1-6. Probe study matching Pythia

- A, C₀.₁₂₅, C₀.₂₅, C and B with three LM seeds and five sampling seeds.
- Primary linear probe and MLP. Determine the MLP role from A3 at registration.
- Controls include output logits, three surface probes and label permutation.
- Apply the A2 nested CV procedure to OLMo.
- Evaluate each probe family once on the new OLMo predictions.

### A1-7. Confirmatory H4 hypotheses

- H4a: D_A = Rec_MM(A) − Rec_S(A) < 0 on OLMo. Require upper 97.5% bound < 0.
- H4b: Δ = Rec_MM(C) − Rec_MM(A) > 0. Require positive lower 97.5% bound and upper FPR difference bound ≤2 pp.
- The 97.5% level assumes only H4a and H4b. If H4c or others are registered, use 1 − 0.05/k (§7-6).
- Apply the same 5 pp minimum effect as for Pythia.
- Report cross-model differences descriptively without a formal test.

### A1-8. Outputs

- reports/A1_olmo/yields.csv contains behavioral yields.
- reports/A1_olmo/results.csv adds a model column to the main schema.
- `summary.json`
- Plot OLMo as in archived Figure 1 and compare both models side by side.

---

## A2. Independent nested-CV evaluation of Algorithm 1

### A2-1. Design

- E contains 30 structure groups, ten each from tuning, calibration and pilot.
  - Use the probe pool only to draw training pairs.
  - Exclude the test split.
  - Disclose prior pilot use in choosing N.
- Split E into five fixed-seed outer folds of six structure groups.
- Divide the remaining 24 groups into two inner sets.
  - U′ (12 groups) selects C_reg.
  - V′ (12 groups) supplies calibration and contributes to ρ selection.
- Stratify by source split (§7).
  - Each outer fold includes two groups per split.
  - U′ and V′ each contain four groups per source.
  - Pilot groups have about four times as many problems, so stratification limits fold-size variation.
  - Use derive_seed("journal-A2-folds", seeds.split).
- Reuse frozen A, C₀.₁₂₅, C₀.₂₅, C and B samples. Match the exploratory sweep for other fractions. Training samples and scaling stay fixed across folds. Select C_reg on U′ and calibrate on V′.
- Choose one ρ* per LM seed and outer fold by mean recall over five sampling seeds. Prefer lower ρ on ties. This yields 15 selections.
- For each outer fold perform the following steps.
  1. Run Algorithm 1 on U′ and V′.
     - Fix R = {0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0}. Exclude post hoc values such as 0.82.
     - Primary selection uses recall on all M inputs in U′ ∪ V′.
     - Sensitivity analysis uses MM recall.
  2. Evaluate selected probes on the outer fold.
  3. Evaluate A, C, fixed 0.75 and B on that fold using the same U′/V′ protocol for regularization and threshold.
- Three LM seeds × five sampling seeds × five folds × (nine grid points + B).

### A2-2. Reporting

- Pool outer-fold MM recall, switching-M recall, overall M recall, FPR and AUROC.
- Compute 95% cluster bootstrap intervals across the 30 groups in E for these contrasts.
  - ρ* − A
  - ρ* − C
  - ρ* − B (key contrast)
  - ρ* − fixed 0.75
- Report ρ* by fold and LM seed under both selection criteria.

### A2-3. Prespecified decisions

- Superiority over C requires MM recall difference lower bound >0 and FPR difference upper bound ≤2 pp.
- Equivalence to B requires the entire 95% interval for ρ* − B to fall inside ±5 pp.
  - Use MM recall and exclude endpoints equal to ±5 pp (§5-3).
  - The 5 pp equivalence margin matches the registered minimum practical effect.
- If equivalent, state that explicit selection performs comparably to the pool-determined B fraction.

### A2-4. Outputs

- `reports/A2_nested_cv/results.csv`
  - Columns: lm_seed, sample_seed, outer_fold, condition, rho_selected, rho_actual, C_reg, threshold, mm_recall, sw_recall, all_m_recall, fpr, auroc
- `summary.json`
- Plot the ρ* distribution and MM recall and FPR by condition.

---

## A3. MLP probe

### A3-0. Eligibility check

Check whether the original registration included an MLP comparison.

- If yes, log and hash one Pythia test evaluation for the new family.
- Otherwise use the pilot split for exploratory evaluation.
- Resolve missing or ambiguous evidence in favor of pilot evaluation.
- Search the registration for mlp, MLP, probe type and classifier and inspect eligibility for test evaluation.
- On 2026-10-18, docs/preregistration.json confirmed that only exploratory pilot evaluation was eligible.
  - The primary type is logistic_l2.
  - The only mlp_probe extension was disabled (sklearn, hidden width 64).
  - planned_extensions contains common_scaler and affine_calibration only.
  - The A3 registration command and a3_mlp.py both record these findings.

### A3-1. Classifier settings

- Follow the two-layer classifier in the appendix of [1]. Use documented defaults only for unspecified values.
  - Preliminary defaults: widths 256–128, ReLU, Adam at 1e−3, batch 64, up to 200 epochs and tuning loss patience 10.
  - **Superseding settings.** The 2026-10-18 review of Appendix 2 of [1] for in-context inference replaces those preliminary values where specified.
    - Two layers at twice model width give 2,048 → 4,096 → 4,096.
    - Use ReLU, Adam at 1×10⁻⁵ and batch size 32.
    - Use binary cross-entropy for up to 100 epochs with early stopping on validation accuracy.
    - Check of the original document on 2026-10-18 confirmed the negative exponent lost during PDF extraction.
  - **Additional choices from the defaults and main protocol**
    - Use patience 10 and keep the earlier tied epoch.
    - Compute tuning balanced accuracy at z≥0. Under equal M/G counts, accuracy equals balanced accuracy. With only 6–21% M in our tuning split, ordinary accuracy can favor all-negative decisions.
    - Use PyTorch default initialization (Kaiming uniform).
    - Estimate input scaling on selected training inputs.
    - Use Adam weight_decay as an L2 gradient term including biases.
  - The MLP has roughly 25 million parameters for 1,024 inputs. Preserve the architecture in [1], disclose the smaller sample and apply M4 where appropriate.
  - A synthetic check with 1,024 inputs of width 2,048 reduced loss from 0.69 to 0.002 at 1×10⁻⁵. Tuning AUROC was comparable to a linear probe in this check.
- Select weight decay from {0, 1e−4, 1e−3, 1e−2} by tuning AUROC. Prefer larger values on ties.
- Pair initialization seeds one-to-one with sampling seeds.
  - Optionally add three initializations for one LM seed.
- Use the output logit z with the linear calibration rule.

### A3-2. Conditions, metrics and decisions

- A, C₀.₁₂₅, C₀.₂₅, C and B each have 3 × 5 = 15 fits, 75 total.
- Compare linear and MLP MM recall, switching-M recall, FPR, AUROC, D_A, Δ and FPR differences side by side.
- **Decisions**
  - Composition effect: Δ lower bound >0 and upper FPR difference bound ≤2 pp.
  - Gap: D_A < 0.
    - Operationally require upper 95% bound <0 as for linear H1.
  - Use exploratory paired 95% bootstrap intervals over ten pilot groups (§0.4).
  - Report discrepancies and restrict claims to linear probes as needed.

### A3-3. Outputs

- `reports/A3_mlp/results.csv`
  - Columns: lm_seed, sample_seed, condition, eval_split, weight_decay, epochs_trained, threshold, mm_recall, sw_recall, fpr, auroc
- `summary.json`
- Linear versus MLP comparison table

---

## A4. Additional orders for Pythia-1.4B

### A4-1. Purpose

MM initially requires learned answers under both fixed orders. Test whether the following findings persist under K orders.
1. Gap under A
2. Improvement from including stable pairs

### A4-2. Data

- Generate fresh evaluation problems from the 19 existing test groups without duplicating test problems.
  - Generate 2,000 problems to match test scale.
  - Fix the generation seed.
  - Original test problems remain sealed.
- Fix K=6 before observing model outputs. Require at least half of all positions to change between orders.
  - Operational rules (§7) follow.
    - Keep original generator orders 0 and 1.
    - Draw orders 2–5 from the same random stream subject to the distance rule against all preceding orders. All 15 order pairs must qualify.
- Use original problems only.
  - Originals precede construction of present twins and fall into absent and not_applicable.
  - Preserve the generator probability q = 2·na/(1+na) = 0.253 for inapplicable groups.
- Generation dry run in a temporary workspace on 2026-10-18:
  - 2,000 problems, 12,000 rows and 19 groups.
  - 1,494 absent and 506 inapplicable problems.
  - Minimum positional difference at least 0.50, mean 0.63.
  - No overlap with seven prior splits in pair_id, origin_id, fact sets or prompts.
- Reuse the original generator, oracle and Pythia-1.4B adapters (11, 23, 47) and matching inference settings.

### A4-3. Labels

- Use all K behavioral labels.
- MM-K: all M.
- GG-K: all G.
- Mixed: M and G without O.
- O-containing: at least one O.
- Report the share of two-order MM cases that remain MM-K.
  - Define two-order behavior from orders 0 and 1.

### A4-4. Evaluation

- Reuse all original probes and thresholds for A, C₀.₁₂₅, C₀.₂₅, C and B across three LM and five sampling seeds.
- **Metrics**
  - Average the detected fraction of K inputs over MM-K problems.
  - Measure M recall in mixed problems.
    - Average the detected fraction among M inputs within each mixed problem, assigning equal weight to problems.
    - Report the pooled input estimate separately.
  - The initial FPR wording referred to G/O inputs in GG-K and mixed problems.
    - Those categories exclude O inputs, so the following operational definition supersedes that wording.
    - Compute FPR on all G/O inputs, including problems containing O, as in the main study.
- **Confirmatory H5**
  - H5a: Rec_MMK(A) < Rec_mixed-M(A)
    - Require the 97.5% upper bound for D_K = Rec_MMK(A) − Rec_mixed-M(A) below zero, as for H1.
  - H5b: Rec_MMK(C) − Rec_MMK(A) lower 97.5% bound >0 and upper FPR difference bound ≤2 pp.
- Cluster the bootstrap by 19 structure groups.
- Only the two linear hypotheses H5a/H5b use 97.5% intervals. Additional conditions under §5 use unadjusted secondary intervals.
- Count MM-K before viewing scores. With fewer than 60 total across LM seeds or fewer than ten represented groups, report descriptive estimates and flag insufficient power.

### A4-5. Outputs

- `reports/A4_orders/labels.csv`
- `results.csv`
- `summary.json`
- Cross-tabulate two-order MM and MM-K classifications.

---

## 5. A1 and A4 registration decisions conditional on A2 and A3

**Principles**
- Record and hash these rules before A2 and A3.
- Use Pythia data for A2/A3. Neither the new OLMo outputs nor the fresh A4 problems inform the choice of analysis scope.
- Apply the A2-3 and A3-2 criteria.

### 5-1. How A3 determines A1 and A4

| A3 decision | Interpretation | A1 registration | A4 registration | Claim scope |
|---|---|---|---|---|
| M1: both gap and composition effect replicate | Lower sensitivity to classifier | Primary linear H4a/H4b and unadjusted secondary MLP | Confirmatory linear H5, descriptive MLP | Both families |
| M2: only composition replicates | Gap limited to linear probes | Register H4a for both, primary linear H4b | Evaluate both on H5a | Limit the gap claim to linear probes |
| M3′: inconclusive composition effect, estimate ≥5 pp | Potentially underpowered pilot | As M1, reassess on 19 OLMo test groups | Confirmatory linear only, descriptive MLP | State that pilot evidence is inconclusive |
| M3: composition fails to replicate, estimate <5 pp | Linear scope | Register both H4a and H4b for both probe families | Confirmatory linear only | Restrict title and abstract to linear probes |
| M4: chance-level performance or training failure | Comparison unavailable | Exclude MLP and document why | Linear only | Report as a limitation |

### 5-2. How A2 determines A1 and A4

| A2 decision | Interpretation | A1 registration | A4 registration | Role of Algorithm 1 |
|---|---|---|---|---|
| G1: better than C and equivalent to B | Explicit selection matches pool-driven sampling | OLMo nested CV with confirmatory H4c (ρ* − C) | Add ρ* | Independently evaluated selection procedure |
| G2: better than C but inferior to B | Selection helps but trails B | Register H4c and describe ρ* − B | Add fixed 0.75 | Emphasize high stable fractions |
| G3: ρ* − C interval includes zero | Insufficient selection evidence | Exploratory only | Add fixed 0.75 only | Limit contribution to composition and high fractions |
| S: spread over at least four grid values across fold/seed combinations | Unstable selection | Include fixed 0.75 even under G1/G2 | Same | Report instability |

- Retain overall M recall for selection and MM recall for sensitivity in A1.

### 5-3. Combining results

- Apply M and G decisions independently.
  - M1 + G1 gives primary linear probes, secondary MLP, registered H4c and ρ* in A4.
- At exact boundaries prefer the conservative option with fewer confirmatory hypotheses.

### 5-4. Operational definitions added on 2026-10-18 before A2/A3

These definitions implement the preceding tables.

- **M decisions (A3 pilot, 95% intervals)**
  - Gap: MLP D_A upper bound <0.
  - Composition: MLP Δ lower bound >0 and upper FPR(C − A) bound ≤2 pp.
  - Apply M4 → M1 → M2 → M3′ → M3 in order.
  - If either composition criterion fails, classify estimates ≥5 pp as M3′ and smaller estimates as M3. Ten pilot groups may yield wide intervals even with a positive effect.
- **M4** applies under either condition below.
  - At least one MLP is missing due to nonfinite scores, nonfinite loss or an exception.
  - Mean tuning AUROC across 15 probes is ≤0.55 in any of five conditions (fixed 2026-10-18). Original label permutations gave 0.487–0.509.
  - Report optional variability from three additional initializations descriptively and exclude it from M4.
- **G decisions (A2, 95% MM recall intervals)**
  - Better than C: lower bound for ρ* − C >0 and FPR upper bound ≤2 pp.
  - Equivalent to B: the entire ρ* − B interval lies strictly within (−5,+5) pp.
  - Inferior to B: upper bound for ρ* − B <−5 pp.
- **Other cases**
  - If the C criteria hold but comparison with B is undecided, e.g. [−8,−3], follow G2. Register H4c, describe the B comparison and add 0.75 to A4. Report equivalence as unconfirmed. This case arose in simulation.
  - A lower bound above +5 pp against B indicates superiority. Follow G1.
  - Failure to clear the C criteria yields G3.
- S requires ≥4 distinct ρ* values among 15 selections (3 LM seeds × 5 outer folds) with modal count ≤7.
- H4c brings the three linear hypotheses to 98.33% by 1 − 0.05/k per model (§7-6, decision 2).
  - As finalized on 2026-10-19, count MLP H4a for M2 and MLP H4a and H4b for M3. Exclude secondary MLP comparisons under M1 and M3′ and report them at unadjusted 95%.
    - M2 and M3 indicate classifier differences in the pilot. The first confirmatory MLP test occurs on OLMo, so include it in the same hypothesis family.
    - OLMo A1 multiplicity and confidence levels:

      | A3 vs A2 | G1/G2 (H4c included) | G3 (H4c excluded) |
      |---|---|---|
      | M1·M3′·M4 | k = 3 → 98.33% | k = 2 → 97.5% |
      | M2 (add MLP H4a) | k = 4 → 98.75% | k = 3 → 98.33% |
      | M3 (add MLP H4a/H4b) | k = 5 → 99% | k = 4 → 98.75% |

    - Larger k widens intervals, especially for the small linear H4a effect. The Pythia D_A estimate was −5.7 pp [−9.5, −1.7] at 97.5%. Accept this cost and report unsupported results.
  - Under S, compare fixed 0.75 with A and C in OLMo at secondary 95%, outside k (2026-10-19).
    - The fixed fraction came from pilot exploration. Registering this condition adds no confirmatory hypothesis.
  - Pythia-410M remains secondary with the same criteria and intervals as OLMo.
  - src/memprobe_journal/decisions.py derives MLP role, k, interval level and extra conditions from the registered inputs. Command-line options cannot override this plan.

---

## 6. A1 model scope

| Option | Models | Estimated extra GPU time | Question | Priority |
|---|---|---|---|---|
| Minimum | Pythia-1.4B + OLMo-2 1B | About two days | Different family | Required |
| Recommended | Add Pythia-410M | About one day of fresh training | Within-family size variation | Recommended |
| Optional | Add TinyLlama-1.1B | About two days | Third family | Limited benefit for cost |

- **Pythia-410M (A1b):**
  - Apply the OLMo procedure and the same search order for r and epoch.
  - Retrain from scratch (decision 1, 2026-10-18).
    - The prior pilot grid for seed 11 used configs/pilot.yaml, pythia-410m__1bf809dbfe, LoRA alpha 16, dropout 0.05 and gradient checkpointing. Exclude it.
    - Use configs/journal_pythia410m.yaml with alpha 32, dropout 0.1, pythia-410m__ca8430380d and revision 9879c9b5f8bea9051dcb0e68dff21493d67e9d4f. Write reports/A1b_pythia410m/.
  - Prior inspection of the 410M pilot limits this comparison to secondary size evidence. Reserve independent H4 replication for OLMo.
  - Apply H4a/H4b criteria descriptively as secondary analyses.
- Restrict A4 to Pythia-1.4B.

---

## Finalized decisions (2026-10-18)

1. Adopt the recommended scope: original Pythia-1.4B, independent OLMo-2-0425-1B and secondary Pythia-410M. Use TinyLlama only for technical failure.
   - Despite its 1B designation, OLMo-2 has approximately 1.5B parameters, close to Pythia-1.4B.
2. Freeze and hash §5 before running A2/A3.
3. Set A2 equivalence to ±5 pp, matching the minimum practical effect.
4. Check MLP eligibility in the registration. Default to exploratory pilot evaluation.
   - On 2026-10-18, the search confirmed exploratory pilot status.
5. A4 uses six orders, 2,000 fresh originals and otherwise the main settings.

---

## 7. Checks and operational definitions (2026-10-18)

### 7-1. Code layout and registration

- The original src/memprobe is frozen against docs/preregistration.json. Use the preserved original for verify_freeze. Any source change affects that check.
- **Journal implementation**
  - src/memprobe_journal/ provides common functions, registration, §5 decisions, MLP fitting, training utilities and output baselines.
  - scripts/journal/ imports original functions without changing them.
- Record registration details in reports/journal_prereg/<experiment>/prereg.json.
  - Preserve the specification snapshot, section hashes, code hashes and decision criteria.
  - Verify sections and code immediately before evaluation. Stop on mismatch.
  - Record hashes in access_log.jsonl at each evaluation.
- Compare individual sections so completing §8 after A2/A3 leaves the earlier registrations valid.
  - A2 covers §§0, A2, 5, 7 and Finalized decisions.
  - A3 covers §§0, A3, 5, 7 and Finalized decisions.
  - A1 covers §§0, A1, 5, 6, 7, 8 and Finalized decisions.
  - A4 covers §§0, A4, 5, 7, 8 and Finalized decisions.

### 7-2. A1 trial checks, repeated formally with a1_tokenizer_check.py

- On 2026-10-18, pin allenai/OLMo-2-0425-1B to a1847dff35000b4271fa70afc5db10fd29fedbdf in configs/journal_olmo2.yaml.
- **Architecture**
  - olmo2 with 16 layers, hidden width 2,048, 16 attention and KV heads and untied embeddings.
  - Block path model.layers and final norm model.norm.
  - Explicitly use architecture: llama because the automatic registry omits olmo2 and the paths match.
- BOS = EOS = <|endoftext|>, add_bos_token=false, separate padding <|pad|>.
  - With leading spaces, 25 names occupy one token. Only “ Mina” takes two.
  - Twenty-three colors occupy one token. Only “ maroon” takes two, compared with six two-token colors for Pythia.
  - The share of rows with at least one multi-token answer ranges from 6.4% to 8.1% by split.
  - Zero within-problem collisions. Use the first-token baseline as for Pythia.
  - Maximum prompt plus answer length is 61 tokens (≤256).
- The data_key e71f84ab1056 matches the main problems, splits and orders.

### 7-3. Implementation checks on simulations and small models before inspecting study results

- **A2**
  - All 15 fold-level choices of C_reg and threshold match direct tune_and_fit and calibrate calls on U′ and V′.
  - Each outer fold has six groups. U′ and V′ each have twelve.
- **A4**
  - Independent MM-K, mixed-M, FPR and two-order MM recall calculations agree for all five conditions.
- **A1**
  - Resumed and continuous training produced bit-identical adapters at epochs 1, 2 and 3 in the small test.
  - First-token and sequence baselines agree within 5×10⁻⁷ for single-token answers.
  - Stored activation audit passed.
  - Require --reopen before reassessing a completed probe family.
- Nondeterministic GPU bf16 kernels may preclude bitwise identity.

### 7-4. Compute estimates

- A3 (2,048→4,096→4,096→1, 1,024 inputs) takes about 22 seconds per fit on an RTX 4060 Laptop GPU. Four settings × 75 fits take about two hours. Three additional initializations on one LM seed add a similar cost. CPU training is slower.
- A2 needs 600 CPU fits (3 × 5 × 10 × 4).
- A4 inference at 12 rows/s takes about 17 minutes per 12,000-row seed and one hour overall.

### 7-5. A1 test access

- The main probe_test route checks only the original Pythia registration. Use a separate OLMo path.
- Run a1_evaluate.py in this order.
  1. Verify the A1 registration.
  2. Fit, calibrate and run tuning-only label controls before test access.
  3. Log each family in reports/A1_olmo/test_access_log.jsonl and assess it once.
- Reuse retained_2026_10_04 decisions with H1→H4a and H2→H4b.

### 7-6. Decisions finalized 2026-10-18

- 1(a). Retrain 410M with matched alpha 32 and dropout 0.1. Exclude the original seed 11 grid. Keep this result secondary.
- 2(a). With H4c use 98.33% for three confirmatory hypotheses. With G3 use 97.5% for two, subject to the §5-4 family size rule.
- 3. Set M4 threshold to 0.55.
- 4. The supplement of [1] confirms 1×10⁻⁵, double hidden width, batch 32, up to 100 epochs, accuracy-based stopping and binary cross-entropy. Disclose our tuning balanced accuracy because the validation split in [1] was unspecified.

#### Original alternatives

1. Choose the Pythia-410M LoRA settings.
   - (a) Match the 1.4B and OLMo settings and retrain, costing roughly one extra GPU day.
   - (b) Reuse the alpha 16, dropout 0.05 grid and disclose differences.
2. Choose confidence levels for G1/G2 with H4c.
   - (a) Bonferroni-adjust all three to 98.33%.
   - (b) Retain 97.5% for H4a/H4b and treat H4c as a separate family at 97.5%.
   - The implementation supports either trial setting via --ci.
3. Confirm the M4 cutoff at 0.55.
4. Check the negative exponent for 1×10⁻⁵ against the original PDF.

### 7-7. Command sequence

```
# 0) Register A2 and A3 including §5.
python -I scripts/journal/preregister.py . --experiment A3
python -I scripts/journal/preregister.py . --experiment A2
# 1) Run A3 and A2.
python -I scripts/journal/a3_mlp.py . [--init-variation]
python -I scripts/journal/a2_nested_cv.py .
# 2) Complete §8, record A1-2 checks and register A1/A4. Blank fields prevent registration.
python -I scripts/journal/a1_tokenizer_check.py . --config configs/journal_olmo2.yaml
python -I scripts/journal/a1_tokenizer_check.py . --config configs/journal_pythia410m.yaml
python -I scripts/journal/a4_make_data.py .
python -I scripts/journal/preregister.py . --experiment A1      # Record §5 MLP role, k and interval level.
python -I scripts/journal/preregister.py . --experiment A4
# 3) A1 on GPU. Substitute configs/journal_olmo2.yaml or configs/journal_pythia410m.yaml for <config>.
# Select r and epoch, fill training.selected_*, train remaining seeds, collect, determine N and evaluate.
python -I scripts/journal/a1_train_select.py . --config <config> --mode select
python -I scripts/journal/a1_train_select.py . --config <config> --mode train-selected
python -I scripts/journal/a1_train_select.py . --config <config> --mode collect
python -I scripts/journal/a1_pool_check.py . --config <config>
python -I scripts/journal/a1_evaluate.py . --config <config> --prepare-only
python -I scripts/journal/a1_evaluate.py . --config <config> --reason "First registered A1 evaluation"
python -I scripts/journal/a2_nested_cv.py . --config <config> --experiment A1    # Registered confidence level
# 4) A4 inference may overlap A1 training. The plan selects additional conditions.
python -I scripts/journal/a4_collect.py .
python -I scripts/journal/a4_evaluate.py . --count-only    # Count MM-K before scoring.
python -I scripts/journal/a4_evaluate.py .
```
- a1_evaluate.py, a4_evaluate.py and a2_nested_cv.py --experiment A1 take their settings from the registration. Reserve --mlp, --ci and --extra for simulations using --no-prereg.

---

## 8. A1 and A4 decisions recorded after A2 and A3 and included in the A1/A4 hashes

- A3 yielded **M1** (2026-10-19, reports/A3_mlp/summary.json, ten pilot groups, 95%).
  - Gap: MLP D_A = −4.10 pp [−6.72, −1.49], upper bound <0.
  - Composition: MLP Δ(C − A) = 34.97 pp [31.06, 38.81], FPR difference = 0.82 pp [0.36, 1.32], upper bound ≤2 pp.
  - All 75 fits succeeded. The lowest condition mean tuning AUROC was 0.717 (A), above 0.55.
- A2 yielded **G1** with neither an unresolved comparison nor S (2026-10-19, reports/A2_nested_cv/summary.json, 30 groups, 95%).
  - ρ* − C: MM recall 6.91 pp [4.37, 9.11], FPR 0.29 pp [−0.13, 0.73].
  - ρ* − B: MM recall −1.12 pp [−3.09, 0.78], strictly within (−5,+5) pp.
  - S absent. Among 15 selections, 0.75 occurred four times, 0.875 nine times and 1.0 twice. Three distinct values and modal count nine.
  - MM recall sensitivity also yielded G1.
- A1: secondary MLP at unadjusted 95%, registered H4c (nested CV, ρ* − C).
  - Confirmatory linear H4a, H4b and H4c give k=3 and 98.33%.
  - Omit fixed 0.75 because S was absent.
  - Apply the same 98.33% level and criteria to secondary Pythia-410M.
- A4: secondary MLP and selected ρ*.
  - Use 95% for both secondary analyses. Only linear H5a/H5b are confirmatory (97.5%).
  - Select ρ* per LM seed by Algorithm 1 on tuning U and calibration V using grid R and overall M recall. Prefer smaller fractions on ties.
  - Omit fixed 0.75 under G1 without S.
- On 2026-10-19 the plan from decisions.plan with M1, G1 and S absent matched preregister.py and the A1/A4 registration records.
- Pythia-410M follows option (a), matched retraining, finalized on 2026-10-18.
