# Extended ρ sweep (exploratory analysis, no GPU required)

The objectives are to trace MM recall over a wider range of retained fractions ρ, distinguish the effects of the retained fraction and sampling procedure on B’s advantage over C, and run Algorithm 1 to select ρ on validation data.

The analysis builds on the formulation of training-pair composition in terms of ρ and on Algorithm 1.

---

## 0. Rules

- **Do not access the test split.** It was already opened once per family. Evaluate exclusively on the **pilot split**.
- Mark all results, figures, and manuscript statements **“exploratory.”** The pilot split informed N and interval width estimates, so this is not an independent replication.
- Record specification and code hashes before running, as in the original preregistration. Log these hashes during pilot evaluation.
- Use final-layer activations (2,048 dimensions) and behavioral labels for LM seeds 11, 23, and 47 in `artifacts/activations/pythia-1-4b__58c11a73c6/`.
- **Settings fixed as in the main experiment**
  - N = 512 pairs
  - L2-regularized logistic regression, L-BFGS, tol 1e−6, max_iter 5000
  - Compute standardization statistics only on selected training inputs.
  - Select C_reg ∈ {0.01, 0.1, 1, 10} by tuning AUROC, breaking ties toward smaller values.
  - Use the lowest threshold with FPR ≤ 5% on G and O calibration inputs.
- Use sampling seeds 101, 202, 303, 404, and 505.
- Exclude training pairs containing O. Sample without replacement. If any pair type is insufficient, stop and log that ρ. Do not resample.

---

## E1. Extended ρ sweep (controlled retained fraction)

- **ρ grid** {0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.82, 0.875, 1.0}
  - Use n = round(ρ·512/2) pairs each of MM and GG, and 512 − 2n switch pairs.
  - Thus n = 0, 32, 64, 96, 128, 160, 192, 210, 224, 256.
  - Nominal 0.82 gives actual ρ = 0.8203 to match B’s mean realized fraction (82.0%).
- **Scale** 3 LM seeds × 5 sampling seeds × 10 ρ values = 150 probes, requiring a few CPU minutes.
- First report pool counts of MM, GG, and switch pairs and feasibility for each ρ by seed.
  - ρ = 1.0 requires 256 pairs each of MM and GG.
  - ρ = 0 requires 512 switch pairs.
- **Pilot metrics**
  - MM recall (Eq. 2)
  - Switch M recall (Eq. 3)
  - FPR (Eq. 4)
  - AUROC (M vs. G+O)
  - Proportion of MM pairs with both inputs detected
- Evaluate B (original random balanced sampling) on the pilot split with the same pipeline. Reuse existing pilot results after verifying identical settings.

## E2. Controlled ρ = 0.82 versus B

- Compute MM recall (controlled ρ = 0.82) − MM recall (B) and the corresponding FPR difference.
- Pair observations by seed combination.
- If the interval is narrow and includes zero, interpret B’s advantage as attributable to the retained fraction. A clear difference suggests an effect of the sampling procedure (B samples k at random).

## E3. Algorithm 1 (ρ selection)

For each LM seed, proceed as follows.
1. For each ρ in E1 and each sampling seed k, use threshold t from calibration to measure recall r_k(ρ) on **all M inputs in the union of the tuning and calibration splits**, including MM and switch pairs. Only G and O calibration inputs set the threshold, allowing M inputs to estimate recall. Selecting solely by MM recall could favor ρ = 1.0, which uses no switch pairs (revised 2026-10-13). Report MM recall separately.
2. Compute r̄(ρ) over the five sampling seeds.
3. Select ρ* = argmax r̄(ρ), breaking ties toward smaller ρ.
4. Evaluate the five probes trained at ρ* on the pilot split and report differences from A (ρ = 0) and C (ρ = 0.5).

Also report the following.
- ρ* by seed
- Number of MM pairs used for selection by seed, separately for tuning and calibration
- The full r̄(ρ) curve to assess whether the optimum is sharp or flat
- Optionally, resample structure families from the union of tuning and calibration splits 200 times, select ρ* again, and examine its distribution for stability.

## E4. Equation (8) diagnostic for MM vs. GG discrimination using the common level

Compute the pairwise common level s = (z0 + z1)/2 from each probe’s pilot scores. Report AUROC for distinguishing MM from GG by s at each ρ (pipeline metric `retained_pair_auroc`).

The original specification used E_MM[s] − E_GG[s]. Because C_reg and standardization differ among detectors, their score scales differ. We switched to scale-invariant AUROC on 2026-10-13. Equation (8) predicts that this AUROC increases with ρ.

Test values were computed during the single test access in the main experiment (G8 bootstrap.csv). Cite A = 0.677 and C = 0.869 as secondary results without reopening the test split.

---

## Uncertainty

- Use 5,000 paired cluster bootstrap replicates over the 10 pilot structure families. Apply the same resampled clusters to all conditions, seeds, and draws.
- Use **95% intervals** for this exploratory analysis. With only 10 families, intervals may be wide.
- Average over sampling seeds and then equally over LM seeds, as in the main experiment.

## Outputs

1. `reports/exploratory_rho_sweep/rho_sweep.csv`
   - Columns include lm_seed, sample_seed, rho_nominal, rho_actual, n_MM, n_GG, n_S, C_reg, threshold, mm_recall, sw_recall, fpr, auroc, mm_both_rate, mean_s_MM, mean_s_GG, mean_gap_S
2. `summary.json`
   - Point estimates and 95% intervals by ρ
   - E2 differences
   - E3 values of ρ* by seed, r̄(ρ) curves, pilot performance at ρ*, differences from A and C, and intervals
3. Figure `fig2_rho_sweep.png`
   - Plot retained fraction ρ (%) on the x-axis.
   - (a) MM recall and switch M recall. Mark B with an open diamond at 82% and each seed’s ρ* with a vertical dotted line.
   - (b) FPR with a 5% reference line.
   - Include “pilot split, exploratory” in the title or legend.
   - Place panel labels (a) and (b) inside the figure as in Fig. 1.
4. Log specification and code hashes, run time, and number of pilot evaluations.

## Implementation and revision history (finalized before execution on 2026-10-13)

- **Reuse existing detectors.** For ρ = 0, 0.125, 0.25, 0.5 and condition B, load the frozen main-experiment detectors from `runs/confirmatory_v1/…/activation/<condition>/` and evaluate only on the pilot split. Keep selected samples, C_reg, and thresholds unchanged without retraining. For other ρ values, train using the same functions (sampling without replacement in `select`, `tune_and_fit`, and `calibrate`). Set the sampling seed with `derive_seed("selection", lm_seed, sample_seed, "rho_<ρ>")`.
- **Change 1.** Algorithm 1 now selects by all-M recall on the union of tuning and calibration splits instead of MM recall alone.
- **Change 2.** Use `retained_pair_auroc` in E4 in place of the difference in score levels.
- **Change 3.** Generate `fig2_rho_sweep.png` for the record.
- All three changes preceded inspection of the results. Record this specification’s SHA-256 digest in the run log.
