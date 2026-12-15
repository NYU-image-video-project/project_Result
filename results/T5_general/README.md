# T5 · Paired validation statistics

**Analysis `1d449bb38bd9` · November 15, 2026**

[Study and contrast definitions](../T3_general/README.md#paired-contrasts) · [Statistical code](../../tools/t5_statistics.py) · [Official test](../T6_general/README.md)

On the T3 validation gallery, **two MRR contrasts passed both corrected tests**. Under G04, adding a BLIP-base caption or a class prompt reduced mean reciprocal rank relative to image-only training. Under G01, the estimates pointed in the same direction but did not meet the joint criterion.

## Recompute the validation statistics

The calculation uses the 180 sets of validation predictions saved by [T3 training](../../README.md#2-train-the-cnns-from-the-source-data). Run these commands from the checkout root after training, with NumPy, pandas and Matplotlib installed. Keep the timestamped run directories in place.

```bash
export WORK_DIR="$HOME/eeg-reproduction"
STUDY=$(python tools/reproduce.py id --work-dir "$WORK_DIR")
python tools/t5_statistics.py --study "$STUDY" --results-dir "$WORK_DIR/results"
```

The script recomputes Recall@1, Recall@5 and MRR from the new ranks and checks 540 values against that run's per-seed CSV. It writes tables and a forest plot under `$WORK_DIR/results/T5_general/`. The original estimates below describe the published study.

## Statistical method

- **Unit of analysis.** Average the three seeds for each participant, query, setting and condition. Seeds are repeated training runs, so they do not increase the participant count.
- **Crossed bootstrap.** Resample participants and queries independently with replacement 10,000 times, using seed 2026. Use the same sampled queries across participants, settings and conditions to preserve pairing. Report percentile 95% intervals and two-sided p-values.
- **Participant checks.** Compute a paired t test and interval across five participants (4 degrees of freedom), an exact two-sided sign-flip test and within-participant query intervals. With five participants, the smallest two-sided sign-flip p-value is 2/32 = 0.0625.
- **Decision rule.** Apply Holm correction to C1–C6 within each setting and metric, separately for the bootstrap and t tests. A difference is **robust** only when both adjusted p-values are below 0.05. The conservative interval spans the lower and upper extremes of the two unadjusted intervals.

Both sources of variation matter. Across the MRR contrasts, queries accounted for about 34–51% of variance and participants for 11–42%. With only five people, either interval can underestimate uncertainty. See the [variance breakdown](T5_1d449bb38bd9_variance_sources.csv).

## Validation MRR

Differences follow the [C1–C6 definitions](../T3_general/README.md#paired-contrasts). Positive values favor the first condition. Both p-value columns show Holm-adjusted values. The last count column gives the numbers of participants with positive and negative differences.

| Contrast | Grid | ΔMRR | 95% interval | p (boot) | p (t) | Signs (+ / −) | Robust |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 Image + BLIP-2 − Image + BLIP-base | G01 | +0.0033 | [−0.0085, +0.0150] | 0.814 | 0.339 | 4 / 1 | No |
| C1 Image + BLIP-2 − Image + BLIP-base | G04 | +0.0067 | [−0.0068, +0.0195] | 0.595 | 0.198 | 4 / 1 | No |
| C2 BLIP-2 only − BLIP-base only | G01 | +0.0066 | [−0.0094, +0.0233] | 0.814 | 0.339 | 4 / 1 | No |
| C2 BLIP-2 only − BLIP-base only | G04 | +0.0066 | [−0.0085, +0.0220] | 0.595 | 0.198 | 5 / 0 | No |
| C3 Image + BLIP-2 − Image only | G01 | −0.0152 | [−0.0309, −0.0001] | 0.198 | 0.133 | 0 / 5 | No |
| C3 Image + BLIP-2 − Image only | G04 | −0.0146 | [−0.0306, +0.0005] | 0.234 | 0.097 | 0 / 5 | No |
| C4 Image + BLIP-2 − Image + class prompt | G01 | +0.0092 | [−0.0039, +0.0228] | 0.468 | 0.088 | 5 / 0 | No |
| C4 Image + BLIP-2 − Image + class prompt | G04 | +0.0106 | [−0.0017, +0.0238] | 0.277 | 0.045 | 5 / 0 | No |
| C5 Image + BLIP-base − Image only | G01 | −0.0185 | [−0.0331, −0.0041] | 0.074 | 0.040 | 0 / 5 | No |
| C5 Image + BLIP-base − Image only | G04 | −0.0213 | [−0.0361, −0.0060] | 0.043 | 0.035 | 0 / 5 | **Yes** |
| C6 Image + class prompt − Image only | G01 | −0.0243 | [−0.0416, −0.0094] | 0.011 | 0.054 | 0 / 5 | No |
| C6 Image + class prompt − Image only | G04 | −0.0252 | [−0.0400, −0.0116] | 0.005 | 0.016 | 0 / 5 | **Yes** |

**Caption quality.** C1 and C2 had small positive estimates with intervals spanning zero. With image supervision, BLIP-2 recovered an estimated 18% of the BLIP-base gap to image-only training in G01 (95% interval −83% to 95%) and 31% in G04 (−52% to 102%). The uncertainty leaves the effect of caption quality unresolved. C3 was negative for all five participants, and C4 favored captions over class prompts, but neither passed both corrected tests.

**Regularization.** Averaged over six conditions, G04 minus G01 was +0.0037 [−0.0016, 0.0089] across all five participants and +0.0029 [−0.0029, 0.0086] excluding the search participant. Neither passed both tests. These estimates come from the six-condition T3 experiment. The four-condition [T2 confirmation](../T2_general/T2_confirm_b42f1061a87e_paired_by_subject.csv) had its own estimate of +0.0041. We retained G01 as primary and G04 as a sensitivity check.

**Recall.** No Recall@1 comparison passed both tests. For Recall@5, G01 C6 and G04 C5 and C6 passed. With 5 participants and 200 queries, the study has limited sensitivity to differences near 0.01 MRR. Consistent direction alone cannot establish a reliable effect.

## Output files

| Files | Contents |
| --- | --- |
| [Condition intervals](T5_1d449bb38bd9_condition_ci.csv) | All conditions, settings and metrics with crossed bootstrap intervals |
| [Paired tests](T5_1d449bb38bd9_contrast_tests.csv) and [participant estimates](T5_1d449bb38bd9_contrast_by_subject.csv) | Per-contrast intervals, adjusted p-values, decision flags and within-participant MRR intervals |
| [Regularization](T5_1d449bb38bd9_regularization_tests.csv) and [gap recovered](T5_1d449bb38bd9_gap_recovered.csv) | G04 minus G01 for both cohorts and the fraction of the image-only gap recovered by BLIP-2 |
| [Summary](T5_1d449bb38bd9_summary.json) and [forest plot](T5_1d449bb38bd9_forest.png) | Analysis settings and estimates. Red marks contrasts that passed both tests. |

[T6](../T6_general/README.md) uses the same statistical method on the validation replay and official test, with a separate input directory and output prefix for each.
