# T6 · Validation replay and official test

**Study `5b6af37c64ba` · December 7, 2026 (New York)**

[Evaluation code](../../tools/run_t6.py) · [Statistics](../../tools/t5_statistics.py) · [T3 training records](../T3_general/README.md) · [Final report](../../Final_Report_ver5.pdf)

We fixed the protocol before opening the official test. The evaluation reused the 180 CNN checkpoints selected on validation. It involved no further training or checkpoint selection. G01 was the primary setting and G04 the sensitivity check. The MLP study used validation data only.

## Validation replay

[Job 64681](validation_replay_20261208_020602_185739/evaluation_manifest.json) reproduced Recall@1, Recall@5 and MRR for **180 of 180** models. The per-query ranks matched and the maximum absolute score difference was zero. The replay used the same A100-SXM4-40GB, BF16 and PyTorch 2.7.1+cu118 environment as T3. The official job repeated the replay check before testing.

The [replay statistics](T6_validation_replay_d98a5e6373a0_summary.json) reproduced the original [T5 validation analysis](../T5_general/README.md) for MRR. Some recall bootstrap p-values differed by at most 0.007 across environments because of numerical ties near zero. All decisions under the two-test rule agreed.

[Validation per seed](validation_replay_20261208_020602_185739/results_per_seed.csv) · [Validation means](validation_replay_20261208_020602_185739/condition_summary.csv) · [Replay contrasts](T6_validation_replay_d98a5e6373a0_contrast_tests.csv)

## Official test

[Job 64799](official_test_5b6af37c64ba/evaluation_manifest.json) evaluated the fixed models once on 200 new concepts. We averaged 80 EEG repetitions per test photo, compared with 4 per validation photo. The two galleries differ in both stimuli and signal averaging. Compare conditions within a split. Random ranking gives 0.5% Recall@1 and 2.5% Recall@5.

Each row gives the mean across five participants after averaging three seeds within each participant. Brackets show 95% crossed bootstrap intervals for MRR.

| Condition | G01 R@1 | G01 R@5 | G01 MRR | G04 R@1 | G04 R@5 | G04 MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Image only | **25.13%** | **54.03%** | **0.391** [0.339, 0.444] | **23.60%** | **52.70%** | **0.375** [0.322, 0.430] |
| Image + BLIP-2 | 23.10% | 50.33% | 0.364 [0.313, 0.417] | 22.20% | 50.27% | 0.358 [0.309, 0.410] |
| Image + BLIP-base | 22.40% | 49.87% | 0.358 [0.305, 0.412] | 21.73% | 49.90% | 0.351 [0.299, 0.404] |
| Image + class prompt | 21.63% | 49.57% | 0.353 [0.300, 0.409] | 20.77% | 47.83% | 0.341 [0.291, 0.395] |
| BLIP-2 only | 13.23% | 36.63% | 0.253 [0.215, 0.294] | 13.13% | 35.77% | 0.250 [0.207, 0.295] |
| BLIP-base only | 11.60% | 33.40% | 0.233 [0.187, 0.283] | 12.13% | 32.50% | 0.234 [0.191, 0.279] |

[Per-seed results](official_test_5b6af37c64ba/results_per_seed.csv) · [Condition means](official_test_5b6af37c64ba/condition_summary.csv) · [Intervals for all metrics](T6_official_test_d444e771f2e7_condition_ci.csv)

### Paired MRR comparisons

The [six planned contrasts](../T3_general/README.md#paired-contrasts) and [statistical procedure](../T5_general/README.md#statistical-method) stayed fixed. We used 10,000 crossed bootstrap resamples with seed 2026, a paired participant-level t test and an exact sign-flip check. We applied Holm correction within each setting and metric. Both adjusted p-values had to be below 0.05. The signs count participants with positive and negative differences. The interval spans the two unadjusted 95% intervals.

| Contrast | Grid | ΔMRR | 95% interval | p (boot) | p (t) | Signs (+ / −) | Robust |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 Image + BLIP-2 − Image + BLIP-base | G01 | +0.0056 | [−0.0055, +0.0176] | 0.525 | 0.262 | 4 / 1 | No |
| C1 Image + BLIP-2 − Image + BLIP-base | G04 | +0.0072 | [−0.0041, +0.0194] | 0.206 | 0.038 | 5 / 0 | No |
| C2 BLIP-2 only − BLIP-base only | G01 | +0.0206 | [−0.0077, +0.0490] | 0.230 | 0.262 | 4 / 1 | No |
| C2 BLIP-2 only − BLIP-base only | G04 | +0.0164 | [−0.0001, +0.0330] | 0.115 | 0.009 | 5 / 0 | No |
| C3 Image + BLIP-2 − Image only | G01 | −0.0269 | [−0.0438, −0.0105] | 0.006 | 0.030 | 0 / 5 | **Yes** |
| C3 Image + BLIP-2 − Image only | G04 | −0.0171 | [−0.0323, −0.0012] | 0.115 | 0.038 | 0 / 5 | No |
| C4 Image + BLIP-2 − Image + class prompt | G01 | +0.0107 | [−0.0098, +0.0312] | 0.525 | 0.262 | 4 / 1 | No |
| C4 Image + BLIP-2 − Image + class prompt | G04 | +0.0168 | [+0.0032, +0.0304] | 0.072 | 0.035 | 5 / 0 | No |
| C5 Image + BLIP-base − Image only | G01 | −0.0325 | [−0.0525, −0.0142] | 0.004 | 0.030 | 0 / 5 | **Yes** |
| C5 Image + BLIP-base − Image only | G04 | −0.0243 | [−0.0396, −0.0089] | 0.019 | 0.009 | 0 / 5 | **Yes** |
| C6 Image + class prompt − Image only | G01 | −0.0376 | [−0.0696, −0.0056] | 0.004 | 0.124 | 0 / 5 | No |
| C6 Image + class prompt − Image only | G04 | −0.0339 | [−0.0511, −0.0168] | 0.002 | 0.009 | 0 / 5 | **Yes** |

**Image and text supervision.** Under G01, joint training with BLIP-2 (C3) or BLIP-base (C5) reduced MRR relative to image-only training under both tests. Under G04, BLIP-base (C5) and class prompts (C6) met that criterion. No Recall@1 contrast passed. G01 C3 and G04 C6 passed for Recall@5.

**Caption quality.** Switching from BLIP-base to BLIP-2 in joint training (C1) recovered an estimated 17% of the gap to image-only training under G01 [−26%, 51%] and 30% under G04 [−24%, 90%]. Both intervals include zero. Under G04, all five participants favored BLIP-2 in C2 and C4, but neither contrast passed both tests.

**Regularization.** Averaged over six conditions, G04 minus G01 was −0.0071 [−0.0132, −0.0010] across all five participants (bootstrap p = 0.010, paired t p = 0.032). Excluding sub-01, the search participant, gave −0.0070 [−0.0160, 0.0020] with t p = 0.091. These comparisons did not receive a multiplicity correction. The direction reversed relative to validation, where the mean difference was +0.0037.

[All paired tests](T6_official_test_d444e771f2e7_contrast_tests.csv) · [Participant estimates](T6_official_test_d444e771f2e7_contrast_by_subject.csv) · [Gap recovered](T6_official_test_d444e771f2e7_gap_recovered.csv) · [Regularization](T6_official_test_d444e771f2e7_regularization_tests.csv) · [Variance](T6_official_test_d444e771f2e7_variance_sources.csv) · [Forest plot](T6_official_test_d444e771f2e7_forest.png)

## Files needed for replay

The [T3 backup manifest](../T3_general/T3_5b6af37c64ba_backup_manifest.json) records the original file names and SHA-256 digests. Keep the original ten run directories. The repository includes metadata, source snapshots, CSVs and statistical figures. [Training T3](../../README.md#2-train-the-cnns-from-the-source-data) regenerates the first three sets of inputs for your study. T6 produces the last set.

| Purpose | Files and location relative to `results/` |
| --- | --- |
| Validation inference | 180 `*_best.pt` checkpoints and 10 `eeg_scaler.npz` files in the original T3 run directories |
| EEG and gallery features | 5 `eeg_average_*.npz` files and 1 `clip_images_*.npz` file in `T3_general/_archive/5b6af37c64ba/cache/` or the workspace cache |
| Exact comparison to T3 | 180 `*_validation_predictions.npz` files in the T3 run directories. Optional for metric replay, required to verify every saved rank. |
| Recompute T6 statistics | 180 per-query NPZ files per evaluation in `predictions/<run_directory>/`, as listed in that evaluation's `results_per_seed.csv` |

Follow the [reproduction steps](../../README.md#3-regenerate-intermediate-results) to check your own study and replay validation. The original evaluation is complete. Its metrics and statistical summaries are available here. Original model binaries and query files are outside the public repository.

## Recompute the statistics

After a successful validation replay, analyze your generated ranks. Use one replay directory per invocation. If you made several, replace the wildcard with a specific directory.

```bash
export WORK_DIR="$HOME/eeg-reproduction"
STUDY=$(python tools/reproduce.py id --work-dir "$WORK_DIR")
python tools/t5_statistics.py --study "$STUDY" --results-dir "$WORK_DIR/results" \
  --t6-eval-dir "$WORK_DIR"/results/T6_general/validation_replay_*
```

**Optional independent test.** Only after fixing your study settings, use the following commands once in your own workspace. The runner verifies the five subject ZIPs in `$WORK_DIR/data/`, repeats validation and requires agreement before test inference. It refuses to overwrite an existing test directory. These outputs belong to the new study.

```bash
python tools/reproduce.py t6 --work-dir "$WORK_DIR" --study "$STUDY" --official-test
python tools/t5_statistics.py --study "$STUDY" --results-dir "$WORK_DIR/results" \
  --t6-eval-dir "$WORK_DIR/results/T6_general/official_test_$STUDY"
```

Each analysis verifies 540 model-level metrics before computing paired statistics. New files appear under `$WORK_DIR/results/T6_general/`. The hashes below identify the code and inputs of the original study.

### Recorded SHA-256 values

| Input | Digest at evaluation |
| --- | --- |
| `tools/run_t6.py` | `32248aff04544be417d6290e94b39b08603e08cd5d5bccee1a1e48efaecd00b1` |
| `tools/t5_statistics.py` with T6 support | `0c372c867c88b6b6665ab3e2356938ccd9546b46d0c59a03725acf692463d635` |
| T3 backup manifest | `51481aed6b4913e6087305a93f43f75165fefb4a768d8b9dbd975601ff74984e` |
