# EEG-to-image retrieval results

[Reproduction guide](../README.md#reproduce-the-results) · [Final report](../Final_Report_ver4.pdf) · [Midterm report](../Midterm_Report.pdf)

**Image-only supervision ranked first by mean reciprocal rank (MRR)** under both regularization settings on validation and the official test. BLIP-2 improved object identification in captions, but the retrieval gain over BLIP-base did not pass both paired tests. The CNN also outperformed the MLP on mean validation MRR in all six conditions.

## Experiments at a glance

The project includes **420 CNN fits** and **102 MLP fits**. T4 and T5 analyze existing predictions. T6 reuses the 180 selected T3 checkpoints.

| Stage | Fits | Design and primary evidence |
| --- | ---: | --- |
| [Pilot](20261113_214630_618350_b0e025419a/) | 12 | Sub-01, 800 concepts and four training targets. Image-only training led. |
| [T1 expansion](T1_general/README.md) | 60 | Five participants, 1,454 concepts and four targets. Image-only validation MRR averaged 0.2658. |
| [T2 search](T2_general/T2_2cd003b6b7db_grid_ranking.csv) | 72 | Six settings on sub-01. G04 led with mean MRR 0.2488 across four conditions. |
| [T2 confirmation](T2_general/T2_confirm_b42f1061a87e_paired_by_subject.csv) | 96 | G04 improved mean MRR by 0.0041 over G01 on sub-02 through sub-05. Three of four participants improved. |
| [T3 controlled comparison](T3_general/README.md) | 180 | Five participants × two settings × six conditions × three seeds. The [caption audit](T3_general/T3_caption_audit_dee853e178c0/README.md) used 100 training photos. |
| [T4 error analysis](T4_general/README.md) | — | Incorrect retrievals often shared color and category with the target. |
| [T5 validation statistics](T5_general/README.md) | — | Under G04, adding BLIP-base captions or class prompts reduced MRR under both corrected tests. |
| [T6 replay and test](T6_general/README.md) | — | The replay reproduced all 180 sets of validation ranks. The official test used a separate gallery. |
| [T9 MLP comparison](#mlp-comparison) | 102 | 12 matches to the T2 search and 90 to T3, all on G01 validation data. |

## Retrieval results

G01 uses dropout 0.25 and weight decay 0.001. G04 uses 0.40 and 0.01. We retained G01 as primary because the G04 gain in T2 varied across participants. Each condition averages seeds 2026–2028 within participants, then averages the five participants equally. Bold values mark the largest means. The [statistical tests](T6_general/README.md#paired-mrr-comparisons) address paired differences.

### T3 validation

Four EEG repetitions per image, 200 held-out concepts. We selected checkpoints using validation Recall@1, breaking ties with MRR.

| Condition | G01 R@1 | G01 R@5 | G01 MRR | G04 R@1 | G04 R@5 | G04 MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Image only | **15.57%** | **37.37%** | **0.2669** | **15.97%** | **38.27%** | **0.2729** |
| Image + BLIP-2 | 14.40% | 35.20% | 0.2518 | 15.07% | 35.87% | 0.2583 |
| Image + BLIP-base | 13.83% | 33.93% | 0.2485 | 14.07% | 35.40% | 0.2516 |
| Image + class prompt | 13.60% | 34.00% | 0.2426 | 13.93% | 34.67% | 0.2477 |
| BLIP-2 only | 8.63% | 24.03% | 0.1773 | 8.67% | 24.33% | 0.1782 |
| BLIP-base only | 8.17% | 23.10% | 0.1707 | 8.13% | 23.70% | 0.1716 |

[Per-seed CSV](T3_general/T3_5b6af37c64ba_results_per_seed.csv) · [Condition means](T3_general/T3_5b6af37c64ba_across_subject_summary.csv) · [Validation intervals](T5_general/T5_1d449bb38bd9_condition_ci.csv)

### T6 official test

Eighty EEG repetitions per image, 200 new concepts. The images and repetition counts differ from validation, so the absolute scores do not measure improvement over time.

| Condition | G01 R@1 | G01 R@5 | G01 MRR | G04 R@1 | G04 R@5 | G04 MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Image only | **25.13%** | **54.03%** | **0.3908** | **23.60%** | **52.70%** | **0.3753** |
| Image + BLIP-2 | 23.10% | 50.33% | 0.3640 | 22.20% | 50.27% | 0.3583 |
| Image + BLIP-base | 22.40% | 49.87% | 0.3583 | 21.73% | 49.90% | 0.3510 |
| Image + class prompt | 21.63% | 49.57% | 0.3532 | 20.77% | 47.83% | 0.3414 |
| BLIP-2 only | 13.23% | 36.63% | 0.2534 | 13.13% | 35.77% | 0.2502 |
| BLIP-base only | 11.60% | 33.40% | 0.2327 | 12.13% | 32.50% | 0.2338 |

[Per-seed CSV](T6_general/official_test_5b6af37c64ba/results_per_seed.csv) · [Condition means](T6_general/official_test_5b6af37c64ba/condition_summary.csv) · [Test intervals](T6_general/T6_official_test_d444e771f2e7_condition_ci.csv)

## MLP comparison

The [T2 subset](T9_general/T2_2cd003b6b7db_G01_8ac976197a54/condition_summary.csv) checked four conditions on sub-01. The [main T9 comparison](T9_general/T3_5b6af37c64ba_G01_612e91180211/paired_per_seed.csv) matched each MLP to its T3 CNN by participant, condition and seed. Both used the same validation images and G01 settings. The CNN had 299,168 parameters and the MLP had 961,536. The comparison is descriptive and covers validation only.

| Condition | CNN MRR | MLP MRR | MLP − CNN |
| --- | ---: | ---: | ---: |
| Image only | 0.2669 | 0.2465 | −0.0204 |
| Image + BLIP-2 | 0.2518 | 0.2365 | −0.0153 |
| Image + BLIP-base | 0.2485 | 0.2366 | −0.0118 |
| Image + class prompt | 0.2426 | 0.2287 | −0.0139 |
| BLIP-2 only | 0.1773 | 0.1696 | −0.0077 |
| BLIP-base only | 0.1707 | 0.1624 | −0.0083 |

[Per-participant differences](T9_general/T3_5b6af37c64ba_G01_612e91180211/paired_by_subject.csv) · [Summary](T9_general/T3_5b6af37c64ba_G01_612e91180211/condition_summary.csv) · [Notebook](../project_ver7-T9.ipynb)

## CNN run index

Each timestamped directory contains one participant and one setting. A `subT` number identifies the directory, independent of the participant number. The links below preserve the original run IDs. Study-level tables live in `T*_general/`.

Each run includes three [retrieval examples](20261115_025746_180564_d49d7877dd/validation_query_005.png) (`validation_query_*.png`) and a [caption audit](20261115_025746_180564_d49d7877dd/caption_audit.png). T3 also includes `caption_audit_blip2.png` and an [unblinded caption comparison](T3_general/T3_caption_audit_dee853e178c0/unblinded/caption_examples.png).

<details>
<summary>All 30 CNN directories and their validation scores</summary>

The image-only MRR column averages the three selected seeds in each directory. Open a directory for its conditions, configuration, learning curves and validation metrics. The pilot and T1 used the baseline hyperparameters before the grid search.

| Run ID | Directory | Participant | Setting | Fits | Image-only MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| T1-subT001 | [20261113_214630_618350_b0e025419a](20261113_214630_618350_b0e025419a/) | sub-01 | Pilot | 12 | 0.2563 |
| T1-subT002 | [20261114_063420_074378_fb9b0d5485](20261114_063420_074378_fb9b0d5485/) | sub-01 | Baseline | 12 | 0.2882 |
| T1-subT003 | [20261114_063938_571686_a2d552e83a](20261114_063938_571686_a2d552e83a/) | sub-02 | Baseline | 12 | 0.2323 |
| T1-subT004 | [20261114_064427_046402_81dfdb7c5c](20261114_064427_046402_81dfdb7c5c/) | sub-03 | Baseline | 12 | 0.2887 |
| T1-subT005 | [20261114_064914_362973_c51edfbc5c](20261114_064914_362973_c51edfbc5c/) | sub-04 | Baseline | 12 | 0.3273 |
| T1-subT006 | [20261114_065343_674892_85a1a7a0ed](20261114_065343_674892_85a1a7a0ed/) | sub-05 | Baseline | 12 | 0.1926 |
| T2-subT007 | [20261114_221826_147401_f898cbdc8e](20261114_221826_147401_f898cbdc8e/) | sub-01 | G01 | 12 | 0.2902 |
| T2-subT008 | [20261114_222251_220337_6b224619bd](20261114_222251_220337_6b224619bd/) | sub-01 | G02 | 12 | 0.2883 |
| T2-subT009 | [20261114_222726_450106_08ff3aa142](20261114_222726_450106_08ff3aa142/) | sub-01 | G03 | 12 | 0.2976 |
| T2-subT010 | [20261114_223156_855303_23e99be161](20261114_223156_855303_23e99be161/) | sub-01 | G04 | 12 | 0.2986 |
| T2-subT011 | [20261114_223623_648179_8799be5c04](20261114_223623_648179_8799be5c04/) | sub-01 | G05 | 12 | 0.3031 |
| T2-subT012 | [20261114_224056_292695_d519460f37](20261114_224056_292695_d519460f37/) | sub-01 | G06 | 12 | 0.3033 |
| T2-subT013 | [20261114_234145_218172_6b92e12e5b](20261114_234145_218172_6b92e12e5b/) | sub-02 | G01 | 12 | 0.2314 |
| T2-subT014 | [20261114_234546_696837_17328fd72f](20261114_234546_696837_17328fd72f/) | sub-02 | G04 | 12 | 0.2426 |
| T2-subT015 | [20261114_235118_319708_8ab91a2b32](20261114_235118_319708_8ab91a2b32/) | sub-03 | G01 | 12 | 0.2877 |
| T2-subT016 | [20261114_235549_333660_a35cde2786](20261114_235549_333660_a35cde2786/) | sub-03 | G04 | 12 | 0.2950 |
| T2-subT017 | [20261115_000119_451736_71931d2ffc](20261115_000119_451736_71931d2ffc/) | sub-04 | G01 | 12 | 0.3322 |
| T2-subT018 | [20261115_000454_452503_58a70d0169](20261115_000454_452503_58a70d0169/) | sub-04 | G04 | 12 | 0.3359 |
| T2-subT019 | [20261115_000954_151561_bef2c56d64](20261115_000954_151561_bef2c56d64/) | sub-05 | G01 | 12 | 0.1926 |
| T2-subT020 | [20261115_001425_501160_7bc57459f4](20261115_001425_501160_7bc57459f4/) | sub-05 | G04 | 12 | 0.1941 |
| T3-subT021 | [20261115_025746_180564_d49d7877dd](20261115_025746_180564_d49d7877dd/) | sub-01 | G01 | 18 | 0.2897 |
| T3-subT022 | [20261115_030346_217587_02ae945f64](20261115_030346_217587_02ae945f64/) | sub-01 | G04 | 18 | 0.2961 |
| T3-subT023 | [20261115_031018_733671_e177c2378e](20261115_031018_733671_e177c2378e/) | sub-02 | G01 | 18 | 0.2307 |
| T3-subT024 | [20261115_031629_878137_4341a4b9ba](20261115_031629_878137_4341a4b9ba/) | sub-02 | G04 | 18 | 0.2420 |
| T3-subT025 | [20261115_032256_322315_9b1d039681](20261115_032256_322315_9b1d039681/) | sub-03 | G01 | 18 | 0.2893 |
| T3-subT026 | [20261115_032823_412799_c44487cd72](20261115_032823_412799_c44487cd72/) | sub-03 | G04 | 18 | 0.2940 |
| T3-subT027 | [20261115_033507_901257_2abb8e89c0](20261115_033507_901257_2abb8e89c0/) | sub-04 | G01 | 18 | 0.3328 |
| T3-subT028 | [20261115_033959_739808_93a24252f7](20261115_033959_739808_93a24252f7/) | sub-04 | G04 | 18 | 0.3365 |
| T3-subT029 | [20261115_034511_694551_0254c9a8d1](20261115_034511_694551_0254c9a8d1/) | sub-05 | G01 | 18 | 0.1922 |
| T3-subT030 | [20261115_035111_360372_9db9b9a017](20261115_035111_360372_9db9b9a017/) | sub-05 | G04 | 18 | 0.1959 |

</details>

## Caption tables

The 40 run-level caption tables had four distinct SHA-256 digests. Each link points to the first copy with that digest. The original manifests retain the per-run paths for provenance. Training regenerates each run's own CSV and cached features.

| Runs | Caption model | Representative CSV |
| --- | --- | --- |
| Pilot, subT001 | BLIP-base | [800 concepts](20261113_214630_618350_b0e025419a/training_captions.csv) |
| T1 and T2, subT002–020 | BLIP-base | [Expanded training set](20261114_063420_074378_fb9b0d5485/training_captions.csv) |
| T3, subT021–030 | BLIP-base | [Controlled comparison](20261115_025746_180564_d49d7877dd/training_captions.csv) |
| T3, subT021–030 | BLIP-2 | [Controlled comparison](20261115_025746_180564_d49d7877dd/training_captions_blip2.csv) |

[Rebuild from source](../README.md#2-train-the-cnns-from-the-source-data) to generate weights, scalers, predictions and caches locally. The [replay checklist](T6_general/README.md#files-needed-for-replay) lists the expected files.
