# T3 · Does a better caption improve retrieval?

**Study `5b6af37c64ba` · November 15, 2026 · HPC job 32617**

[Training code](../../backup/ver5-T3/) · [Run index](../README.md#cnn-run-index) · [Caption audit](T3_caption_audit_dee853e178c0/README.md)

We trained **180 CNNs** for 5 participants, 2 regularization settings, 6 supervision conditions and 3 seeds. The 10 participant/setting directories (`T3-subT021` through `T3-subT030`) sit directly under `results/`. They share a concept split and an image gallery. We matched initial weights and batch order across conditions for a given seed.

**Image-only supervision led on validation** under G01 and G04. Replacing BLIP-base with BLIP-2 improved joint mean reciprocal rank (MRR) by 0.0033 and 0.0067, respectively. Neither difference passed the [paired tests](../T5_general/README.md). In the blinded audit, one reviewer judged the main object correct for 86 of 100 BLIP-base captions and 100 of 100 BLIP-2 captions.

## Training targets

| Condition | Supervision for the EEG encoder |
| --- | --- |
| `image_only` | OpenCLIP image vector |
| `caption_only` | OpenCLIP text vector for the BLIP-base caption |
| `caption_only_blip2` | OpenCLIP text vector for the BLIP-2 caption |
| `joint_caption` | Image and BLIP-base caption |
| `joint_caption_blip2` | Image and BLIP-2 caption |
| `joint_class` | Image and class prompt, such as “a photo of a bicycle” |

Each joint condition averages the image and text contrastive losses with weights 0.5 and 0.5. The encoders for images and text stay frozen. All conditions rank the same 200 validation photos. The [study manifest](T3_5b6af37c64ba_t3_manifest.json) specifies the model revisions, optimizer, split and checkpoint rule.

## Paired contrasts

The sign is **first condition minus second condition**. We averaged the three seeds within each participant and then weighted all five participants equally. We report G01 and G04 separately.

| ID | First condition | Second condition | Question |
| --- | --- | --- | --- |
| C1 | `joint_caption_blip2` | `joint_caption` | Does the captioner matter with image supervision? |
| C2 | `caption_only_blip2` | `caption_only` | Does it matter with text alone? |
| C3 | `joint_caption_blip2` | `image_only` | Does adding BLIP-2 help? |
| C4 | `joint_caption_blip2` | `joint_class` | Does a BLIP-2 caption outperform a class prompt? |
| C5 | `joint_caption` | `image_only` | Does adding BLIP-base help? |
| C6 | `joint_class` | `image_only` | Does adding a class prompt help? |

C1 and C2 directly test the captioner change. [T4](../T4_general/README.md) examines retrieval errors. [T5](../T5_general/README.md) quantifies uncertainty. [T6](../T6_general/README.md) replays validation and reports the separate official test for the same 180 checkpoints.

## Data and provenance

| Files | Contents |
| --- | --- |
| [Per seed](T3_5b6af37c64ba_results_per_seed.csv), [per participant](T3_5b6af37c64ba_condition_summary.csv), [overall](T3_5b6af37c64ba_across_subject_summary.csv) | 180 fits, 60 participant/setting/condition means and 12 overall means |
| [Rankings](T3_5b6af37c64ba_condition_rank_by_subject.csv) and [curves](T3_5b6af37c64ba_curve_review.csv) | Within-participant MRR order, selected epochs, final metrics and loss |
| [Paired seeds](T3_5b6af37c64ba_contrast_per_seed.csv), [participant differences](T3_5b6af37c64ba_contrast_by_subject.csv), [overall differences](T3_5b6af37c64ba_contrast_across_subjects.csv) | C1–C6 at each aggregation level |
| [Summary](T3_5b6af37c64ba_t3_summary.json) and [figure](T3_5b6af37c64ba_t3_comparison.png) | Descriptive results at the end of training, before statistical tests |
| [Fairness checks](T3_5b6af37c64ba_fairness_checks.json) and [progress](T3_5b6af37c64ba_progress.json) | Shared inputs and completion checks |
| [Backup manifest](T3_5b6af37c64ba_backup_manifest.json) and [archive](_archive/5b6af37c64ba/) | File hashes, executed source, settings and data sources |

Follow the [training instructions](../../README.md#2-train-the-cnns-from-the-source-data) to regenerate features. The BLIP-2 weights alone take about 16 GB. The bilingual notebook preserves the training code. The original archive records the executed version and its file hash. The [replay checklist](../T6_general/README.md#files-needed-for-replay) describes the outputs you will generate. The repository distributes no model binaries or private archive.

The original backup manifest records the generated caption-audit instructions. The English [audit guide](T3_caption_audit_dee853e178c0/README.md) uses the current script path and has a different checksum. Training, replay and scoring use the underlying data and source files.
