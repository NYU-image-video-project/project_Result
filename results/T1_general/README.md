# T1 · Expanding the training set

**Study `b6e64751935d` · November 14, 2026** · [Run index](../README.md#cnn-run-index) · [Training code](../../backup/ver2-T1/)

We expanded training from 800 to 1,454 concepts and from one to five participants. Each participant had a separate CNN. Four supervision conditions and three seeds produced **60 fits** in `T1-subT002` through `T1-subT006`. The earlier [pilot](../20261113_214630_618350_b0e025419a/) is `T1-subT001`. The filename `T001` refers to that pilot.

The image-only CNN ranked first by mean validation MRR for all five participants. Averaging seeds within each participant and then weighting participants equally gave **15.47% Recall@1, 36.67% Recall@5 and 0.2658 MRR**. The pilot and expansion used different software environments and implementations, so the sub-01 comparison cannot isolate the effect of training-set size.

## Read the results

| File | What it contains |
| --- | --- |
| [Per-seed results](T1_b6e64751935d_results_per_seed.csv) | 60 selected checkpoints and their validation metrics |
| [Participant summary](T1_b6e64751935d_subject_summary.csv) | 5 participants × 4 conditions, each averaged over 3 seeds |
| [Across-participant summary](T1_b6e64751935d_across_subject_summary.csv) | Mean, standard deviation and participant count for each condition |
| [Curve review](T1_b6e64751935d_curve_review.csv) | Selected epoch, final validation metrics and training loss |
| [Sub-01 versus the pilot](T1_b6e64751935d_sub01_vs_T001.csv) | Matched conditions for the two training-set sizes |
| [Progress](T1_b6e64751935d_progress.json) | Completion state |
| [Backup manifest](T1_b6e64751935d_backup_manifest.json) | Original server file inventory with sizes and SHA-256 hashes |
| [Export details](EXPORT_INFO.json) and [layout map](LOCAL_LAYOUT.json) | Exclusions, path changes and verification results |
| [Execution archive](_archive/b6e64751935d/) | Executed cells, settings, data sources and file hashes |

## Read the original manifest

The export moved 28 files into this study folder. The original manifest still uses paths relative to `results/`. Resolve them as follows.

| Original path | Current path under `results/` |
| --- | --- |
| `T1_b6e64751935d_*` | `T1_general/T1_b6e64751935d_*` |
| `_archive/b6e64751935d/…` | `T1_general/_archive/b6e64751935d/…` |
| Timestamped participant directories | Unchanged |

The original export retained 271 files and excluded 60 best checkpoints and 15 initial states. The local research copy now includes all 15 initial states, restored from byte-identical files verified against the original SHA-256 records. The 60 trained checkpoints remain unavailable. The original `complete` status describes the server backup before export. You can recompute the tables from the CSVs. Exact inference with the original T1 models requires the missing weights.

For a local restoration, copy the contents of the study's `data/` and `cache/` directories into the corresponding workspace directories if available. Git excludes arrays, caches and checkpoints. The [executed notebook](_archive/b6e64751935d/source/project_ver2-T1.ipynb) documents the historical layout. The [bilingual version](../../backup/ver2-T1/public/project_ver2-T1.ipynb) writes study summaries directly to `results/T1_general/`.
