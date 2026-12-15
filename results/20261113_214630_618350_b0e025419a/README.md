# Run 20261113_214630 (first full development run)

- HPC job 31468, NVIDIA A100, 2026-11-13
- sub-01; 800 training concepts / 200 validation concepts; 4 conditions × 3 seeds (2026–2028)
- Encoder: NICE-style CNN; captioner: BLIP-base; official test set **not used** (`--final-test` off)
- Recreate the pilot with the [original notebook](../../backup/ver1-T1/project_ver1.ipynb). It downloads the data and builds the model and image features locally.

## Validation (mean of 3 seeds)

| Condition | R@1 | R@5 | MRR |
|---|---|---|---|
| image_only | 0.157 | 0.352 | 0.256 |
| joint_class | 0.135 | 0.315 | 0.234 |
| joint_caption | 0.125 | 0.305 | 0.227 |
| caption_only | 0.065 | 0.182 | 0.142 |
| chance | 0.005 | 0.025 | — |

Per-run numbers: `validation_results.csv`. Curves: `training_validation_curves.png`.
View the [caption audit](caption_audit.png) and retrieval examples for queries [005](validation_query_005.png), [035](validation_query_035.png) and [168](validation_query_168.png).
