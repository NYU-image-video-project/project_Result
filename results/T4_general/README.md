# T4 · What do retrieval errors have in common?

**Validation only · Analysis `9d86f64671b4` · November 15, 2026**

[T3 study](../T3_general/README.md) · [Analysis script](../../tools/t4_error_analysis.py) · [Statistical methods](../T5_general/README.md)

When a model ranked the wrong photograph first, the chosen image tended to share the target's colors and object category. Both features also predicted the scores of incorrect candidates after accounting for OpenCLIP similarity. We found no reliable difference in these correlations between joint and image-only supervision.

## Inputs and reproduction

We used 180 sets of per-query predictions from T3 study `5b6af37c64ba`, the 200 validation photos and their frozen OpenCLIP vectors. This analysis requires no training or GPU.

First [train T3 from the public data](../../README.md#2-train-the-cnns-from-the-source-data). In that environment, export the validation photos and frozen vectors from the same workspace as the trained models. Run from the checkout root. Keep the ZIP and extracted photos local.

```bash
export WORK_DIR="$HOME/eeg-reproduction"
export ANALYSIS_RESULTS="$WORK_DIR/results"
STUDY=$(python tools/reproduce.py id --work-dir "$WORK_DIR")
python tools/t4_export_inputs.py --work-dir "$WORK_DIR" --study "$STUDY" \
  --out "$WORK_DIR/t4_inputs.zip"
python -m zipfile -e "$WORK_DIR/t4_inputs.zip" "$WORK_DIR/t4-inputs"
python tools/t4_error_analysis.py --study "$STUDY" --results-dir "$ANALYSIS_RESULTS" \
  --inputs "$WORK_DIR/t4-inputs" --things-meta "$WORK_DIR/things-meta"
```

The script checks image hashes and confirms that the concepts and query indices match the T3 validation split. It downloads missing [THINGS metadata](https://osf.io/jum2f/) into `--things-meta`. The code pins SHA-256 values for `concepts-metadata_things.tsv` and `category27_manual.tsv`. It also reads `category53_wide-format.tsv`. The output directory is `$ANALYSIS_RESULTS/T4_general/`.

## What we measured

| Feature in the CSVs | Similarity measure |
| --- | --- |
| `colour` | Intersection of 18 × 3 × 3 hue, saturation and value histograms |
| `shape` | Cosine similarity of histograms of oriented gradients with 16-pixel cells |
| `layout` | Correlation of 32 × 32 grayscale thumbnails |
| `border` | Negative distance between mean border colors, an exploratory background measure |
| `clip` | Cosine similarity of frozen OpenCLIP image vectors |
| `cat27` and `cat53` | Whether two objects share a label in the 27- or 53-category THINGS taxonomy |

The two taxonomies covered 139 and 154 of the 200 concepts, respectively. We excluded unlabeled pairs from the relevant category analysis. Color similarity had little correlation with OpenCLIP (−0.003) or the 27-category measure (0.038). See the [feature correlation matrix](T4_9d86f64671b4_feature_intercorrelation.csv).

1. **Top-ranked errors (A).** For each miss, subtract the mean similarity to all eligible wrong images from the similarity to the first-ranked image. Divide by the feature's pairwise standard deviation.
2. **Candidate scores (B).** For each query, compute the Spearman correlation between the model scores and feature similarities across the 199 incorrect candidates with available data. Compare each training condition with image-only supervision.
3. **Partial regression (C).** For each eligible query, regress standardized model scores on OpenCLIP, color, shape, border and `cat27` similarities. This estimates the association with each feature while holding the other four fixed.

We averaged seeds within participants. A result marked **bold** passed both the crossed participant-by-query bootstrap (10,000 resamples) and the participant-level t test after Holm correction. Columns A and B give 95% bootstrap intervals. Column C uses the wider envelope of the bootstrap and t intervals.

## Image-only validation results, G04

| Feature | A. Excess similarity (SD) | B. Score correlation | C. Standardized coefficient |
| --- | ---: | ---: | ---: |
| Color | **0.32 [0.23, 0.42]** | **0.083 [0.064, 0.101]** | **0.064 [0.047, 0.081]** |
| Shape | 0.10 [0.02, 0.18] | **0.047 [0.015, 0.079]** | **0.042 [0.008, 0.074]** |
| Layout | 0.04 [−0.05, 0.13] | 0.009 [−0.001, 0.019] | Outside the regression |
| Border | 0.08 [−0.0002, 0.16] | **0.037 [0.024, 0.050]** | 0.010 [−0.004, 0.024] |
| OpenCLIP | **0.61 [0.50, 0.72]** | **0.252 [0.223, 0.281]** | **0.233 [0.196, 0.270]** |
| 27 categories | **0.68 [0.47, 0.88]** | **0.173 [0.140, 0.205]** | **0.078 [0.052, 0.103]** |
| 53 categories | **0.64 [0.43, 0.84]** | **0.157 [0.128, 0.187]** | Outside the regression |

[Top-ranked errors](T4_9d86f64671b4_rank1_error_similarity.csv) · [Score correlations](T4_9d86f64671b4_score_feature_correlation.csv) · [Regression](T4_9d86f64671b4_partial_regression.csv) · [G01 figure](T4_9d86f64671b4_features_G01.png) · [G04 figure](T4_9d86f64671b4_features_G04.png)

**Training conditions.** For both regularization settings, the absolute differences in B between the three joint conditions and image-only supervision were below 0.01. None passed both tests. This leaves open the possibility of small changes. Both caption-only models showed weaker correlations with OpenCLIP similarity. See the [condition differences](T4_9d86f64671b4_condition_vs_image_only.csv).

**Repeated mistakes.** Under G04, 14 target–error pairs recurred in at least 6 of 15 image-only fits. Hairnet to leotard, mask to meerkat and tea to soda each occurred in 10 fits. For instance, the two drinks had similar colors and shared a category. The [G01 list](T4_9d86f64671b4_systematic_confusions_G01.csv) and [G04 list](T4_9d86f64671b4_systematic_confusions_G04.csv) each show 50 pairs. See the [analysis summary](T4_9d86f64671b4_summary.json). View the example panels for [G01](T4_9d86f64671b4_systematic_confusions_G01.png) and [G04](T4_9d86f64671b4_systematic_confusions_G04.png).

## Interpretation and limits

Color and category coefficients were positive for all five participants in the G04 image-only analysis. Shape showed a smaller association. Layout correlations were near zero, and the adjusted border coefficient did not pass both tests.

These exploratory results describe the retrieval system. A single photo represents each concept, the handcrafted features capture only part of its appearance, and category coverage is incomplete. The analysis cannot isolate a neural mechanism or establish that low-level visual information dominates. Analysis A also depends on which queries each model missed. B and C use a broader set of candidate scores.
