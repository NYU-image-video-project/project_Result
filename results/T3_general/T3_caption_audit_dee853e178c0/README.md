# T3 · Blinded caption audit

For each of 100 training photographs, the [blank rating sheet](rating_sheet_blank.csv) lists two adjacent captions, A and B. Their order is randomized within each pair. One caption comes from BLIP-base and the other from BLIP-2.

**Keep the model identities hidden until you finish scoring.** Leave `unblinded/`, the score reports and other reviewers’ ratings closed.

## Rate the captions

1. Copy `rating_sheet_blank.csv` to `ratings_<reviewer>.csv`. Preserve the row IDs and order. Each reviewer works independently.
2. Open the photograph named in the `image` column. Use the photograph and the official `things_concept` label to score each caption.
3. Fill in all three fields below. Use `notes` for ambiguous cases. Do not infer an attribute the caption never mentions.

| Field | Values | Decision rule |
| --- | --- | --- |
| `object_correct` | 1 or 0 | Use 1 if the main object is correct. Accept synonyms and reasonable broader labels, such as “dog” for “beagle”. Use 0 for a different object. |
| `attribute_correct` | 1, 0 or NA | Use 1 when the stated color, count, material, action or other attributes are correct. Use 0 for an incorrect attribute. Use NA if the caption gives no attributes. |
| `hallucination` | 1 or 0 | Use 1 if the caption mentions an absent object or detail, otherwise 0. Lower rates are better. |

## Score a new audit

[T3 training](../../../README.md#2-train-the-cnns-from-the-source-data) creates a new audit directory with `images/`, a blank sheet, a private key and automatic concept checks. Use the sheet from your own run so that the row IDs match its key. The published review used one person. You can recompute rates from new ratings, but the original human decisions cannot be generated from the images alone.

After completing the sheet, run the scorer from the repository root. This example assumes one audit in the new workspace.

```bash
export WORK_DIR="$HOME/eeg-reproduction"
python backup/ver5-T3/score_caption_audit.py \
  --audit-dir "$WORK_DIR"/results/T3_general/T3_caption_audit_* \
  --ratings "$WORK_DIR"/results/T3_general/T3_caption_audit_*/ratings_reviewer.csv \
  --out "$WORK_DIR/audit"
```

For an independent second review, pass both completed sheets after `--ratings`. The script reports Cohen’s κ and disagreements. After reviewers resolve disagreements, save the adjudicated sheet separately and pass its path with `--final`. The published results contain no second review or agreement estimate.

## Results after unblinding

| Measure | BLIP-base | BLIP-2 | Exact paired McNemar p |
| --- | ---: | ---: | ---: |
| Correct main object | 86/100 | 100/100 | 0.00012 |
| Correct attributes | 80/100 | 83/100 | 0.728 |
| Hallucination | 13/100 | 8/100 | 0.383 |

See the [rates and Wilson intervals](scores/caption_audit_rates.csv), [paired tests](scores/caption_audit_mcnemar.csv) and [summary](scores/caption_audit_summary.json). With one reviewer, the scores cannot establish agreement across reviewers.

The [automatic check](unblinded/concept_match_summary.json) found the THINGS concept name in 42.8% of BLIP-base and 63.1% of BLIP-2 captions across 14,540 training images. It can miss synonyms and count a mentioned object even when the caption is inaccurate. The [retrieval tests](../../T5_general/README.md) assess a separate question.
