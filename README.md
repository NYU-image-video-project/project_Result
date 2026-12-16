# Language-Guided EEG-to-Image Retrieval

**Hongda Wu and Jiaju Cen** · NYU Tandon · ECE-GY 6123 Image and Video Processing

Mentored by Chenqian Le.

[Final report](Final_Report_ver5.pdf) · [Presentation](Final_Presentation.pptx) · [Midterm report](Midterm_Report.pdf) · [Results and run index](results/README.md) · [Code versions](backup/README.md)

Can a caption help identify the photograph a person saw from their EEG? We trained a separate CNN for each of five THINGS-EEG2 participants and asked it to rank 200 photographs. **Training against image features alone gave the highest mean reciprocal rank (MRR) in both galleries.** BLIP-2 captions identified objects more accurately than BLIP-base captions, but the gain in retrieval MRR did not pass both statistical tests.

| Image-only CNN, primary setting G01 | EEG repetitions per image | Recall@1 | Recall@5 | MRR |
| --- | ---: | ---: | ---: | ---: |
| [Validation](results/T3_general/T3_5b6af37c64ba_across_subject_summary.csv) | 4 | 15.57% | 37.37% | 0.2669 |
| [Official test](results/T6_general/official_test_5b6af37c64ba/condition_summary.csv) | 80 | 25.13% | 54.03% | 0.3908 |

The galleries contain different concepts and use different numbers of EEG repetitions. Compare training conditions **within** each gallery. The [MLP comparison](results/README.md#mlp-comparison) used validation data only.

## How the model works

A NICE-style CNN maps 17 channels × 80 EEG samples to a 512-dimensional vector. Frozen OpenCLIP encoders supply targets from photos, captions or class prompts. Joint training averages the EEG–image and EEG–text contrastive losses. At retrieval, every model ranks the same image vectors by cosine similarity to the EEG vector. No captions enter the gallery.

We selected checkpoints by validation Recall@1, breaking ties with MRR. Recall@k counts how often the correct image appears in the top k. MRR averages the reciprocal of its rank, so it also rewards near misses. All reported means give each participant equal weight after averaging seeds 2026, 2027 and 2028.

## Reproduce the results

Run commands from the repository root. The published CSVs are sufficient to check the report tables. To generate intermediate files, use a new workspace outside the checkout. No separate project data bundle is required.

**Source data.** [THINGS-EEG2 preprocessed EEG](https://osf.io/anp5v/) · [Stimuli and metadata](https://osf.io/y63gw/) · [Direct URLs, file sizes and SHA-256 hashes](results/T3_general/_archive/5b6af37c64ba/data_sources.json) · [Image license](results/T3_general/_archive/5b6af37c64ba/data/THINGS_EEG2_image_LICENSE.txt)

The loaders fetch the selected files from OSF. They also download [OpenCLIP ViT-B/32](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K), [BLIP-base](https://huggingface.co/Salesforce/blip-image-captioning-base) and [BLIP-2](https://huggingface.co/Salesforce/blip2-flan-t5-xl) at the revisions recorded in the training configuration. Keep the downloaded photos, EEG data and caches local. The [CNN run index](results/README.md#cnn-run-index) links to retrieval and caption examples.

| Goal | Required inputs | Hardware |
| --- | --- | --- |
| Recompute the headline numbers | Tracked per-seed CSVs | CPU |
| Train a new CNN study | THINGS-EEG2 downloads and pretrained models | One BF16 CUDA GPU |
| Recompute paired statistics and replay CNNs | Predictions and checkpoints from your own T3 run | CPU for statistics, GPU for inference |
| Repeat the MLP comparison | Your T3 run, plus the T2 search for the optional pilot comparison | One BF16 CUDA GPU |

### 1. Check the published numbers from a clone

This example needs only Python 3. It reads the two 180-row tables, selects G01 and the image-only condition, then averages the three seeds within each participant.

```bash
python3 - <<'PY'
import csv
from statistics import mean

tables = {
    "validation": "results/T3_general/T3_5b6af37c64ba_results_per_seed.csv",
    "test": "results/T6_general/official_test_5b6af37c64ba/results_per_seed.csv",
}
for split, path in tables.items():
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 180
    group = [r for r in rows if r["grid_id"] == "G01" and r["condition"] == "image_only"]
    assert len(group) == 15
    people = [[r for r in group if int(r["subject"]) == i] for i in range(1, 6)]
    assert all({r["seed"] for r in runs} == {"2026", "2027", "2028"} for runs in people)
    def score(metric):
        return mean(mean(float(r[f"{split}_{metric}"]) for r in runs) for runs in people)
    print(split, f"R@1 {score('R@1'):.2%}  R@5 {score('R@5'):.2%}  MRR {score('MRR'):.4f}")
PY
```

For all six conditions, see the [validation and test tables](results/README.md#retrieval-results).

The saved per-seed metrics do not contain individual query ranks. Steps 2 and 3 regenerate predictions for paired tests and error analysis.

### 2. Train the CNNs from the source data

Start with [T3](backup/ver5-T3/project_ver5-T3.ipynb) for the controlled comparison. T1 and T2 explain how we chose the settings. T3 runs independently of those earlier runs. The root notebook runs the later MLP experiment.

Use Linux and Python 3.11. We used an A100 40 GB, PyTorch 2.7.1+cu118 and torchvision 0.22.1+cu118. The BLIP-2 step checks for BF16 and at least 24 GiB of GPU memory. The [study manifest](results/T3_general/T3_5b6af37c64ba_t3_manifest.json) records the exact versions and model revisions.

```bash
export WORK_DIR="$HOME/eeg-reproduction"
mkdir -p "$WORK_DIR"
python3.11 -m venv "$WORK_DIR/venv"
source "$WORK_DIR/venv/bin/activate"
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
python backup/ver5-T3/run_t3.py --check
python backup/ver5-T3/prepare_t3.py --work-dir "$WORK_DIR"
python backup/ver5-T3/run_t3.py --work-dir "$WORK_DIR"
```

- **Check** verifies the notebook's executable cells and syntax without downloading data or starting training.
- **Prepare** downloads and verifies the [OSF files](results/T3_general/_archive/5b6af37c64ba/data_sources.json). The five-participant run uses `sub-01.zip` through `sub-05.zip`, `training_images.zip` and `test_images.zip` (about 5.6 GiB compressed in total), image metadata and the license. To reuse downloads, place the original files in `$WORK_DIR/data/`.
- **Train** installs the remaining dependencies, fetches OpenCLIP, BLIP-base and BLIP-2 from Hugging Face, then trains 180 CNNs. Allow space for extracted data, features and model downloads. The runner uses `$WORK_DIR/cache/` and defaults to `$WORK_DIR/hf_cache/` for Hugging Face.
- **Verify** the 180 rows in `$WORK_DIR/results/T3_general/T3_*_results_per_seed.csv` and 10 participant/setting directories. A fresh run can have a different study ID, file hashes and scores. Keep the generated study ID and its files together.

### 3. Regenerate intermediate results

The T3 command creates split manifests, captions, averaged EEG, frozen OpenCLIP features, participant scalers, training histories, selected weights and per-query validation predictions. It also archives the source and file hashes. Use the same `WORK_DIR` throughout. If several T3 studies exist, append `--study <ID>` to the reproduction commands.

```bash
STUDY=$(python tools/reproduce.py id --work-dir "$WORK_DIR")
python tools/t5_statistics.py --results-dir "$WORK_DIR/results" --study "$STUDY"
python tools/reproduce.py t6 --work-dir "$WORK_DIR" --check
python tools/reproduce.py t6 --work-dir "$WORK_DIR"
```

[T5](results/T5_general/README.md) recomputes validation statistics. [T6](results/T6_general/README.md) verifies the new study and replays all 180 CNNs. Check `status=complete` in `$WORK_DIR/results/T6_general/validation_replay_*/evaluation_manifest.json`. The official test is off by default. The [T6 guide](results/T6_general/README.md#recompute-the-statistics) describes optional test prediction and analysis for an independent run.

- **Image errors.** The [T4 instructions](results/T4_general/README.md#inputs-and-reproduction) rebuild the local validation-image ZIP from your extracted images, split and feature cache. The script downloads the [THINGS category tables](https://osf.io/jum2f/).
- **Caption audit.** Training generates the paired images, blinded sheet, answer key and automatic name checks. [Human ratings](results/T3_general/T3_caption_audit_dee853e178c0/README.md) require a reviewer. The published aggregate scores remain available.

### 4. Repeat the MLP comparison

The main validation comparison uses G01 from T3. Run these commands after step 2.

```bash
python tools/reproduce.py t9 --work-dir "$WORK_DIR" --check
python tools/reproduce.py t9 --work-dir "$WORK_DIR"
```

For all 102 pairs, first run `python backup/ver3-T2/run_t2.py --work-dir "$WORK_DIR"` and add `--include-t2` to both T9 commands. This adds 12 sub-01 comparisons to the 90 T3 pairs. Use `--t2-study <ID>` to select among multiple searches. Check `paired_per_seed.csv` and `condition_summary.csv` under `$WORK_DIR/results/T9_general/`.

[Reproduction CLI](tools/reproduce.py) · [T6 notebook](backup/ver6-T6/project_ver6-T6.ipynb) · [T9 notebook](project_ver7-T9.ipynb) · [Earlier experiments](backup/README.md)

**Reproducibility scope.** Fresh runs use their own manifests, model weights and hashes. Model selection and numerical results can vary across environments. The historical notebook cells and the direct `run_t6.py` and `run_t9.py` entry points check the authors’ original artifacts. Use `tools/reproduce.py` for regenerated studies. It checks the source against this checkout and verifies recorded file hashes in your workspace. Only use workspaces you created yourself.
