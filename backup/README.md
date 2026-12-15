# Code versions and earlier reports

[Project overview](../README.md) · [Results index](../results/README.md)

Each directory pairs a notebook with its original command-line tools, where available. The current [T9 notebook](../project_ver7-T9.ipynb) lives at the repository root. The [tools directory](../tools/) contains the T4 and T5 analyses and the current T6 and T9 runners.

## Which version should I use?

| Directory | Experiment | Entry point and provenance |
| --- | --- | --- |
| [ver1-T1](ver1-T1/) | Pilot, sub-01, 800 training concepts, 12 fits | [Notebook](ver1-T1/project_ver1.ipynb) only. The pilot is `T1-subT001`. Leave `RUN_FINAL_TEST` off. Its original HPC launcher is unavailable. |
| [ver2-T1](ver2-T1/) | T1 expansion to five participants and 1,454 training concepts | [Notebook](ver2-T1/public/project_ver2-T1.ipynb), `prepare_full.py` and `run_full.py`. The public copy preserves the code and five training curves. See the [run folders](../results/README.md#cnn-run-index) for the photo examples. Runtime logs stay local. See the [executed cells](../results/T1_general/_archive/b6e64751935d/source/) for the original run. |
| [ver3-T2](ver3-T2/) | T2 search over G01–G06 on sub-01 | [Notebook](ver3-T2/project_ver3-T2.ipynb), `prepare_t2.py` and `run_t2.py`. The progress display and optional copy step came after the [recorded search](../results/T2_general/_archive/2cd003b6b7db/source/). |
| [ver4-T2](ver4-T2/) | T2 confirmation of G01 and G04 on sub-02 through sub-05 | [Notebook](ver4-T2/project_ver4-T2.ipynb), `prepare_t2.py` and `run_t2.py`. The [execution snapshot](../results/T2_general/_archive/b42f1061a87e/source/) corresponds to `T2-subT013` through `T2-subT020`. |
| [ver5-T3](ver5-T3/) | T3 comparison of six supervision conditions | [Notebook](ver5-T3/project_ver5-T3.ipynb), `prepare_t3.py`, `run_t3.py`, and `score_caption_audit.py`. [Original source](../results/T3_general/_archive/5b6af37c64ba/source/) for HPC job 32617. |
| [ver6-T6](ver6-T6/) | T6 verification and validation replay | [Notebook](ver6-T6/project_ver6-T6.ipynb) and a snapshot of `run_t6.py`. Use the [reproduction entry point](../tools/reproduce.py) for newly trained models. |

The bilingual notebooks are intended for reading and rerunning the methods. The `_archive/<study>/source/` folders preserve the code recorded during the original jobs. Use those snapshots for provenance. Use the [source-data workflow](../README.md#2-train-the-cnns-from-the-source-data) to generate your own intermediate files. The T6 and T9 notebooks explain how to run with new study IDs.

## Check the launchers

From the repository root, run these CPU-only checks. They compile the notebook cells and verify the recorded code fingerprints without downloading data or training.

```bash
python3 backup/ver2-T1/run_full.py --check
python3 backup/ver2-T1/prepare_full.py --check
python3 backup/ver3-T2/run_t2.py --check
python3 backup/ver4-T2/run_t2.py --check
python3 backup/ver5-T3/run_t3.py --check
```

## Recreate the earlier experiments

Use the [GPU environment and data setup](../README.md#2-train-the-cnns-from-the-source-data). Each command below runs a separate experiment. To include the T2 search in T9, use the same workspace as T3 for that search, as shown in the [MLP instructions](../README.md#4-repeat-the-mlp-comparison). The matching `prepare_*.py` script can download the inputs beforehand.

```bash
export WORK_DIR="$HOME/eeg-reproduction"
python backup/ver2-T1/run_full.py --subjects 1 2 3 4 5 --work-dir "$WORK_DIR/t1"
python backup/ver3-T2/run_t2.py --work-dir "$WORK_DIR/t2-search"
python backup/ver4-T2/run_t2.py --work-dir "$WORK_DIR/t2-confirm"
```

The T1 and T2 runners regenerate the initialization files locally. The 60 T1 and 168 T2 trained checkpoints are unavailable. The pilot also lacks the original weights and per-query predictions. The retained CSVs support comparisons, and the launchers can train new models. For report citations, use the [midterm report](../Midterm_Report.pdf) and [final report](../Final_Report_ver4.pdf).
