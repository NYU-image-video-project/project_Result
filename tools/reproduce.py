"""Replay or analyze new local CNN runs without changing the original study pins.

Use this entry point in its own process and only with workspaces you generated.
"""
import argparse
import re
import runpy
from pathlib import Path

import run_t6 as t6
import run_t9 as t9

REPO = Path(__file__).resolve().parents[1]
KEY = re.compile(r"[0-9a-f]{12}")


def select(root, task, requested):
    """Require a full T3 study or a sub-01 T2 search. Never guess between runs."""
    folder = root / f"{task}_general"
    matches = []
    for path in sorted(folder.glob(f"{task}_*_backup_manifest.json")):
        key = path.name[len(task) + 1:-len("_backup_manifest.json")]
        if not KEY.fullmatch(key) or (requested and key != requested):
            continue
        meta = t6.read_json(path)
        if meta["status"] == "complete":
            matches.append((path, key, meta))
    if len(matches) != 1:
        option = "--study" if task == "T3" else "--t2-study"
        raise ValueError(f"Expected one complete {task} study in {folder}. "
                         f"Found {[r[1] for r in matches]}. Train first or specify {option}.")
    path, key, meta = matches[0]
    people, fits = ((1, 2, 3, 4, 5), 180) if task == "T3" else ((1,), 72)
    t6.require(meta["study_key"] == key and meta["task_id"] == task
               and tuple(meta["subjects"]) == people and meta["fits_completed"] == fits
               and meta["official_test_evaluated"] is False, f"Unexpected scope: {path}")
    study = t9.SourceStudy(task, key, f"{task}_{key}", people, t6.sha256(path))
    if task == "T3":
        records = {row["path"]: row for row in meta["files"]}

        def checked(relative):
            return t6.verify_file(root / relative, records[relative.as_posix()])

        # Verify the archived Python and notebook against the trusted checkout
        # before either runner loads definitions from the local training job.
        runner = REPO / "backup/ver5-T3/run_t3.py"
        saved = study.archive / "source"
        trusted = runpy.run_path(str(runner))
        trusted["read_verified_notebook"](checked(saved / "project_ver5-T3.ipynb"))
        launcher = saved / "run_t3.py"
        if launcher.as_posix() not in records:
            raise ValueError("Missing archived run_t3.py. Use the T3 CLI in the root README.")
        t6.require(t6.sha256(checked(launcher)) == t6.sha256(runner),
                   "The T3 launcher differs from the trusted checkout.")
        plan = t6.read_json(checked(study.general / f"{study.prefix}_t3_manifest.json"))
        t6.require(plan["build_code_sha256"] == trusted["EXPECTED_NOTEBOOK_SHA"],
                   "T3 code build differs from the repository.")
    return study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("id", "t6", "t9"))
    parser.add_argument("--work-dir", type=Path, required=True, help="Separate T3 training workspace.")
    parser.add_argument("--study", help="T3 ID when multiple studies exist.")
    parser.add_argument("--include-t2", action="store_true", help="Also run 12 T2 pairs on sub-01.")
    parser.add_argument("--t2-study", help="T2 search ID. Implies --include-t2.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check files on CPU without training or inference.")
    mode.add_argument("--official-test", action="store_true", help="T6 only. Test a new study after validation.")
    args = parser.parse_args()
    if args.official_test and args.stage != "t6":
        parser.error("--official-test applies only to t6")
    if (args.t2_study or args.include_t2) and args.stage != "t9":
        parser.error("T2 options apply only to t9")
    work = args.work_dir.expanduser().resolve()
    root = (work / "results").resolve()
    published = REPO / "results"
    if root == published or published in root.parents or root in published.parents:
        parser.error("Choose a separate training workspace outside the published results tree.")
    try:
        study = select(root, "T3", args.study)
        if args.stage == "id":
            print(study.study_id)
            return
        print(f"T3 study {study.study_id} | local manifest SHA-256 {study.backup_sha256}", flush=True)
        # Only this CLI process uses the new study IDs. Its inputs, metadata and
        # outputs all live in the separate workspace. Keep the file checks intact.
        if args.stage == "t6":
            t6.ROOT = work
            t6.STUDY = study.study_id
            t6.T3_ARCHIVE = study.archive
            t6.BACKUP_MANIFEST_SHA256 = study.backup_sha256
            t6.run_t6(work_dir=work, t3_results=root, check_only=args.check,
                      run_official_test=args.official_test)
        else:
            sources = [study]
            if args.include_t2 or args.t2_study:
                sources.insert(0, select(root, "T2", args.t2_study))
            t9.ROOT = work
            t9.STUDY = study.study_id
            t9.BACKUP_MANIFEST_SHA256 = study.backup_sha256
            t9.SOURCES = tuple(sources)
            t9.run_t9(work_dir=work, source_results_dir=root,
                      stages=tuple(s.task for s in sources), check_only=args.check)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"Reproduction failed: {exc}\n")


if __name__ == "__main__":
    main()
