"""Run the T3 BLIP-2 caption-comparison notebook cells on an allocated GPU server."""
import argparse
import hashlib
import json
import re
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
# Repository: tools/ beside the root notebook. Archived bundle: scripts beside the notebook.
NOTEBOOK = SCRIPT_DIR / "project_ver5-T3.ipynb"
if not NOTEBOOK.is_file():
    NOTEBOOK = SCRIPT_DIR.parent / NOTEBOOK.name
EXPECTED_NOTEBOOK_SHA = "5446cc9749ade332b9de659f62db52a9da7dd908bb1d5fff9cc388ede6f2230b"
PREPARATION_TAGS = {"configuration", "dependencies", "common", "assets", "prepare-only"}
DEFAULT_SUBJECTS = [1, 2, 3, 4, 5]


def read_verified_notebook(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    # Manual post-training utilities are outside the archived training protocol.
    sources = ["".join(cell["source"]) for cell in code_cells
               if "manual-only" not in cell.get("metadata", {}).get("tags", [])]
    source = "\n".join(sources)
    normalized = re.sub(r'BUILD_CODE_SHA256 = "[a-f0-9]{64}"',
                        'BUILD_CODE_SHA256 = "__BUILD_SHA__"', source)
    actual = hashlib.sha256(normalized.encode()).hexdigest()
    if actual != EXPECTED_NOTEBOOK_SHA:
        raise ValueError(f"Notebook code differs. Expected {EXPECTED_NOTEBOOK_SHA}, got {actual}. "
                         "Review code changes and synchronize the notebook build hash and runner.")
    if f'BUILD_CODE_SHA256 = "{actual}"' not in source:
        raise ValueError("Notebook BUILD_CODE_SHA256 differs from its executable code.")
    for index, cell in enumerate(code_cells):
        compile("".join(cell["source"]), f"{path.name}:code-{index}", "exec")
    return notebook


def main(prepare_only=False):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--subject", type=int, choices=range(1, 11), metavar="1-10")
    group.add_argument("--subjects", type=int, nargs="+", choices=range(1, 11), metavar="1-10")
    parser.add_argument("--task-id", default="T3", help="This notebook implements task T3 and writes results/T3_general.")
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--force-new", action="store_true", help="Start fresh run directories for the selected subjects.")
    parser.add_argument("--check", action="store_true", help="Verify code identity and syntax without running cells.")
    args = parser.parse_args()
    if args.task_id != "T3":
        parser.error("--task-id must be T3 for this notebook.")
    notebook = read_verified_notebook(NOTEBOOK)
    if args.check:
        print(f"Verified {NOTEBOOK.name}, code SHA-256 {EXPECTED_NOTEBOOK_SHA}")
        return
    subjects = [args.subject] if args.subject is not None else args.subjects or DEFAULT_SUBJECTS
    if len(subjects) != len(set(subjects)):
        parser.error("Subject IDs must be unique.")
    options = {"task_id": args.task_id, "subjects": subjects, "force_new": args.force_new,
               "install": not args.skip_install, "prepare_only": prepare_only}
    if args.work_dir is not None:
        options["work_dir"] = str(args.work_dir)
    namespace = {
        "__name__": "__main__", "RUN_OPTIONS": options,
        "_T3_NOTEBOOK_DOCUMENT": notebook,
        "_T3_SCRIPT_SOURCES": {path.name: path.read_text(encoding="utf-8") for path in
                               [Path(__file__), Path(__file__).with_name("prepare_t3.py")] if path.is_file()},
    }
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        tags = set(cell.get("metadata", {}).get("tags", []))
        if "manual-only" in tags:
            continue
        if prepare_only and not (tags & PREPARATION_TAGS):
            continue
        print(f"Executing {cell.get('id', index)}", flush=True)
        exec(compile("".join(cell["source"]), f"{NOTEBOOK.name}:cell-{index}", "exec"), namespace)


if __name__ == "__main__":
    main()
