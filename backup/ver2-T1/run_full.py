"""Run the T1 notebook cells on an allocated GPU server."""
import argparse
import hashlib
import json
import re
from pathlib import Path

# The public notebook omits the private photo montage and runtime logs.
NOTEBOOK = Path(__file__).parent / "public" / "project_ver2-T1.ipynb"
if not NOTEBOOK.is_file():
    NOTEBOOK = Path(__file__).with_name("project_ver2-T1.ipynb")
EXPECTED_NOTEBOOK_SHA = "8beed2672b7f02c1dca7818542bf84c8582c0dc11927b59a337feff36f838862"
PREPARATION_TAGS = {"configuration", "dependencies", "common", "assets", "prepare-only"}


def read_verified_notebook(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    sources = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    source = "\n".join(sources)
    normalized = re.sub(r'BUILD_CODE_SHA256 = "[a-f0-9]{64}"',
                        'BUILD_CODE_SHA256 = "__BUILD_SHA__"', source)
    actual = hashlib.sha256(normalized.encode()).hexdigest()
    if actual != EXPECTED_NOTEBOOK_SHA:
        raise ValueError(f"Notebook code differs. Expected {EXPECTED_NOTEBOOK_SHA}, got {actual}. "
                         "Review code changes and synchronize the notebook build hash and runner.")
    if f'BUILD_CODE_SHA256 = "{actual}"' not in source:
        raise ValueError("Notebook BUILD_CODE_SHA256 differs from its executable code.")
    for index, text in enumerate(sources):
        compile(text, f"{path.name}:code-{index}", "exec")
    return notebook


def main(prepare_only=False):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--subject", type=int, choices=range(1, 11))
    group.add_argument("--subjects", type=int, nargs="+", choices=range(1, 11))
    parser.add_argument("--task-id", default="T1", help="Group study outputs in results/<task-id>_general; does not change the method.")
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--force-new", action="store_true", help="Start fresh run directories for the selected subjects.")
    parser.add_argument("--check", action="store_true", help="Verify code identity and syntax without running cells.")
    args = parser.parse_args()
    if not re.fullmatch(r"T[1-9][0-9]*", args.task_id):
        parser.error("--task-id must be T followed by a positive integer, e.g. T1 or T2.")
    notebook = read_verified_notebook(NOTEBOOK)
    if args.check:
        print(f"Verified {NOTEBOOK.name}, code SHA-256 {EXPECTED_NOTEBOOK_SHA}")
        return
    subjects = [args.subject] if args.subject is not None else args.subjects or [1, 2, 3, 4, 5]
    if len(subjects) != len(set(subjects)):
        parser.error("Subject IDs must be unique.")
    options = {"task_id": args.task_id, "subjects": subjects, "force_new": args.force_new,
               "install": not args.skip_install, "prepare_only": prepare_only}
    if args.work_dir is not None:
        options["work_dir"] = str(args.work_dir)
    namespace = {
        "__name__": "__main__", "RUN_OPTIONS": options,
        "_T1_NOTEBOOK_DOCUMENT": notebook,
        "_T1_SCRIPT_SOURCES": {path.name: path.read_text(encoding="utf-8") for path in
                               [Path(__file__), Path(__file__).with_name("prepare_full.py")] if path.is_file()},
    }
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        tags = set(cell.get("metadata", {}).get("tags", []))
        if prepare_only and not (tags & PREPARATION_TAGS):
            continue
        print(f"Executing {cell.get('id', index)}", flush=True)
        exec(compile("".join(cell["source"]), f"{NOTEBOOK.name}:cell-{index}", "exec"), namespace)


if __name__ == "__main__":
    main()
