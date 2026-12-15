"""Verify T3 artifacts and replay inference with the selected T3 checkpoints."""

import argparse
import csv
import fcntl
import getpass
import hashlib
import json
import math
import os
import runpy
import shutil
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from itertools import product
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[1]
STUDY = "5b6af37c64ba"
T3_GENERAL = Path("T3_general")
T3_ARCHIVE = T3_GENERAL / "_archive" / STUDY
BACKUP_MANIFEST_SHA256 = "51481aed6b4913e6087305a93f43f75165fefb4a768d8b9dbd975601ff74984e"
SUBJECTS = (1, 2, 3, 4, 5)
SEEDS = (2026, 2027, 2028)
SETTINGS = {
    "G01": {"role": "primary", "dropout": 0.25, "weight_decay": 0.001},
    "G04": {"role": "sensitivity", "dropout": 0.40, "weight_decay": 0.01},
}
CONDITIONS = ("image_only", "caption_only", "joint_caption", "joint_class",
              "caption_only_blip2", "joint_caption_blip2")
METRICS = ("R@1", "R@5", "MRR")
N_GALLERY = 200
N_DEVELOPMENT = 16540
N_TRAIN = 14540
SHAPE = (17, 80)
REPLAY_ATOL = 1e-6


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def t3_digest(value):
    # T3 hashed the exact JSON serialization, including default separators.
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def verify_file(path, record):
    if not path.is_file():
        raise FileNotFoundError(str(path))
    require(path.stat().st_size == record["bytes"] and sha256(path) == record["sha256"],
            f"Size or SHA-256 differs: {path}")
    return path


def default_work_dir():
    override = os.environ.get("EEG_PROJECT_WORK_DIR")
    if override:
        return Path(override)
    scratch = Path("/scratch") / getpass.getuser()
    if scratch.is_dir() and os.access(scratch, os.W_OK):
        return scratch / "eeg_project"
    if Path("/content").is_dir():
        return Path("/content/eeg_language_project")
    return ROOT / "project_work"


def load_training_plan(metadata_dir):
    """Read the pinned T3 records from Git, independent of the binary handoff location."""
    prefix = T3_GENERAL / f"T3_{STUDY}"
    backup_path = metadata_dir / f"{prefix}_backup_manifest.json"
    require(sha256(backup_path) == BACKUP_MANIFEST_SHA256, f"Unexpected T3 backup manifest: {backup_path}")
    backup = read_json(backup_path)
    require(backup["status"] == "complete" and backup["study_key"] == STUDY, "T3 backup is incomplete.")
    files = {row["path"]: row for row in backup["files"]}

    def checked(relative):
        relative = Path(relative)
        return verify_file(metadata_dir / relative, files[relative.as_posix()])

    study = read_json(checked(f"{prefix}_t3_manifest.json"))
    config = study["base_config"]
    require(study["study_key"] == STUDY and tuple(study["subjects"]) == SUBJECTS
            and tuple(study["conditions"]) == CONDITIONS and tuple(config["seeds"]) == SEEDS
            and config["encoder"] == "cnn" and study["runtime"]["precision"] == "torch.bfloat16",
            "T3 cohort, conditions, architecture or precision differ from the T6 plan.")
    for setting in study["regularization_grid"]:
        expected = SETTINGS[setting["grid_id"]]
        require(all(setting[k] == expected[k] for k in ("dropout", "weight_decay")), "Unexpected T3 grid.")
    require(tuple(s["grid_id"] for s in study["regularization_grid"]) == tuple(SETTINGS), "Unexpected T3 grid IDs.")

    with checked(f"{prefix}_results_per_seed.csv").open(encoding="utf-8", newline="") as stream:
        source_rows = list(csv.DictReader(stream))
    keys = list(product(SUBJECTS, SETTINGS, CONDITIONS, SEEDS))
    by_key = {(int(r["subject"]), r["grid_id"], r["condition"], int(r["seed"])): r for r in source_rows}
    require(len(source_rows) == study["expected_fits"] == backup["fits_completed"] == len(keys)
            and set(by_key) == set(keys), "Expected exactly one T3 checkpoint record per subject/grid/condition/seed.")

    runs, models = {}, []
    for subject, grid, condition, seed in keys:
        row = by_key[subject, grid, condition, seed]
        name = row["run_directory"]
        require(name in backup["run_directories"] and Path(name).name == name, f"Unexpected T3 run directory: {name}")
        if (subject, grid) not in runs:
            manifest = read_json(checked(Path(name) / "manifest.json"))
            split = read_json(checked(Path(name) / "split_manifest.json"))
            done = read_json(checked(Path(name) / "subject_completed.json"))
            protocol = t3_digest(manifest)
            grid_config = {key: SETTINGS[grid][key] for key in ("dropout", "weight_decay")}
            require(manifest["study_key"] == STUDY and manifest["grid_id"] == grid
                    and manifest["config"] == {**config, **grid_config, "subject": subject}
                    and manifest["build_code_sha256"] == study["build_code_sha256"]
                    and manifest["split_key"] == t3_digest(split)
                    and manifest["conditions"] == study["conditions"]
                    and manifest["condition_targets"] == study["condition_targets"]
                    and split["subject"] == subject and done["protocol_key"] == protocol
                    and done["subject"] == subject and done["grid_id"] == grid
                    and done["fits_completed"] == len(CONDITIONS) * len(SEEDS)
                    and done["official_test_evaluated"] is False,
                    f"T3 manifest, split or completion record differs: {name}")
            runs[subject, grid] = {"name": name, "manifest": manifest, "split": split, "protocol": protocol}
        run = runs[subject, grid]
        stem = f"{condition}_seed_{seed}"
        done = read_json(checked(Path(name) / f"{stem}_completed.json"))
        metrics = {m: float(row[f"validation_{m}"]) for m in METRICS}
        epoch = int(row["best_epoch"])
        require(name == run["name"] and row["protocol_key"] == run["protocol"] == done["protocol_key"]
                and (done["subject"], done["grid_id"], done["condition"], done["seed"], done["best_epoch"])
                == (subject, grid, condition, seed, epoch)
                and all(math.isclose(metrics[m], done[f"validation_{m}"], rel_tol=0, abs_tol=1e-12) for m in METRICS),
                f"T3 selected model record differs: {name}/{stem}")
        models.append({"subject": subject, "grid_id": grid, "condition": condition, "seed": seed, "stem": stem,
                       "run_directory": name, "protocol_key": run["protocol"], "best_epoch": epoch,
                       "expected_metrics": metrics})

    shared = runs[SUBJECTS[0], "G01"]
    split = shared["split"]
    require(len(split["train_condition_indices"]) == len(split["train_paths"]) == N_TRAIN
            and len(set(split["val_condition_indices"])) == len(split["val_paths"]) == N_GALLERY
            and len(set(split["test_paths"])) == N_GALLERY
            and all(0 <= i < N_DEVELOPMENT for i in split["val_condition_indices"])
            and not set(split["train_condition_indices"]) & set(split["val_condition_indices"]),
            "Unexpected T3 train/validation/test gallery layout.")
    shared_split = {k: v for k, v in split.items() if k != "subject"}
    clip_key = shared["manifest"]["image_feature_key"]
    for (subject, grid), run in runs.items():
        manifest = run["manifest"]
        base = runs[subject, "G01"]["manifest"]
        require({k: v for k, v in run["split"].items() if k != "subject"} == shared_split
                and manifest["image_feature_key"] == clip_key
                and all(manifest[k] == base[k] for k in ("development_eeg", "normalization_sha256", "channels", "times"))
                and (len(manifest["channels"]), len(manifest["times"])) == SHAPE,
                f"T3 paired inputs differ: sub-{subject:02d} {grid}")
    return study, files, runs, models, split, clip_key


def cache_name(manifest):
    info = manifest["development_eeg"]
    key = t3_digest({name: info[name] for name in ("source_sha256", "crop", "average_axis", "dtype")})
    return f"eeg_average_{key[:20]}.npz"


def verify_artifacts(metadata_dir, t3_results, work_dir):
    study, files, runs, models, split, clip_key = load_training_plan(metadata_dir)
    cache_dirs = (t3_results / T3_ARCHIVE / "cache", t3_results.parent / "cache", work_dir / "cache")
    missing = []

    def locate(relative, candidates, optional=False):
        record = files[relative.as_posix()]
        for path in candidates:
            if path.is_file():
                return verify_file(path, record)
        if not optional:
            missing.append(relative.as_posix())
        return None

    def binary(relative, optional=False):
        return locate(relative, (t3_results / relative,), optional)

    def cache(name):
        return locate(T3_ARCHIVE / "cache" / name, (directory / name for directory in cache_dirs))

    for run in runs.values():
        relative = Path(run["name"]) / "eeg_scaler.npz"
        run["scaler"] = binary(relative)
        run["scaler_sha256"] = files[relative.as_posix()]["sha256"]
    for model in models:
        folder = Path(model["run_directory"])
        relative = folder / f"{model['stem']}_best.pt"
        model["checkpoint"] = binary(relative)
        model["checkpoint_sha256"] = files[relative.as_posix()]["sha256"]
        model["reference"] = binary(folder / f"{model['stem']}_validation_predictions.npz", optional=True)
    averages = {s: cache(cache_name(runs[s, "G01"]["manifest"])) for s in SUBJECTS}
    gallery = cache(f"clip_images_{clip_key[:20]}.npz")
    if missing:
        examples = "\n  ".join(missing[:8])
        raise FileNotFoundError(f"Missing {len(missing)} required T3 files under {t3_results} or the cache paths. "
                                f"Restore the T3 handoff with directory names intact. Examples:\n  {examples}")
    print(f"Verified {len(models)} best checkpoints, {len(runs)} scalers, {len(averages) + 1} caches, and "
          f"{sum(m['reference'] is not None for m in models)} optional validation prediction files.", flush=True)
    return study, files, runs, models, split, clip_key, averages, gallery


def load_scaler(np, run):
    with np.load(run["scaler"], allow_pickle=False) as data:
        mean, std, channels, times = (data[name] for name in ("mean", "std", "channels", "times"))
    manifest = run["manifest"]
    require(mean.shape == std.shape == (1, SHAPE[0], 1) and mean.dtype == std.dtype == np.float32
            and np.isfinite(mean).all() and np.isfinite(std).all() and (std >= 1e-6).all()
            and np.array_equal(channels, manifest["channels"]) and np.array_equal(times, manifest["times"])
            and hashlib.sha256(mean.tobytes() + std.tobytes()).hexdigest() == manifest["normalization_sha256"],
            f"Scaler values, channels or timing differ: {run['scaler']}")
    return mean, std


def load_validation_eeg(np, path, run, validation_ids):
    manifest = run["manifest"]
    with np.load(path, allow_pickle=False) as data:
        eeg = data["eeg"]
        require(json.loads(str(data["info"])) == manifest["development_eeg"]
                and np.array_equal(data["channels"], manifest["channels"])
                and np.array_equal(data["times"], manifest["times"])
                and eeg.shape == (N_DEVELOPMENT, *SHAPE) and eeg.dtype == np.float32,
                f"Development EEG cache does not match the T3 manifest: {path}")
        selected = eeg[validation_ids]
    require(np.isfinite(selected).all(), f"Non-finite validation EEG: {path}")
    return selected


def load_gallery(np, path, clip_key, study, partition):
    with np.load(path, allow_pickle=False) as data:
        identity, features = json.loads(str(data["identity"])), data["features"]
    config = study["base_config"]
    require(t3_digest(identity) == clip_key and identity["repo"] == config["clip_repo"]
            and identity["revision"] == config["clip_revision"] and identity["model"] == config["clip_model"]
            and len(identity["image_sha256_in_order"]) == len(features)
            and features.shape == (N_TRAIN + 2 * N_GALLERY, 512) and features.dtype == np.float32,
            f"OpenCLIP cache revision or ordered feature layout differs: {path}")
    start = N_TRAIN if partition == "validation_replay" else N_TRAIN + N_GALLERY
    gallery = features[start:start + N_GALLERY].copy()
    require(np.isfinite(gallery).all() and np.allclose(np.linalg.norm(gallery, axis=1), 1.0, atol=2e-3),
            f"Invalid normalized gallery vectors: {path}")
    return gallery


def load_t3_inference(metadata_dir, files, expected_build, torch, np, device, amp_context):
    # Reuse just the verified model and retrieval definitions, without running other notebook cells.
    source = T3_ARCHIVE / "source"
    runner_path = source / "run_t3.py"
    notebook_path = source / "project_ver5-T3.ipynb"
    for relative in (runner_path, notebook_path):
        verify_file(metadata_dir / relative, files[relative.as_posix()])
    runner = runpy.run_path(str(metadata_dir / runner_path))
    require(runner["EXPECTED_NOTEBOOK_SHA"] == expected_build, "Unexpected T3 inference source fingerprint.")
    notebook = runner["read_verified_notebook"](metadata_dir / notebook_path)
    [source_cell] = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"
                     and "encoder" in cell.get("metadata", {}).get("tags", [])]
    scope = {"torch": torch, "nn": torch.nn, "F": torch.nn.functional, "np": np,
             "device": device, "amp_context": amp_context}
    exec(compile("".join(source_cell["source"]), "T3 archived encoder cell", "exec"), scope)
    return scope["EEGConvEncoder"], scope["image_retrieval"]


def load_checkpoint(torch, model):
    checkpoint = torch.load(model["checkpoint"], map_location="cpu", weights_only=True)
    require((checkpoint["protocol_key"], checkpoint["condition"], checkpoint["seed"], checkpoint["epoch"])
            == (model["protocol_key"], model["condition"], model["seed"], model["best_epoch"])
            and all(math.isclose(checkpoint["validation"][m], model["expected_metrics"][m],
                                 rel_tol=0, abs_tol=1e-12) for m in METRICS),
            f"Checkpoint metadata does not identify the selected T3 model: {model['checkpoint']}")
    return checkpoint["model_state"]


def check_replay(np, model, metrics, ranks, scores, ids):
    differences = {f"abs_delta_{m}": abs(metrics[m] - model["expected_metrics"][m]) for m in METRICS}
    passed = all(delta <= REPLAY_ATOL for delta in differences.values())
    rank_differences = None
    score_difference = None
    if model["reference"] is not None:
        with np.load(model["reference"], allow_pickle=False) as ref:
            require(np.array_equal(ref["condition_indices"], ids)
                    and np.array_equal(ref["correct"], np.arange(len(ids)))
                    and ref["ranks"].shape == ranks.shape and ref["scores"].shape == scores.shape,
                    f"Archived validation prediction order or shape differs: {model['reference']}")
            rank_differences = int(np.count_nonzero(ref["ranks"] != ranks))
            score_difference = float(np.max(np.abs(ref["scores"] - scores)))
        passed = passed and rank_differences == 0
    return {**differences, "reference_rank_differences": rank_differences,
            "reference_max_abs_score_delta": score_difference, "replay_match": passed}


def official_zip_paths(runs, data_dir):
    paths = {}
    for subject in SUBJECTS:
        name = f"sub-{subject:02d}.zip"
        spec = runs[subject, "G01"]["manifest"]["data_sources"][name]
        paths[subject] = verify_file(data_dir / name, spec)
    return paths


def load_official_eeg(np, path, run, config):
    # This loader is reached only on the explicit official-test path after SHA-256 checks.
    with zipfile.ZipFile(path) as archive:
        members = [member for member in archive.infolist() if not member.is_dir()
                   and PurePosixPath(member.filename).name == "preprocessed_eeg_test.npy"]
        require(len(members) == 1, f"Expected one official test EEG file in {path}")
        with archive.open(members[0]) as stream:
            payload = np.load(stream, allow_pickle=True).item()
    raw = payload["preprocessed_eeg_data"]
    times = np.asarray(payload["times"], dtype=np.float64)
    channels = np.asarray(payload["ch_names"], dtype=str)
    selected = np.flatnonzero((times >= config["tmin"] - 1e-8) & (times <= config["tmax"] + 1e-8))
    manifest = run["manifest"]
    require(raw.ndim == 4 and raw.shape[0] == N_GALLERY and raw.shape[1] > 0
            and raw.shape[2:] == (len(channels), len(times)) and np.all(np.diff(times) > 0)
            and np.array_equal(channels, manifest["channels"])
            and selected.shape == (SHAPE[1],) and np.allclose(times[selected], manifest["times"], rtol=0, atol=1e-8),
            f"Official EEG channels, crop or query count differs: {path}")
    averaged = np.empty((len(raw), *SHAPE), dtype=np.float32)
    for start in range(0, len(raw), 128):
        block = np.take(raw[start:start + 128], selected, axis=-1)
        averaged[start:start + len(block)] = block.mean(axis=1, dtype=np.float64).astype(np.float32)
    return averaged, int(raw.shape[1])


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_partition(destination, partition, plan, engine, scalers, official_zips=None):
    study, _, runs, models, split, clip_key, averages, gallery_path = plan
    torch, np, device, encoder, retrieve = engine
    replay = partition == "validation_replay"
    ids = np.asarray(split["val_condition_indices"] if replay else range(N_GALLERY), dtype=np.int64)
    paths = split["val_paths"] if replay else split["test_paths"]
    prefix = "validation" if replay else "test"
    gallery = torch.from_numpy(load_gallery(np, gallery_path, clip_key, study, partition)).to(device)
    rows, repetitions = [], {}
    with tempfile.TemporaryDirectory(prefix=f".{partition}-", dir=destination.parent) as stage:
        stage = Path(stage)
        for subject in SUBJECTS:
            base_run = runs[subject, "G01"]
            if replay:
                raw = load_validation_eeg(np, averages[subject], base_run, ids)
                repetitions[subject] = base_run["manifest"]["development_eeg"]["repetitions"]
            else:
                raw, repetitions[subject] = load_official_eeg(np, official_zips[subject], base_run, study["base_config"])
            for grid, config in SETTINGS.items():
                run = runs[subject, grid]
                mean, std = scalers[subject, grid]
                eeg = ((raw - mean) / std).astype(np.float32, copy=False)
                require(np.isfinite(eeg).all(), f"Non-finite standardized EEG: sub-{subject:02d} {grid}")
                eeg = torch.from_numpy(eeg).to(device)
                pred_dir = Path("predictions") / run["name"]
                (stage / pred_dir).mkdir(parents=True)
                for model in (m for m in models if (m["subject"], m["grid_id"]) == (subject, grid)):
                    net = encoder(*SHAPE, width=study["base_config"]["eeg_width"], dropout=config["dropout"])
                    net.load_state_dict(load_checkpoint(torch, model), strict=True)
                    net = net.to(device)
                    metrics, ranks, scores = retrieve(net, eeg, gallery)
                    del net
                    suffix = "validation_replay" if replay else "test"
                    relative = pred_dir / f"{model['stem']}_{suffix}_predictions.npz"
                    np.savez_compressed(stage / relative, scores=scores, ranks=ranks,
                                        correct=np.arange(len(ids)), condition_indices=ids)
                    row = {key: model[key] for key in ("subject", "grid_id", "condition", "seed", "run_directory",
                                                      "protocol_key", "best_epoch", "checkpoint_sha256")}
                    row.update(partition=partition, grid_role=config["role"], scaler_sha256=run["scaler_sha256"],
                               prediction_path=relative.as_posix())
                    row.update({f"{prefix}_{m}": metrics[m] for m in METRICS})
                    if replay:
                        row.update({f"t3_validation_{m}": model["expected_metrics"][m] for m in METRICS})
                        row.update(check_replay(np, model, metrics, ranks, scores, ids))
                    rows.append(row)
                print(f"[{partition}] sub-{subject:02d} {grid} ({config['role']}) "
                      f"{len(rows)}/{len(models)} models", flush=True)

        failures = [r["prediction_path"] for r in rows if replay and not r["replay_match"]]
        require(len(rows) == len(models), "Evaluation did not cover all selected models.")
        write_csv(stage / "results_per_seed.csv", rows)
        means = []
        for grid, condition in product(SETTINGS, CONDITIONS):
            group = [r for r in rows if r["grid_id"] == grid and r["condition"] == condition]
            # Every subject contributes exactly three seeds, so the pooled mean weights subjects equally.
            means.append({"grid_id": grid, "grid_role": SETTINGS[grid]["role"], "condition": condition,
                          **{f"{prefix}_{m}": float(np.mean([r[f"{prefix}_{m}"] for r in group])) for m in METRICS}})
        write_csv(stage / "condition_summary.csv", means)
        summary = {
            "task_id": "T6", "partition": partition, "status": "replay_mismatch" if failures else "complete",
            "official_test_evaluated": not replay, "utc": datetime.now(timezone.utc).isoformat(),
            "study_key": STUDY, "t3_build_code_sha256": study["build_code_sha256"],
            "t3_backup_manifest_sha256": BACKUP_MANIFEST_SHA256, "t6_code_sha256": sha256(Path(__file__)),
            "subjects": list(SUBJECTS), "settings": SETTINGS, "conditions": list(CONDITIONS), "seeds": list(SEEDS),
            "base_config": study["base_config"], "contrasts": study["contrasts"],
            "selection_rule": study["checkpoint_rule"], "primary_metric": "MRR", "models": len(rows),
            "gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__), "precision": "torch.bfloat16",
            "openclip_cache_key": clip_key, "query_condition_indices": ids.tolist(), "gallery_paths": paths,
            "repetitions_by_subject": repetitions, "replay_abs_tolerance": REPLAY_ATOL if replay else None,
            "rank_reference_models": sum(m["reference"] is not None for m in models) if replay else None,
            "replay_mismatches": failures,
        }
        if not replay:
            summary["official_zip_sha256_by_subject"] = {
                s: runs[s, "G01"]["manifest"]["data_sources"][f"sub-{s:02d}.zip"]["sha256"] for s in SUBJECTS}
        write_json(stage / "evaluation_manifest.json", summary)
        stage.rename(destination)
    print(f"[{partition}] {summary['status']}: {destination}", flush=True)
    return summary


def run_t6(work_dir=None, t3_results=None, test_data_dir=None, *, check_only=False, run_official_test=False):
    if type(run_official_test) is not bool or (check_only and run_official_test):
        raise ValueError("Pass a boolean official-test flag; --check and --official-test are mutually exclusive.")
    work_dir = Path(work_dir or default_work_dir()).expanduser().resolve()
    t3_results = Path(t3_results or work_dir / "results").expanduser().resolve()
    metadata_dir = ROOT / "results"
    print(f"T6 | workspace {work_dir} | T3 artifacts {t3_results}", flush=True)
    print("G01 primary; G04 sensitivity | 5 subjects × 6 conditions × 3 seeds × 2 settings.", flush=True)
    plan = verify_artifacts(metadata_dir, t3_results, work_dir)
    if check_only:
        return {}

    import numpy as np
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use a CUDA GPU with BF16 support, preferably the T3 A100 environment.")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    study, files, runs, *_ = plan
    encoder, retrieve = load_t3_inference(metadata_dir, files, study["build_code_sha256"], torch, np, device,
                                          lambda: torch.autocast("cuda", dtype=torch.bfloat16))
    scalers = {key: load_scaler(np, run) for key, run in runs.items()}
    engine = torch, np, device, encoder, retrieve
    output_root = work_dir / "results" / "T6_general"
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    validation = output_root / f"validation_replay_{stamp}"
    summary = evaluate_partition(validation, "validation_replay", plan, engine, scalers)
    if summary["status"] != "complete":
        count = len(summary["replay_mismatches"])
        raise RuntimeError(f"Validation replay differs for {count} models. Inspect {validation / 'results_per_seed.csv'}.")
    paths = {"validation_replay": validation}
    if run_official_test:
        destination = output_root / f"official_test_{STUDY}"
        # The single published official evaluation is protected from concurrent writers and overwrites.
        with (output_root / f".official_test_{STUDY}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if destination.exists():
                raise FileExistsError(f"Official output already exists: {destination}")
            test_data = Path(test_data_dir or work_dir / "data").expanduser().resolve()
            official_zips = official_zip_paths(runs, test_data)
            evaluate_partition(destination, "official_test", plan, engine, scalers, official_zips)
            paths["official_test"] = destination
    else:
        print("Official test is OFF.", flush=True)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, help="Runtime work directory and T6 output root.")
    parser.add_argument("--t3-results", type=Path, help="Original T3 results directory (default: WORK_DIR/results).")
    parser.add_argument("--test-data-dir", type=Path, help="Verified subject ZIPs for official test (default: WORK_DIR/data).")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="Verify T3 files without inference or CUDA imports.")
    group.add_argument("--official-test", action="store_true", help="After joint protocol freezing, run test after validation replay passes.")
    args = parser.parse_args()
    try:
        run_t6(args.work_dir, args.t3_results, args.test_data_dir,
               check_only=args.check, run_official_test=args.official_test)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(status=1, message=f"T6: {error}\n")


if __name__ == "__main__":
    main()
