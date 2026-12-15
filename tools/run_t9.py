"""Run the T2 and T3 validation-only MLP ablations from the verified archives."""

import argparse
import ast
import csv
import fcntl
import hashlib
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from run_t6 import (
    BACKUP_MANIFEST_SHA256, CONDITIONS, METRICS, N_DEVELOPMENT, N_GALLERY, N_TRAIN,
    SEEDS, SETTINGS, SHAPE, STUDY, cache_name, default_work_dir, load_scaler,
    read_json, require, sha256, t3_digest, verify_file, write_json,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_RESULTS = Path("/home/hw3961/EEG_project/results")
CONDITION_TARGETS = {
    "image_only": [["image", 1.0]],
    "caption_only": [["caption", 1.0]],
    "joint_caption": [["image", 0.5], ["caption", 0.5]],
    "joint_class": [["image", 0.5], ["class", 0.5]],
    "caption_only_blip2": [["caption_blip2", 1.0]],
    "joint_caption_blip2": [["image", 0.5], ["caption_blip2", 0.5]],
}


@dataclass(frozen=True)
class SourceStudy:
    task: str
    study_id: str
    prefix: str
    subjects: tuple
    backup_sha256: str

    @property
    def general(self):
        return Path(f"{self.task}_general")

    @property
    def archive(self):
        return self.general / "_archive" / self.study_id

    @property
    def conditions(self):
        return CONDITIONS if self.task == "T3" else CONDITIONS[:4]


SOURCES = (
    SourceStudy("T2", "2cd003b6b7db", "T2_2cd003b6b7db", (1,),
                "9c593fe42b5851027498bc48d132358b863aa65cf337efe8fda7a82798dd2982"),
    SourceStudy("T2", "b42f1061a87e", "T2_confirm_b42f1061a87e", (2, 3, 4, 5),
                "920e8ca3b5722366fa080f887b0f8c1fd13ea430a923e8970ae866524c4d4517"),
    SourceStudy("T3", STUDY, f"T3_{STUDY}", (1, 2, 3, 4, 5), BACKUP_MANIFEST_SHA256),
)


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    write_json(temporary, value)
    temporary.replace(path)


def archived_files(source, locate):
    relative = source.general / f"{source.prefix}_backup_manifest.json"
    path = locate(relative, {"sha256": source.backup_sha256})
    manifest = read_json(path)
    require(manifest["status"] == "complete" and manifest["study_key"] == source.study_id
            and manifest["official_test_evaluated"] is False, f"Invalid source archive: {path}")
    return {row["path"]: row for row in manifest["files"]}


def artifact(relative, record, results_dirs, extra_paths=()):
    expected_size = record.get("bytes")
    candidates = list(dict.fromkeys([*(root / relative for root in results_dirs), *extra_paths]))
    for path in candidates:
        if (path.is_file() and (expected_size is None or path.stat().st_size == expected_size)
                and sha256(path) == record["sha256"]):
            return path
    searched = "\n  ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"No size/SHA-256 match for {relative}. Restore its original archive.\n  {searched}")


def copy_missing_results(source, destination):
    """Merge a results tree into the workspace without replacing existing entries."""
    require(source not in destination.parents and destination not in source.parents,
            f"Source and destination results directories overlap: {source}, {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    print(f"Copying the results tree from {source} to {destination}", flush=True)
    copied = 0

    def raise_walk_error(error):
        raise error

    with (destination / ".t9-copy.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with tempfile.TemporaryDirectory(prefix=".t9-copy-", dir=destination) as temporary_dir:
            temporary = Path(temporary_dir) / "artifact"
            for folder, directories, files in os.walk(source, onerror=raise_walk_error):
                source_folder = Path(folder)
                target_folder = destination / source_folder.relative_to(source)
                if target_folder.is_symlink() or (target_folder.exists() and not target_folder.is_dir()):
                    directories.clear()
                    continue
                target_folder.mkdir(exist_ok=True)
                links = [name for name in directories if (source_folder / name).is_symlink()]
                directories[:] = [name for name in directories if name not in links]
                for name in (*files, *links):
                    original, target = source_folder / name, target_folder / name
                    if target.exists() or target.is_symlink():
                        continue
                    try:
                        if original.is_symlink():
                            target.symlink_to(original.readlink())
                        else:
                            shutil.copy2(original, temporary)
                            os.link(temporary, target)  # publish the complete copy without overwriting a concurrent writer
                        copied += 1
                    except FileExistsError:
                        pass
                    finally:
                        temporary.unlink(missing_ok=True)
    print(f"Copied {copied} missing entries into {destination}", flush=True)


def load_source_plan(source, subjects, grids, locate, cache_dirs):
    files = archived_files(source, locate)

    def required_file(relative, extra_paths=()):
        return locate(relative, files[relative.as_posix()], extra_paths)

    results_csv = required_file(source.general / f"{source.prefix}_results_per_seed.csv")
    with results_csv.open(encoding="utf-8", newline="") as stream:
        rows = {}
        for row in csv.DictReader(stream):
            key = (int(row["subject"]), row["grid_id"], row["condition"], int(row["seed"]))
            require(key not in rows, f"Duplicate source fit in {results_csv}: {key}")
            rows[key] = row

    def cached(name):
        return required_file(source.archive / "cache" / name, tuple(directory / name for directory in cache_dirs))

    plans = {}
    reference = None
    for subject, grid in product(subjects, grids):
        cnn_rows = {(condition, seed): rows[subject, grid, condition, seed]
                    for condition, seed in product(source.conditions, SEEDS)}
        names = {row["run_directory"] for row in cnn_rows.values()}
        require(len(names) == 1, f"Multiple source runs for sub-{subject:02d} {grid}.")
        name = names.pop()
        require(Path(name).name == name and name not in ("", ".", ".."), f"Invalid run name: {name}")
        folder = Path(name)
        manifest = read_json(required_file(folder / "manifest.json"))
        split = read_json(required_file(folder / "split_manifest.json"))
        config = manifest["config"]
        require(manifest["study_key"] == source.study_id and manifest["grid_id"] == grid
                and tuple(manifest["conditions"]) == source.conditions and tuple(config["seeds"]) == SEEDS
                and config["encoder"] == "cnn" and config["subject"] == split["subject"] == subject
                and manifest["runtime"]["precision"] == "torch.bfloat16"
                and all(config[k] == SETTINGS[grid][k] for k in ("dropout", "weight_decay"))
                and manifest["split_key"] == t3_digest(split), f"Source protocol differs in {name}.")
        if source.task == "T3":
            require(manifest["condition_targets"] == CONDITION_TARGETS, f"T3 supervision differs in {name}.")
        protocol_key = t3_digest(manifest)
        feature_keys = {key: manifest[key] for key in manifest if key.endswith("feature_key")}
        shared = ({k: v for k, v in split.items() if k != "subject"}, feature_keys)
        if reference is None:
            reference = shared
        require(shared == reference, f"Split or gallery differs within {source.study_id}: {name}.")

        predictions = {}
        for (condition, seed), row in cnn_rows.items():
            require(row["protocol_key"] == protocol_key, f"CNN row differs in {name}: {condition} {seed}.")
            relative = folder / f"{condition}_seed_{seed}_validation_predictions.npz"
            predictions[condition, seed] = required_file(relative)
        plans[subject, grid] = {
            "name": name, "manifest": manifest, "split": split, "protocol_key": protocol_key,
            "scaler": required_file(folder / "eeg_scaler.npz"),
            "eeg_name": cache_name(manifest), "cnn_rows": cnn_rows, "predictions": predictions,
        }

    eeg_paths = {name: cached(name) for name in sorted({run["eeg_name"] for run in plans.values()})}
    split, feature_keys = reference
    features = {key: cached(f"{'clip_images' if key == 'image_feature_key' else 'clip_text'}_{value[:20]}.npz")
                for key, value in feature_keys.items()}
    return plans, split, feature_keys, features, eeg_paths


def resolve_source_plans(work_dir, source_results_dir, stages, t2_subjects, grids, check_only):
    scratch_results = (work_dir / "results").resolve()
    override = source_results_dir or os.environ.get("EEG_PROJECT_RESULTS_DIR")
    fallback = Path(override or DEFAULT_SOURCE_RESULTS).expanduser().resolve()
    results_dirs = tuple(dict.fromkeys((scratch_results, fallback, ROOT / "results")))
    cache_dirs = tuple(dict.fromkeys((*(root.parent / "cache" for root in results_dirs), work_dir / "cache")))
    print(f"T9 | workspace {work_dir} | source search order: {', '.join(map(str, results_dirs))}", flush=True)

    selected = []
    for source in SOURCES:
        if source.task in stages:
            subjects = tuple(s for s in source.subjects if source.task == "T3" or s in t2_subjects)
            if subjects:
                selected.append((source, subjects))

    def find_plans():
        from_fallback = set()

        def locate(relative, record, extra_paths=()):
            path = artifact(relative, record, results_dirs, extra_paths)
            if fallback != scratch_results and fallback in path.parents:
                from_fallback.add(path)
            return path

        # The verified T3 encoder is shared by both stages, including a T2-only run.
        t3 = SOURCES[-1]
        files = archived_files(t3, locate)
        notebook = t3.archive / "source" / "project_ver5-T3.ipynb"
        training_source = locate(notebook, files[notebook.as_posix()])
        plans = [(source, subjects, load_source_plan(source, subjects, grids, locate, cache_dirs))
                 for source, subjects in selected]
        return plans, training_source, from_fallback

    source_plans, training_source, from_fallback = find_plans()
    if not from_fallback:
        return source_plans, training_source
    if check_only:
        print(f"Check only: Run All would copy the entire results tree from {fallback} to {scratch_results}.", flush=True)
        return source_plans, training_source

    copy_missing_results(fallback, scratch_results)
    source_plans, training_source, remaining = find_plans()  # verify staged scratch files
    if remaining:
        print(f"Kept existing scratch entries. Reading {len(remaining)} verified inputs from {fallback} "
              "because the corresponding scratch copies differ.", flush=True)
    return source_plans, training_source


def load_targets(np, split, feature_keys, paths):
    train_ids = np.asarray(split["train_condition_indices"], dtype=np.int64)
    val_ids = np.asarray(split["val_condition_indices"], dtype=np.int64)
    ordered = np.concatenate((train_ids, val_ids))
    require(train_ids.shape == (N_TRAIN,) and val_ids.shape == (N_GALLERY,)
            and len(np.unique(ordered)) == len(ordered) and np.all((ordered >= 0) & (ordered < N_DEVELOPMENT))
            and len(split["train_concepts"]) == N_TRAIN, "Invalid source development split.")

    def read_features(key, arrays):
        with np.load(paths[key], allow_pickle=False) as stored:
            identity = json.loads(str(stored["identity"]))
            require(t3_digest(identity) == feature_keys[key], f"Feature identity differs: {paths[key]}")
            features = [stored[name] for name in arrays]
        return identity, features

    _, [images] = read_features("image_feature_key", ("features",))
    require(images.shape == (N_TRAIN + 2 * N_GALLERY, 512), "Unexpected ordered image feature shape.")
    image_train = images[:N_TRAIN].copy()
    gallery = images[N_TRAIN:N_TRAIN + N_GALLERY].copy()
    text, [captions, classes] = read_features("text_feature_key", ("caption", "class_prompt"))
    targets = {"image": image_train, "caption": captions, "class": classes}

    def text_identities(strings):
        require(len(strings) == N_TRAIN, "Text targets do not align with the training split.")
        return np.unique(strings, return_inverse=True)[1].reshape(-1)

    def caption_identities(strings):
        return text_identities([" ".join(value.casefold().split()) for value in strings])

    identities = {"image": np.arange(N_TRAIN), "caption": caption_identities(text["captions"]),
                  "class": text_identities(text["class_prompts"])}
    if "blip2_text_feature_key" in feature_keys:
        blip2, [targets["caption_blip2"]] = read_features("blip2_text_feature_key", ("caption",))
        identities["caption_blip2"] = caption_identities(blip2["captions"])
    for name, array in {**targets, "validation_gallery": gallery}.items():
        count = N_GALLERY if name == "validation_gallery" else N_TRAIN
        require(array.shape == (count, 512) and array.dtype == np.float32 and np.isfinite(array).all()
                and np.allclose(np.linalg.norm(array, axis=1), 1.0, atol=2e-3), f"Invalid features: {name}.")
    return train_ids, val_ids, targets, identities, gallery


def prepare_eeg(np, run, path, train_ids, val_ids):
    manifest = run["manifest"]
    with np.load(path, allow_pickle=False) as data:
        eeg = data["eeg"]
        require(eeg.shape == (N_DEVELOPMENT, *SHAPE) and eeg.dtype == np.float32
                and json.loads(str(data["info"])) == manifest["development_eeg"]
                and np.array_equal(data["channels"], manifest["channels"])
                and np.array_equal(data["times"], manifest["times"]), f"EEG cache metadata differ: {path}")
    mean, std = load_scaler(np, run)
    train = (eeg[train_ids] - mean) / std
    val = (eeg[val_ids] - mean) / std
    require(np.isfinite(train).all() and np.isfinite(val).all(), f"Non-finite scaled EEG: {path}")
    return train, val


def source_ranks(np, run, val_ids):
    correct = np.arange(len(val_ids))
    ranks_by_fit = {}
    for key, path in run["predictions"].items():
        with np.load(path, allow_pickle=False) as stored:
            scores, ranks = stored["scores"], stored["ranks"]
            require(np.array_equal(stored["condition_indices"], val_ids)
                    and np.array_equal(stored["correct"], correct) and scores.shape == (len(val_ids), len(val_ids))
                    and np.isfinite(scores).all() and ranks.shape == correct.shape, f"Invalid CNN validation file: {path}")
        recomputed = (np.argsort(-scores, axis=1, kind="stable") == correct[:, None]).argmax(axis=1) + 1
        require(np.array_equal(ranks, recomputed), f"Stored CNN ranks differ: {path}")
        metrics = (np.mean(ranks == 1), np.mean(ranks <= 5), np.mean(1.0 / ranks))
        row = run["cnn_rows"][key]
        require(all(math.isclose(value, float(row[f"validation_{metric}"]), rel_tol=0, abs_tol=1e-12)
                    for metric, value in zip(METRICS, metrics)), f"CNN metrics differ from ranks: {path}")
        ranks_by_fit[key] = ranks
    return ranks_by_fit


def load_training_definitions(notebook_path):
    # T2 and T3 used the same MLP definition, sampler, contrastive loss and retrieval code.
    cells = {cell["id"]: "".join(cell["source"]) for cell in read_json(notebook_path)["cells"]}
    definitions = [("gpu", "set_seed"), ("eeg-loader", "initial_state_digest"),
                   ("train-subject", "TrainingProgress")]
    excerpts = [cells["encoder"]]
    for cell_id, name in definitions:
        body = ast.parse(cells[cell_id]).body
        [node] = [node for node in body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == name]
        excerpts.append(ast.get_source_segment(cells[cell_id], node))
    return compile("\n\n".join(excerpts), str(notebook_path), "exec")


def train_fit(torch, np, engine, tensors, fit_dir, label, condition, seed, val_ids, cnn_ranks, progress):
    config = engine["CFG"]
    device = engine["device"]
    train, validation, gallery, concepts, targets, identities = tensors
    engine["set_seed"](seed)
    model = engine["make_encoder"](*SHAPE)
    initial_hash = engine["initial_state_digest"](model.state_dict())
    engine["set_seed"](seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"], eta_min=config["min_lr"])
    alignment = engine["multi_positive_contrastive"]
    retrieve = engine["image_retrieval"]
    best_score, stale_checks = (-math.inf, -math.inf), 0
    checkpoint = fit_dir / "best.pt"
    history_file = fit_dir / "history.csv"
    torch.cuda.synchronize()
    started = time.perf_counter()
    with history_file.open("w", encoding="utf-8", newline="") as stream, \
            engine["TrainingProgress"](total=config["epochs"], desc=label) as bar:
        history = csv.DictWriter(stream, fieldnames=["epoch", "loss", "lr", *METRICS])
        history.writeheader()
        displayed_metrics = {}
        for epoch in range(1, config["epochs"] + 1):
            model.train()
            running = torch.zeros(2, device=device)
            lr = optimizer.param_groups[0]["lr"]
            for batch in engine["concept_unique_batches"](concepts, config["batch_size"], seed, epoch):
                indices = torch.as_tensor(batch, dtype=torch.long, device=device)
                optimizer.zero_grad(set_to_none=True)
                with engine["amp_context"]():
                    embedding = model(train[indices])
                    loss = sum(weight * alignment(embedding, targets[kind][indices], identities[kind][indices])
                               for kind, weight in CONDITION_TARGETS[condition])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
                optimizer.step()
                running[0] += loss.detach() * len(batch)
                running[1] += len(batch)
            loss_total, count = running.cpu().tolist()
            require(int(count) == len(train) and math.isfinite(loss_total), f"Invalid training epoch: {label} {epoch}")
            mean_loss = loss_total / count
            scheduler.step()
            metrics = {}
            evaluate = epoch % config["eval_every"] == 0 or epoch == config["epochs"]
            if evaluate:
                metrics, _, _ = retrieve(model, validation, gallery)
                score = (metrics["R@1"], metrics["MRR"])
                if score > best_score:
                    best_score, stale_checks = score, 0
                    selected_epoch, selected_metrics = epoch, metrics
                    temporary = checkpoint.with_suffix(".pt.tmp")
                    torch.save({"model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                                "epoch": epoch, "validation": metrics, "condition": condition, "seed": seed}, temporary)
                    temporary.replace(checkpoint)
                else:
                    stale_checks += 1
                displayed_metrics = {"val_epoch": epoch, **{key: f"{value:.4f}" for key, value in metrics.items()}}
            history.writerow({"epoch": epoch, "loss": mean_loss, "lr": lr, **metrics})
            stream.flush()
            progress(epoch, mean_loss)
            bar.set_postfix({"loss": f"{mean_loss:.4f}", **displayed_metrics}, refresh=False)
            bar.update(1)
            if evaluate and epoch >= config["min_epochs"] and stale_checks >= config["patience_checks"]:
                break
    elapsed = time.perf_counter() - started
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state"])
    metrics, ranks, scores = retrieve(model, validation, gallery)
    require(all(math.isclose(metrics[m], selected_metrics[m], rel_tol=0, abs_tol=1e-6) for m in METRICS),
            f"Selected checkpoint validation did not replay: {label}")
    np.savez_compressed(fit_dir / "validation_predictions.npz", scores=scores, ranks=ranks,
                        correct=np.arange(len(val_ids)), condition_indices=val_ids, cnn_ranks=cnn_ranks)
    return {"best_epoch": selected_epoch, "epochs_completed": epoch, "training_seconds": elapsed,
            "parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "initial_state_sha256": initial_hash, **{f"mlp_{m}": metrics[m] for m in METRICS}}


def completed_fit(fit_dir, identity):
    done = fit_dir / "complete.json"
    if not done.exists():
        return None
    try:
        record = read_json(done)
        require(record["identity"] == identity, f"Fit identity differs: {done}")
        for name in ("best.pt", "history.csv", "validation_predictions.npz"):
            verify_file(fit_dir / name, record["files"][name])
        return record["result"]
    except (OSError, ValueError, KeyError):
        done.unlink()
        return None


def summarize(pd, rows, output):
    table = pd.DataFrame(rows)
    metrics = [f"{kind}_{m}" for kind in ("cnn", "mlp") for m in METRICS]
    image = table.loc[table["condition"] == "image_only", ["subject", "seed", *metrics]]
    table = table.merge(image, on=["subject", "seed"], suffixes=("", "_image_only"), validate="many_to_one")
    fields = list(metrics)
    for m in METRICS:
        table[f"mlp_minus_cnn_{m}"] = table[f"mlp_{m}"] - table[f"cnn_{m}"]
        for kind in ("cnn", "mlp"):
            table[f"{kind}_effect_vs_image_only_{m}"] = table[f"{kind}_{m}"] - table[f"{kind}_{m}_image_only"]
        table[f"effect_difference_{m}"] = table[f"mlp_effect_vs_image_only_{m}"] - table[f"cnn_effect_vs_image_only_{m}"]
        fields.extend([f"mlp_minus_cnn_{m}", f"cnn_effect_vs_image_only_{m}",
                       f"mlp_effect_vs_image_only_{m}", f"effect_difference_{m}"])
    table.to_csv(output / "paired_per_seed.csv", index=False)
    by_subject = table.groupby(["subject", "condition"], sort=False, as_index=False)[fields].mean()
    by_subject.to_csv(output / "paired_by_subject.csv", index=False)
    summary = by_subject.groupby("condition", sort=False)[fields].mean()
    summary.insert(0, "subjects", by_subject.groupby("condition")["subject"].nunique())
    summary.to_csv(output / "condition_summary.csv")


def run_group(source, subjects, grid, plans, data, eeg_paths, cnn_ranks, engine, runtime, output_root, np, pd, torch):
    train_ids, val_ids, targets, identities, gallery = data
    manifest = {
        "task_id": "T9", "partition": "validation", "source_task": source.task,
        "source_study": source.study_id, "source_backup_sha256": source.backup_sha256,
        "training_definitions_study": STUDY, "training_definitions_backup_sha256": BACKUP_MANIFEST_SHA256,
        "runner_sha256": sha256(Path(__file__)), "subjects": list(subjects), "conditions": list(source.conditions),
        "seeds": list(SEEDS), "grid_id": grid, "encoder": "mlp", "runtime": runtime,
        "cnn_runtime": plans[subjects[0], grid]["manifest"]["runtime"],
        "source_protocols": {str(subject): plans[subject, grid]["protocol_key"] for subject in subjects},
        "source_config": {k: v for k, v in plans[subjects[0], grid]["manifest"]["config"].items() if k != "subject"},
        "official_test_evaluated": False,
    }
    run_key = t3_digest(manifest)
    output = output_root / f"{source.task}_{source.study_id}_{grid}_{run_key[:12]}"
    output.mkdir(parents=True, exist_ok=True)
    device = engine["device"]
    tensors = {name: torch.from_numpy(array).to(device) for name, array in targets.items()}
    ids = {name: torch.from_numpy(array).to(device) for name, array in identities.items()}
    gallery_tensor = torch.from_numpy(gallery).to(device)
    rows = []
    total_fits = len(subjects) * len(SEEDS) * len(source.conditions)
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic_json(output / "study_manifest.json", {**manifest, "status": "running", "expected_fits": total_fits})
        for subject in subjects:
            run = plans[subject, grid]
            engine["CFG"] = {**run["manifest"]["config"], "encoder": "mlp"}
            training, validation = prepare_eeg(np, run, eeg_paths[run["eeg_name"]], train_ids, val_ids)
            fit_tensors = (torch.from_numpy(training).to(device), torch.from_numpy(validation).to(device),
                           gallery_tensor, run["split"]["train_concepts"], tensors, ids)
            for seed, condition in product(SEEDS, source.conditions):
                fit_dir = output / f"sub-{subject:02d}" / f"{condition}_seed_{seed}"
                fit_dir.mkdir(parents=True, exist_ok=True)
                identity = {"run_key": run_key, "subject": subject, "condition": condition, "seed": seed}
                label = (f"T9 / {source.task} {grid} | fit {len(rows) + 1}/{total_fits} | "
                         f"sub-{subject:02d} | {condition} | seed {seed}")

                def report_progress(epoch, loss):
                    atomic_json(output / "progress.json", {**identity, "status": "training", "label": label,
                                "epoch": epoch, "max_epochs": engine["CFG"]["epochs"], "loss": loss,
                                "fits_completed": len(rows), "total_fits": total_fits})

                result = completed_fit(fit_dir, identity)
                if result is None:
                    report_progress(0, None)
                    result = train_fit(torch, np, engine, fit_tensors, fit_dir, label, condition, seed, val_ids,
                                       cnn_ranks[subject, grid][condition, seed], report_progress)
                    artifacts = {name: {"bytes": (fit_dir / name).stat().st_size, "sha256": sha256(fit_dir / name)}
                                 for name in ("best.pt", "history.csv", "validation_predictions.npz")}
                    atomic_json(fit_dir / "complete.json", {"identity": identity, "files": artifacts, "result": result})
                else:
                    print(f"[{label}] reused", flush=True)
                source_row = run["cnn_rows"][condition, seed]
                rows.append({"subject": subject, "grid_id": grid, "condition": condition, "seed": seed,
                             "cnn_run_directory": run["name"], "cnn_best_epoch": int(source_row["best_epoch"]),
                             "cnn_parameter_count": run["manifest"]["parameter_count"],
                             **{f"cnn_{m}": float(source_row[f"validation_{m}"]) for m in METRICS}, **result,
                             "mlp_prediction_path": (fit_dir / "validation_predictions.npz").relative_to(output).as_posix()})
        summarize(pd, rows, output)
        atomic_json(output / "study_manifest.json", {**manifest, "status": "complete", "fits_completed": len(rows)})
        atomic_json(output / "progress.json", {"status": "complete", "fits_completed": len(rows), "total_fits": total_fits})
    print(f"[{source.task} {grid}] {len(rows)} completed fits: {output}", flush=True)
    return output


def run_t9(work_dir=None, source_results_dir=None, *, stages=("T2", "T3"), t2_subjects=(1,),
           grids=("G01",), check_only=False):
    """Verify inputs first, then run each selected validation ablation independently."""
    import numpy as np

    stages, t2_subjects, grids = tuple(stages), tuple(t2_subjects), tuple(grids)
    for name, selected, valid in (("stages", stages, ("T2", "T3")), ("T2 subjects", t2_subjects, range(1, 6)),
                                  ("grids", grids, SETTINGS)):
        require(selected and len(set(selected)) == len(selected) and all(value in valid for value in selected),
                f"Choose unique {name} from {list(valid)}.")
    work_dir = Path(work_dir or default_work_dir()).expanduser().resolve()
    source_plans, training_source = resolve_source_plans(work_dir, source_results_dir, stages, t2_subjects, grids, check_only)
    definitions = load_training_definitions(training_source)
    prepared = []
    for source, subjects, plan in source_plans:
        print(f"Checking {source.task} {source.study_id} | subjects {subjects} | {', '.join(grids)}", flush=True)
        plans, split, keys, feature_paths, eeg_paths = plan
        data = load_targets(np, split, keys, feature_paths)
        train_ids, val_ids, *_ = data
        references = {}
        for key, run in plans.items():
            prepare_eeg(np, run, eeg_paths[run["eeg_name"]], train_ids, val_ids)
            references[key] = source_ranks(np, run, val_ids)
        count = len(plans) * len(source.conditions) * len(SEEDS)
        print(f"Verified {count} paired fits for {source.task} {source.study_id}.", flush=True)
        if not check_only:
            prepared.append((source, subjects, plans, data, eeg_paths, references))
    if check_only:
        return []

    import pandas as pd
    import torch
    from IPython import get_ipython
    from IPython.display import display
    from tqdm import tqdm

    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            and torch.cuda.get_device_capability()[0] >= 8, "Connect to a BF16 CUDA GPU (e.g. A100 or L4).")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.backends.cuda.matmul.allow_tf32 = True
    runtime = {"gpu": torch.cuda.get_device_name(device), "precision": "torch.bfloat16", "python": sys.version,
               "torch": str(torch.__version__), "cuda": torch.version.cuda, "numpy": np.__version__}
    engine = {"__name__": __name__, "torch": torch, "nn": torch.nn, "F": torch.nn.functional, "np": np, "device": device,
              "amp_context": lambda: torch.autocast("cuda", dtype=torch.bfloat16), "sys": sys,
              "tqdm": tqdm, "get_ipython": get_ipython, "display": display, "random": random, "hashlib": hashlib}
    exec(definitions, engine)
    output_root = work_dir / "results" / "T9_general"
    return [run_group(source, subjects, grid, plans, data, eeg_paths, references, engine, runtime,
                      output_root, np, pd, torch)
            for source, subjects, plans, data, eeg_paths, references in prepared for grid in grids]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--source-results", type=Path, help="Fallback results tree to copy when the workspace has missing inputs.")
    parser.add_argument("--stages", nargs="+", choices=("T2", "T3"), default=("T2", "T3"))
    parser.add_argument("--t2-subjects", nargs="+", type=int, choices=range(1, 6), default=(1,))
    parser.add_argument("--grids", nargs="+", choices=tuple(SETTINGS), default=("G01",))
    parser.add_argument("--check", action="store_true", help="Verify code and inputs without copying files or using a GPU.")
    args = parser.parse_args()
    try:
        run_t9(args.work_dir, args.source_results, stages=args.stages, t2_subjects=args.t2_subjects,
               grids=args.grids, check_only=args.check)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"T9: {error}\n")


if __name__ == "__main__":
    main()
