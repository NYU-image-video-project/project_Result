"""Run on the HPC: package the 200 validation images and their frozen CLIP features for T4.

Reads the T3 split manifest and the cached OpenCLIP image features in WORK_DIR, then writes a small zip
(about 10 MB) that tools/t4_error_analysis.py reads locally. THINGS images stay out of Git.

    python tools/t4_export_inputs.py --work-dir /scratch/$USER/eeg_project --out ~/t4_inputs.zip
"""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--study", default="5b6af37c64ba", help="T3 study key")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    work = args.work_dir.expanduser().resolve()
    results = work / "results"
    manifest = json.loads((results / "T3_general" / f"T3_{args.study}_backup_manifest.json").read_text())
    run_dir = results / manifest["run_directories"][0]
    split = json.loads((run_dir / "split_manifest.json").read_text())
    run_manifest = json.loads((run_dir / "manifest.json").read_text())
    n_train, n_val = len(split["train_paths"]), len(split["val_paths"])
    features_path = work / "cache" / f"clip_images_{run_manifest['image_feature_key'][:20]}.npz"
    with np.load(features_path, allow_pickle=False) as stored:
        features = stored["features"]
    # Cached order is train + validation + official test (see the shared-targets cell).
    val_features = features[n_train:n_train + n_val].astype(np.float32)
    assert val_features.shape == (n_val, 512) and np.allclose(np.linalg.norm(val_features, axis=1), 1, atol=2e-3)
    out = args.out.expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary_npz = out.with_suffix(".features.npz")
    np.savez_compressed(temporary_npz, features=val_features)
    records = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for index, relative in enumerate(split["val_paths"]):
            source = work / "data" / relative
            data = source.read_bytes()
            name = f"images/{index:03d}{source.suffix.lower()}"
            archive.writestr(name, data)
            records.append({"index": index, "file": name, "source": relative,
                            "concept": split["validation_concepts"][index], "sha256": hashlib.sha256(data).hexdigest()})
        archive.write(temporary_npz, "val_clip_features.npz")
        archive.writestr("inputs.json", json.dumps({
            "study": args.study, "run_directory": run_dir.name, "image_feature_key": run_manifest["image_feature_key"],
            "validation_condition_indices": split["val_condition_indices"], "images": records}, indent=2))
    temporary_npz.unlink()
    print(f"Wrote {out} with {n_val} images and CLIP features {val_features.shape}")


if __name__ == "__main__":
    main()
