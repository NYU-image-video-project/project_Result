"""T4: what do EEG retrieval errors have in common with the viewed image?

Inputs: T3 per-query predictions (local NPZ), the 200 validation images and their CLIP features exported by
tools/t4_export_inputs.py, and the official THINGS category tables (downloaded and SHA-256 checked).

Pairwise similarities between validation images:
  colour  HSV histogram intersection (18x3x3 bins)        low level
  shape   HOG cosine (gradient orientations, 8x8 cells)   low level
  layout  correlation of 32x32 grayscale thumbnails       low level
  border  -distance between mean border colours            low level, exploratory
  clip    cosine of frozen OpenCLIP image features         target space of the encoder (reference)
  cat27 / cat53  same official THINGS category (pairs with an unlabelled concept are excluded)

Analysis A (planned): for every Rank-1 error, similarity(query, retrieved) minus the mean similarity of the
query to all 199 wrong gallery images, i.e. the expected value for a random wrong pick.
Analysis B: Spearman correlation, over the 199 wrong gallery images, between the model's scores and each
similarity; condition differences against image_only show whether language targets shift the confusions.
Analysis C: per-query multiple regression of the standardized scores on standardized CLIP, colour, shape,
border and cat27 similarity (queries with a category label; unlabelled distractors dropped), asking whether
colour and category still predict confusions once CLIP similarity is held fixed.
Seeds are averaged within subject before inference; intervals come from the T5 crossed (subject x query)
bootstrap with the same decision rule (bootstrap and subject t-test both significant after Holm).

    python tools/t4_error_analysis.py --study 5b6af37c64ba --inputs <unzipped t4_inputs> --things-meta <dir>
"""
import argparse
import hashlib
import json
import math
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t5_statistics import CrossedBootstrap, holm, t_quantile_975, t_two_sided_p  # noqa: E402

VERSION = "t4-error-analysis-v1"
THINGS_FILES = {  # Official THINGS database files (osf.io/jum2f), pinned by SHA-256.
    "concepts-metadata_things.tsv": ("https://osf.io/download/um6a9/",
                                     "3f05b6b748d1e1b685e15130d2487bff63f86e1f4da94a2a5d9e7dec073a48eb"),
    "category27_manual.tsv": ("https://osf.io/download/5mvxh/",
                              "1530a3d042706c2b1f1f1975143147131f8d52b31c24cf8869da2c075cc62d6d"),
    "category53_wide-format.tsv": ("https://osf.io/download/pa9ry/", None),
}
FEATURES = ["colour", "shape", "layout", "border", "clip", "cat27", "cat53"]
REGRESSORS = ["clip", "colour", "shape", "border", "cat27"]
LOW_LEVEL = ["colour", "shape", "layout", "border"]


# ---------------------------------------------------------------- inputs
def things_categories(meta_dir, concepts):
    meta_dir.mkdir(parents=True, exist_ok=True)
    for name, (url, sha) in THINGS_FILES.items():
        path = meta_dir / name
        if not path.is_file():
            request = urllib.request.Request(url, headers={"User-Agent": "EEG-course-project"})
            with urllib.request.urlopen(request, timeout=120) as response:
                path.write_bytes(response.read())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha is not None and digest != sha:
            raise ValueError(f"{name}: SHA-256 {digest} differs from the pinned official file.")
    meta = pd.read_csv(meta_dir / "concepts-metadata_things.tsv", sep="\t")
    cat27 = pd.read_csv(meta_dir / "category27_manual.tsv", sep="\t")
    cat53 = pd.read_csv(meta_dir / "category53_wide-format.tsv", sep="\t").set_index("uniqueID")
    if len(meta) != len(cat27):
        raise ValueError("category27 rows must align with the THINGS concept list.")
    labels27 = {uid: frozenset(c for c in cat27.columns if row[c] == 1) for uid, (_, row) in zip(meta["uniqueID"], cat27.iterrows())}
    columns53 = [c for c in cat53.columns if c != "Word"]
    labels53 = {uid: frozenset(c for c in columns53 if row[c] == 1) for uid, row in cat53.iterrows()}
    names = [concept.split("_", 1)[1] for concept in concepts]
    missing = [n for n in names if n not in labels27 or n not in labels53]
    if missing:
        raise ValueError(f"Concepts missing from THINGS tables: {missing[:5]}")
    return [labels27[n] for n in names], [labels53[n] for n in names]


def load_images(inputs_dir):
    record = json.loads((inputs_dir / "inputs.json").read_text(encoding="utf-8"))
    images = []
    for item in record["images"]:
        path = inputs_dir / item["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"{path.name}: checksum differs from inputs.json")
        with Image.open(path) as image:
            images.append(image.convert("RGB").resize((224, 224), Image.BICUBIC))
    with np.load(inputs_dir / "val_clip_features.npz") as stored:
        clip = stored["features"].astype(np.float64)
    return record, images, clip


# ---------------------------------------------------------------- image descriptors
def hsv_histogram(image):
    hsv = np.asarray(image.convert("HSV"), dtype=np.int64)
    h = np.minimum(hsv[..., 0] * 18 // 256, 17)
    s = np.minimum(hsv[..., 1] * 3 // 256, 2)
    v = np.minimum(hsv[..., 2] * 3 // 256, 2)
    counts = np.bincount((h * 9 + s * 3 + v).ravel(), minlength=162).astype(float)
    return counts / counts.sum()


def hog(image, size=128, cell=16, bins=9):
    gray = np.asarray(image.convert("L").resize((size, size), Image.BILINEAR), dtype=float) / 255.0
    gy, gx = np.gradient(gray)
    magnitude = np.hypot(gx, gy)
    angle = np.mod(np.degrees(np.arctan2(gy, gx)), 180.0)  # unsigned orientation
    index = np.minimum((angle / (180.0 / bins)).astype(int), bins - 1)
    cells = size // cell
    descriptor = np.zeros((cells, cells, bins))
    for i in range(cells):
        for j in range(cells):
            block = (slice(i * cell, (i + 1) * cell), slice(j * cell, (j + 1) * cell))
            descriptor[i, j] = np.bincount(index[block].ravel(), weights=magnitude[block].ravel(), minlength=bins)
    descriptor /= np.linalg.norm(descriptor, axis=2, keepdims=True) + 1e-8  # per-cell normalisation
    flat = descriptor.ravel()
    return flat / (np.linalg.norm(flat) + 1e-12)


def thumbnail(image):
    gray = np.asarray(image.convert("L").resize((32, 32), Image.BILINEAR), dtype=float).ravel()
    gray -= gray.mean()
    return gray / (np.linalg.norm(gray) + 1e-12)


def border_colour(image, fraction=0.12):
    rgb = np.asarray(image, dtype=float) / 255.0
    k = int(round(rgb.shape[0] * fraction))
    mask = np.zeros(rgb.shape[:2], bool)
    mask[:k], mask[-k:], mask[:, :k], mask[:, -k:] = True, True, True, True
    return rgb[mask].mean(axis=0)


def similarity_matrices(images, clip, labels27, labels53):
    hist = np.stack([hsv_histogram(im) for im in images])
    colour = np.minimum(hist[:, None, :], hist[None, :, :]).sum(axis=2)
    shapes = np.stack([hog(im) for im in images])
    thumbs = np.stack([thumbnail(im) for im in images])
    borders = np.stack([border_colour(im) for im in images])
    n = len(images)

    def same(labels):
        out = np.full((n, n), np.nan)
        for i in range(n):
            for j in range(n):
                if labels[i] and labels[j]:
                    out[i, j] = float(bool(labels[i] & labels[j]))
        return out

    return {"colour": colour, "shape": shapes @ shapes.T, "layout": thumbs @ thumbs.T,
            "border": -np.linalg.norm(borders[:, None] - borders[None], axis=2), "clip": clip @ clip.T,
            "cat27": same(labels27), "cat53": same(labels53)}


# ---------------------------------------------------------------- predictions
def load_predictions(results_dir, study, suffix):
    general = results_dir / "T3_general"
    records = pd.read_csv(general / f"T3_{study}_results_per_seed.csv")
    manifest = json.loads((general / f"T3_{study}_t3_manifest.json").read_text(encoding="utf-8"))
    scores = {}
    for row in records.itertuples(index=False):
        path = results_dir / row.run_directory / f"{row.condition}_seed_{row.seed}_{suffix}.npz"
        with np.load(path) as stored:
            matrix, ranks = stored["scores"].astype(np.float64), stored["ranks"]
        top1 = (np.argsort(-matrix, axis=1, kind="stable")[:, 0] == np.arange(len(matrix)))
        if not np.array_equal(top1, ranks == 1):
            raise ValueError(f"{path.name}: stored ranks disagree with scores.")
        scores[(int(row.subject), row.grid_id, row.condition, int(row.seed))] = matrix
    split = json.loads((results_dir / records["run_directory"].iloc[0] / "split_manifest.json").read_text())
    return records, manifest, scores, split


def spearman_rows(scores, similarity):
    """Row-wise Spearman correlation over off-diagonal entries, ignoring NaN similarities."""
    n = len(scores)
    out = np.full(n, np.nan)
    for q in range(n):
        keep = np.arange(n) != q
        s, f = scores[q, keep], similarity[q, keep]
        valid = ~np.isnan(f)
        if valid.sum() < 10 or np.nanstd(f[valid]) == 0:
            continue
        a = pd.Series(s[valid]).rank().to_numpy()
        b = pd.Series(f[valid]).rank().to_numpy()
        out[q] = np.corrcoef(a, b)[0, 1]
    return out


def regression_rows(scores, sims):
    """Per-query standardized OLS coefficients of the model scores on REGRESSORS (NaN for unlabelled queries)."""
    n = len(scores)
    out = np.full((n, len(REGRESSORS)), np.nan)

    def z(values):
        return (values - values.mean()) / (values.std() + 1e-12)

    for q in range(n):
        keep = np.arange(n) != q
        category = sims["cat27"][q, keep]
        valid = ~np.isnan(category)
        if valid.sum() < 20 or np.nanstd(category[valid]) == 0:
            continue
        design = np.column_stack([z(sims[f][q, keep][valid]) for f in REGRESSORS] + [np.ones(valid.sum())])
        out[q] = np.linalg.lstsq(design, z(scores[q, keep][valid]), rcond=None)[0][:len(REGRESSORS)]
    return out


def per_query_tables(records, scores, sims):
    """Analysis A (excess similarity of Rank-1 errors) and B (score-feature rank correlation) per fit."""
    n = next(iter(scores.values())).shape[0]
    off = ~np.eye(n, dtype=bool)
    baseline = {f: np.array([np.nanmean(sims[f][q, off[q]]) if not np.all(np.isnan(sims[f][q, off[q]])) else np.nan
                             for q in range(n)]) for f in FEATURES}
    excess, correlation, confusions = {}, {}, []
    for (subject, grid, condition, seed), matrix in scores.items():
        coefficients = regression_rows(matrix, sims)
        for index, feature in enumerate(REGRESSORS):
            correlation[(subject, grid, condition, seed, f"partial_{feature}")] = coefficients[:, index]
        top1 = np.argsort(-matrix, axis=1, kind="stable")[:, 0]
        wrong = top1 != np.arange(n)
        for feature in FEATURES:
            values = np.full(n, np.nan)
            picked = sims[feature][np.arange(n), top1]
            values[wrong] = picked[wrong] - baseline[feature][wrong]
            excess[(subject, grid, condition, seed, feature)] = values
            correlation[(subject, grid, condition, seed, feature)] = spearman_rows(matrix, sims[feature])
        for q in np.flatnonzero(wrong):
            confusions.append({"subject": subject, "grid_id": grid, "condition": condition, "seed": seed,
                               "query": int(q), "retrieved": int(top1[q])})
    return excess, correlation, pd.DataFrame(confusions), baseline


def seed_average(table, subjects, grid, condition, seeds, feature):
    stack = np.stack([np.stack([table[(s, grid, condition, seed, feature)] for seed in seeds]) for s in subjects])
    with np.errstate(invalid="ignore"):
        return np.nanmean(stack, axis=1) if np.isnan(stack).any() else stack.mean(axis=1)


# ---------------------------------------------------------------- inference on matrices with missing cells
def crossed_mean(boot, matrix, subject_index):
    """Ratio estimator: weighted mean over observed subject x query cells under shared bootstrap weights."""
    observed = ~np.isnan(matrix)
    filled = np.where(observed, matrix, 0.0)
    ws = boot.subject_weights(subject_index)
    numerator = np.einsum("bs,sq,bq->b", ws, filled, boot.query, optimize=True)
    denominator = np.einsum("bs,sq,bq->b", ws, observed.astype(float), boot.query, optimize=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return numerator / denominator


def summarize(boot, matrix, labels):
    subject_index = list(range(matrix.shape[0]))
    replicates = crossed_mean(boot, matrix, subject_index)
    replicates = replicates[np.isfinite(replicates)]
    low, high = np.percentile(replicates, [2.5, 97.5])
    with np.errstate(invalid="ignore"):
        subject_means = np.nanmean(matrix, axis=1)
    n = int(np.isfinite(subject_means).sum())
    sd = float(np.nanstd(subject_means, ddof=1)) if n > 1 else float("nan")
    mean = float(np.nanmean(subject_means))
    t_value = mean / (sd / math.sqrt(n)) if n > 1 and sd > 0 else float("nan")
    half = t_quantile_975(n - 1) * sd / math.sqrt(n) if n > 1 else float("nan")
    p_boot = max(1 / boot.replicates, min(1.0, 2 * min(np.mean(replicates <= 0), np.mean(replicates >= 0))))
    return {**labels, "estimate": float(np.nanmean(matrix)), "ci95_low": float(low), "ci95_high": float(high),
            "conservative_ci95_low": float(min(low, mean - half)), "conservative_ci95_high": float(max(high, mean + half)),
            "bootstrap_p": p_boot, "subject_t_p": t_two_sided_p(t_value, n - 1) if math.isfinite(t_value) else float("nan"),
            "subjects_positive": int((subject_means > 0).sum()), "subjects_negative": int((subject_means < 0).sum()),
            "observed_cells": int((~np.isnan(matrix)).sum())}


def add_holm(frame, family):
    frame = frame.copy()
    frame["holm_bootstrap_p"] = np.nan
    frame["holm_subject_t_p"] = np.nan
    for _, index in frame.groupby(family).groups.items():
        frame.loc[index, "holm_bootstrap_p"] = holm(frame.loc[index, "bootstrap_p"].to_numpy())
        frame.loc[index, "holm_subject_t_p"] = holm(frame.loc[index, "subject_t_p"].fillna(1.0).to_numpy())
    frame["robust"] = (frame["holm_bootstrap_p"] < 0.05) & (frame["holm_subject_t_p"] < 0.05)
    return frame


# ---------------------------------------------------------------- figures
def figures(prefix, analysis_a, analysis_b, contrasts_b, images, concepts, systematic, conditions, grid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.6))
    for ax, frame, title in [(axes[0], analysis_a, "A: Rank-1 error vs random wrong image (excess similarity, z units)"),
                             (axes[1], analysis_b, "B: rank correlation between model scores and similarity")]:
        part = frame[frame["grid_id"] == grid]
        width = 0.8 / len(conditions)
        for k, condition in enumerate(conditions):
            rows = part[part["condition"] == condition].set_index("feature").reindex(FEATURES)
            x = np.arange(len(FEATURES)) + (k - (len(conditions) - 1) / 2) * width
            ax.bar(x, rows["estimate_z"], width, label=condition)
            ax.errorbar(x, rows["estimate_z"], yerr=[rows["estimate_z"] - rows["ci95_low_z"], rows["ci95_high_z"] - rows["estimate_z"]],
                        fmt="none", ecolor="black", elinewidth=0.6, capsize=1.5)
        ax.set_xticks(np.arange(len(FEATURES)), FEATURES)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(f"{grid} | {title}", fontsize=9)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=7, ncol=2)
    part = contrasts_b[contrasts_b["grid_id"] == grid]
    labels = [f"{r.feature}: {r.condition}" for r in part.itertuples()]
    y = np.arange(len(part))[::-1]
    for y_value, row in zip(y, part.itertuples()):
        color = "tab:red" if row.robust else "tab:gray"
        axes[2].errorbar(row.estimate, y_value, xerr=[[row.estimate - row.conservative_ci95_low], [row.conservative_ci95_high - row.estimate]],
                         fmt="o", color=color, capsize=2, markersize=3)
    axes[2].set_yticks(y, labels, fontsize=5.5)
    axes[2].axvline(0, color="black", linewidth=0.8)
    axes[2].set_title(f"{grid} | B: condition minus image_only (red = robust after Holm)", fontsize=9)
    axes[2].set_xlabel("difference in rank correlation")
    fig.tight_layout()
    fig.savefig(f"{prefix}_features_{grid}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    shown = systematic.head(3)
    if shown.empty:
        return
    fig, axes = plt.subplots(len(shown), 2, figsize=(6, 3.1 * len(shown)), squeeze=False)
    for row_index, row in enumerate(shown.itertuples()):
        for col, index in enumerate([row.query, row.retrieved]):
            axes[row_index, col].imshow(images[index])
            axes[row_index, col].axis("off")
            name = concepts[index].split("_", 1)[1]
            title = f"viewed: {name}" if col == 0 else f"retrieved: {name}\n{row.share_of_fits:.0%} of {row.fits} fits"
            axes[row_index, col].set_title(title, fontsize=8)
    fig.suptitle(f"Most consistent image_only confusions ({grid}, all subjects and seeds)", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{prefix}_systematic_confusions_{grid}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- main
def run(args):
    results_dir = args.results_dir.resolve()
    records, manifest, scores, split = load_predictions(results_dir, args.study, args.prediction_suffix)
    record, images, clip = load_images(args.inputs.resolve())
    concepts = split["validation_concepts"]
    if [item["concept"] for item in record["images"]] != concepts or record["validation_condition_indices"] != split["val_condition_indices"]:
        raise ValueError("Exported images do not match the T3 validation split order.")
    labels27, labels53 = things_categories(args.things_meta.resolve(), concepts)
    sims = similarity_matrices(images, clip, labels27, labels53)
    subjects = sorted(int(s) for s in records["subject"].unique())
    grids = [g["grid_id"] for g in manifest["regularization_grid"]]
    conditions = manifest["conditions"]
    seeds = manifest["base_config"]["seeds"]
    n = len(concepts)
    excess, correlation, confusions, baseline = per_query_tables(records, scores, sims)
    settings = {"version": VERSION, "study": args.study, "suffix": args.prediction_suffix,
                "replicates": args.replicates, "seed": args.seed}
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]
    out = results_dir / "T4_general"
    out.mkdir(parents=True, exist_ok=True)
    prefix = out / f"T4_{key}"
    boot = CrossedBootstrap(len(subjects), n, args.replicates, args.seed)
    # Express effects in units of each feature's spread over off-diagonal pairs, so features are comparable.
    off = ~np.eye(n, dtype=bool)
    scale = {f: float(np.nanstd(sims[f][off])) for f in FEATURES}

    rows_a, rows_b = [], []
    cells = {}
    for grid in grids:
        for condition in conditions:
            for feature in FEATURES:
                a = seed_average(excess, subjects, grid, condition, seeds, feature)
                b = seed_average(correlation, subjects, grid, condition, seeds, feature)
                cells[(grid, condition, feature)] = b
                labels = {"grid_id": grid, "condition": condition, "feature": feature}
                row = summarize(boot, a, labels)
                for name in ["estimate", "ci95_low", "ci95_high"]:
                    row[f"{name}_z"] = row[name] / scale[feature]
                rows_a.append(row)
                row = summarize(boot, b, labels)
                for name in ["estimate", "ci95_low", "ci95_high"]:
                    row[f"{name}_z"] = row[name]
                rows_b.append(row)
    analysis_a = add_holm(pd.DataFrame(rows_a), ["grid_id", "condition"])
    analysis_b = add_holm(pd.DataFrame(rows_b), ["grid_id", "condition"])
    rows_c = []
    for grid in grids:
        for condition in conditions:
            for feature in REGRESSORS:
                matrix = seed_average(correlation, subjects, grid, condition, seeds, f"partial_{feature}")
                rows_c.append(summarize(boot, matrix, {"grid_id": grid, "condition": condition, "regressor": feature}))
    analysis_c = add_holm(pd.DataFrame(rows_c), ["grid_id", "condition"])

    rows = []
    for grid in grids:
        for condition in conditions:
            if condition == "image_only":
                continue
            for feature in FEATURES:
                difference = cells[(grid, condition, feature)] - cells[(grid, "image_only", feature)]
                rows.append(summarize(boot, difference, {"grid_id": grid, "condition": condition, "feature": feature,
                                                         "reference": "image_only"}))
    contrasts_b = add_holm(pd.DataFrame(rows), ["grid_id"])

    # Confusions that recur across subjects and seeds (same wrong image picked for the same query).
    totals = len(subjects) * len(seeds)
    systematic = {}
    for grid in grids:
        part = confusions[(confusions["grid_id"] == grid) & (confusions["condition"] == "image_only")]
        counts = part.groupby(["query", "retrieved"]).size().reset_index(name="fits")
        counts["share_of_fits"] = counts["fits"] / totals
        counts["fits"] = totals
        counts = counts.sort_values(["share_of_fits", "query"], ascending=[False, True]).reset_index(drop=True)
        counts["query_concept"] = [concepts[q] for q in counts["query"]]
        counts["retrieved_concept"] = [concepts[r] for r in counts["retrieved"]]
        for feature in FEATURES:
            counts[f"{feature}_similarity"] = [sims[feature][q, r] for q, r in zip(counts["query"], counts["retrieved"])]
            counts[f"{feature}_query_baseline"] = [baseline[feature][q] for q in counts["query"]]
        systematic[grid] = counts
        counts.head(50).to_csv(f"{prefix}_systematic_confusions_{grid}.csv", index=False)

    analysis_a.to_csv(f"{prefix}_rank1_error_similarity.csv", index=False)
    analysis_b.to_csv(f"{prefix}_score_feature_correlation.csv", index=False)
    analysis_c.to_csv(f"{prefix}_partial_regression.csv", index=False)
    contrasts_b.to_csv(f"{prefix}_condition_vs_image_only.csv", index=False)
    feature_correlation = pd.DataFrame({f: sims[f][off] for f in FEATURES}).corr(method="spearman")
    feature_correlation.to_csv(f"{prefix}_feature_intercorrelation.csv")
    for grid in grids:
        figures(prefix, analysis_a, analysis_b, contrasts_b, images, concepts, systematic[grid], conditions, grid)

    summary = {
        "status": "complete", "task_id": "T4", "version": VERSION, "key": key,
        "input": {"study": args.study, "fits": len(records), "subjects": subjects, "settings": grids,
                  "conditions": conditions, "queries": n, "images_sha256_checked": len(record["images"]),
                  "category_coverage": {"cat27": int(sum(bool(l) for l in labels27)), "cat53": int(sum(bool(l) for l in labels53))}},
        "features": {"low_level": LOW_LEVEL, "reference": ["clip"], "semantic": ["cat27", "cat53"],
                     "scale_for_z_units": scale},
        "method": {"analysis_A": "Rank-1 errors: similarity(query, retrieved) minus mean similarity to the 199 wrong "
                                 "gallery images; reported in units of the feature's pairwise SD",
                   "analysis_B": "Spearman correlation over the 199 wrong gallery images between model scores and "
                                 "each similarity; condition minus image_only contrasts",
                   "analysis_C": "per-query standardized OLS of scores on CLIP, colour, shape, border and cat27 "
                                 "similarity (labelled queries only); coefficients averaged over seeds",
                   "inference": "seed average within subject; T5 crossed bootstrap ratio estimator; robust = Holm "
                                "bootstrap and subject t-test both < 0.05",
                   "replicates": args.replicates, "seed": args.seed},
        "official_test_evaluated": False,
        "note": "Exploratory, validation only. One image per concept in the gallery; features are correlated with each "
                "other and with CLIP similarity (see feature_intercorrelation).",
    }
    Path(f"{prefix}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return prefix, analysis_a, analysis_b, contrasts_b, systematic, feature_correlation, analysis_c


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--study", required=True)
    parser.add_argument("--inputs", type=Path, required=True, help="unzipped output of tools/t4_export_inputs.py")
    parser.add_argument("--things-meta", type=Path, required=True, help="folder for the official THINGS category tables")
    parser.add_argument("--prediction-suffix", default="validation_predictions")
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    prefix, a, b, contrasts, systematic, feature_correlation, c = run(args)
    pd.set_option("display.width", 200)
    for grid in sorted(a["grid_id"].unique()):
        print(f"\n== {grid} A: excess similarity of Rank-1 errors (z units)")
        print(a[a.grid_id == grid].pivot(index="feature", columns="condition", values="estimate_z").reindex(FEATURES).round(3))
        print(f"== {grid} B: score-feature rank correlation")
        print(b[b.grid_id == grid].pivot(index="feature", columns="condition", values="estimate").reindex(FEATURES).round(3))
        print(f"== {grid} C: partial coefficients controlling for CLIP similarity")
        print(c[c.grid_id == grid].pivot(index="regressor", columns="condition", values="estimate").reindex(REGRESSORS).round(3))
        robust = contrasts[(contrasts.grid_id == grid) & contrasts.robust]
        print(f"== {grid} robust condition-vs-image_only differences:", len(robust))
        print(robust[["condition", "feature", "estimate", "conservative_ci95_low", "conservative_ci95_high"]].round(4).to_string(index=False))
    print("\nOutputs:", f"{prefix}_*")


if __name__ == "__main__":
    main()
