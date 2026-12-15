"""T5 statistics for EEG-to-image retrieval: confidence intervals and paired tests from per-query predictions.

Design (subjects x queries are crossed: every subject views the same 200 validation images):
  * Per-query scores (reciprocal rank, hit@1, hit@5) are averaged over the 3 seeds of each
    subject/setting/condition, so seeds are never treated as independent samples.
  * Primary inference: a crossed bootstrap that resamples subjects and queries independently,
    applying the same resampled queries to every subject, condition and setting (paired, common
    random numbers). Percentile 95% intervals and two-sided bootstrap p-values; Holm correction over
    the declared contrasts within each setting and metric.
  * Secondary: subject-level paired t-test (df = n_subjects - 1), exact subject sign-flip test, and
    per-subject query-bootstrap intervals.

Usage (from the repository root; predictions are local NPZ files excluded from Git):
    python tools/t5_statistics.py --study 5b6af37c64ba
    python tools/t5_statistics.py --study 5b6af37c64ba --t6-eval-dir <run_t6.py output directory>
"""
import argparse
import hashlib
import itertools
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "t5-statistics-v1"
METRICS = {
    "MRR": lambda ranks: 1.0 / ranks,
    "R@1": lambda ranks: (ranks <= 1).astype(float),
    "R@5": lambda ranks: (ranks <= 5).astype(float),
}
PRIMARY_METRIC = "MRR"


def t_two_sided_p(t_value, df):
    """Two-sided p-value of Student's t via the regularized incomplete beta (no SciPy needed)."""
    if not math.isfinite(t_value):
        return 0.0
    x = df / (df + t_value * t_value)
    return _betainc(df / 2.0, 0.5, x)


def _betainc(a, b, x):
    # Regularized incomplete beta I_x(a, b) by Lentz's continued fraction (Numerical Recipes 6.4).
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x > (a + 1) / (a + b + 2):
        return 1.0 - _betainc(b, a, 1.0 - x)
    tiny, f, c, d = 1e-300, 1.0, 1.0, 0.0
    for i in range(400):
        m = i // 2
        if i == 0:
            numerator = 1.0
        elif i % 2 == 0:
            numerator = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        else:
            numerator = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1.0 + numerator * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + numerator / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        f *= c * d
        if abs(1.0 - c * d) < 1e-14:
            break
    return front * (f - 1.0) / a


def t_quantile_975(df):
    """Two-sided 95% critical value of Student's t, found by bisection on t_two_sided_p."""
    low, high = 0.0, 1000.0
    for _ in range(200):
        middle = (low + high) / 2
        low, high = (middle, high) if t_two_sided_p(middle, df) > 0.05 else (low, middle)
    return (low + high) / 2


def holm(p_values):
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def bootstrap_p(replicates, floor):
    return max(floor, min(1.0, 2.0 * min(np.mean(replicates <= 0), np.mean(replicates >= 0))))


def sign_flip_p(subject_means):
    """Exact two-sided sign-flip test over subjects; the minimum attainable p is 2 / 2**n."""
    observed = abs(subject_means.mean())
    flips = np.array(list(itertools.product([-1.0, 1.0], repeat=len(subject_means))))
    null = np.abs((flips * subject_means).mean(axis=1))
    return float(np.mean(null >= observed - 1e-15))


def load_scores(results_dir, study, suffix, t6_dir=None):
    if t6_dir is None:
        # T5 layout: T3 summary table plus <run_directory>/<condition>_seed_<seed>_<suffix>.npz.
        general = results_dir / "T3_general"
        records = pd.read_csv(general / f"T3_{study}_results_per_seed.csv")
        manifest = json.loads((general / f"T3_{study}_t3_manifest.json").read_text(encoding="utf-8"))
        grids = [g["grid_id"] for g in manifest["regularization_grid"]]
        conditions, seeds, contrasts = manifest["conditions"], manifest["base_config"]["seeds"], manifest["contrasts"]
        partition = None
        recorded_prefix = "validation" if suffix == "validation_predictions" else None
        prediction_path = lambda row: results_dir / row.run_directory / f"{row.condition}_seed_{row.seed}_{suffix}.npz"
    else:
        # T6 layout (tools/run_t6.py): evaluation_manifest.json, results_per_seed.csv and prediction paths
        # relative to the evaluation directory. Only the input changes; the statistics below are unchanged.
        manifest = json.loads((t6_dir / "evaluation_manifest.json").read_text(encoding="utf-8"))
        records = pd.read_csv(t6_dir / "results_per_seed.csv")
        partition = manifest["partition"]
        if manifest["status"] != "complete" or manifest["study_key"] != study or manifest["models"] != len(records):
            raise ValueError(f"{t6_dir}: T6 evaluation is incomplete or belongs to another study.")
        if partition not in ("validation_replay", "official_test") or set(records["partition"]) != {partition}:
            raise ValueError(f"{t6_dir}: unexpected partition labels.")
        grids, conditions, seeds = list(manifest["settings"]), manifest["conditions"], manifest["seeds"]
        contrasts = manifest["contrasts"]
        recorded_prefix = "validation" if partition == "validation_replay" else "test"
        prediction_path = lambda row: t6_dir / row.prediction_path
    subjects = sorted(int(s) for s in records["subject"].unique())
    expected = len(subjects) * len(grids) * len(conditions) * len(seeds)
    if len(records) != expected:
        raise ValueError(f"Expected {expected} fits, found {len(records)}.")
    n_query = None
    scores = {}
    checked = 0
    for (subject, grid, condition), group in records.groupby(["subject", "grid_id", "condition"]):
        if sorted(group["seed"]) != sorted(seeds):
            raise ValueError(f"sub-{subject:02d}/{grid}/{condition}: seeds incomplete.")
        per_metric = {name: [] for name in METRICS}
        for row in group.itertuples(index=False):
            path = prediction_path(row)
            if not path.is_file():
                raise FileNotFoundError(f"Missing prediction file {path}; extract the local results archive first.")
            with np.load(path) as stored:
                ranks = stored["ranks"].astype(float)
                correct = stored["correct"]
            n_query = n_query or len(ranks)
            if len(ranks) != n_query or not np.array_equal(correct, np.arange(n_query)):
                raise ValueError(f"{path.name}: unexpected query layout.")
            for name, function in METRICS.items():
                values = function(ranks)
                per_metric[name].append(values)
                if recorded_prefix is not None:
                    recorded = group.loc[group["seed"] == row.seed, f"{recorded_prefix}_{name}"].iloc[0]
                    if abs(values.mean() - recorded) > 1e-9:
                        raise ValueError(f"{path.name}: {name} differs from the summary table.")
                    checked += 1
        for name in METRICS:
            scores[(int(subject), grid, condition, name)] = np.mean(per_metric[name], axis=0)
    cube = {name: np.stack([np.stack([np.stack([scores[(s, g, c, name)] for s in subjects])
                                      for c in conditions]) for g in grids]) for name in METRICS}
    meta = {"subjects": subjects, "grids": grids, "conditions": conditions, "seeds": seeds,
            "n_query": n_query, "fits": len(records), "metric_checks": checked,
            "contrasts": contrasts, "study": study, "partition": partition,
            "official_test_evaluated": manifest["official_test_evaluated"] if t6_dir is not None
            else suffix != "validation_predictions"}
    return cube, meta


class CrossedBootstrap:
    """Shared subject and query resampling weights so every estimate is paired across conditions."""

    def __init__(self, n_subject, n_query, replicates, seed):
        rng = np.random.default_rng(seed)
        self.replicates = replicates
        self.query = rng.multinomial(n_query, np.full(n_query, 1 / n_query), size=replicates) / n_query
        self.subject_by_set = {}
        self.rng = rng
        self.n_subject = n_subject

    def subject_weights(self, subject_index):
        key = tuple(subject_index)
        if key not in self.subject_by_set:
            n = len(key)
            counts = self.rng.multinomial(n, np.full(n, 1 / n), size=self.replicates) / n
            full = np.zeros((self.replicates, self.n_subject))
            full[:, list(key)] = counts
            self.subject_by_set[key] = full
        return self.subject_by_set[key]

    def crossed(self, matrix, subject_index):
        return np.einsum("bs,sq,bq->b", self.subject_weights(subject_index), matrix, self.query, optimize=True)

    def queries_only(self, vector):
        return self.query @ vector


def summarize_difference(boot, matrix, subject_index, label_fields):
    data = matrix[subject_index]
    subject_means = data.mean(axis=1)
    n = len(subject_means)
    sd = subject_means.std(ddof=1) if n > 1 else float("nan")
    t_value = subject_means.mean() / (sd / math.sqrt(n)) if n > 1 and sd > 0 else float("nan")
    replicates = boot.crossed(matrix, subject_index)
    low, high = np.percentile(replicates, [2.5, 97.5])
    half = t_quantile_975(n - 1) * sd / math.sqrt(n) if n > 1 else float("nan")
    t_low, t_high = subject_means.mean() - half, subject_means.mean() + half
    return {**label_fields, "subjects": n, "estimate": float(data.mean()),
            "ci95_low": float(low), "ci95_high": float(high),
            "bootstrap_p": bootstrap_p(replicates, 1 / boot.replicates),
            "subject_t_ci95_low": float(t_low), "subject_t_ci95_high": float(t_high),
            # Union of both intervals: the crossed bootstrap is narrow when subjects dominate the
            # variance, the subject t-interval is narrow when queries dominate (checked by simulation).
            "conservative_ci95_low": float(min(low, t_low)), "conservative_ci95_high": float(max(high, t_high)),
            "subject_sd": float(sd), "subject_t": float(t_value),
            "subject_t_p": t_two_sided_p(t_value, n - 1) if math.isfinite(t_value) else float("nan"),
            "sign_flip_p": sign_flip_p(subject_means),
            "subjects_positive": int((subject_means > 1e-12).sum()),
            "subjects_negative": int((subject_means < -1e-12).sum())}, replicates


def run(args):
    results_dir = args.results_dir.resolve()
    t6_dir = args.t6_eval_dir.resolve() if args.t6_eval_dir else None
    cube, meta = load_scores(results_dir, args.study, args.prediction_suffix, t6_dir)
    subjects, grids, conditions = meta["subjects"], meta["grids"], meta["conditions"]
    n_subject, n_query = len(subjects), meta["n_query"]
    partition = meta["partition"]
    settings = {"version": VERSION, "study": args.study, "suffix": args.prediction_suffix,
                "replicates": args.replicates, "seed": args.seed, "subjects": subjects}
    if t6_dir is not None:
        settings = {**settings, "suffix": None, "t6_partition": partition, "t6_evaluation": t6_dir.name}
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]
    if t6_dir is None:
        task_id, input_label = "T5", "results/T3_general"
        data_label = "T3 validation predictions"
        out = results_dir / "T5_general"
        prefix = out / f"T5_{key}"
    else:
        task_id, input_label = "T6", f"T6 {partition}: {t6_dir.name}"
        data_label = {"validation_replay": "T6 validation replay", "official_test": "T6 OFFICIAL TEST"}[partition]
        out = results_dir / "T6_general"
        prefix = out / f"T6_{partition}_{key}"
    out.mkdir(parents=True, exist_ok=True)
    boot = CrossedBootstrap(n_subject, n_query, args.replicates, args.seed)
    all_subjects = list(range(n_subject))
    gi = {g: i for i, g in enumerate(grids)}
    ci = {c: i for i, c in enumerate(conditions)}

    # 1. Absolute performance per setting/condition.
    rows = []
    for metric, data in cube.items():
        for grid in grids:
            for condition in conditions:
                matrix = data[gi[grid], ci[condition]]
                replicates = boot.crossed(matrix, all_subjects)
                low, high = np.percentile(replicates, [2.5, 97.5])
                means = matrix.mean(axis=1)
                rows.append({"grid_id": grid, "condition": condition, "metric": metric, "estimate": float(matrix.mean()),
                             "ci95_low": float(low), "ci95_high": float(high),
                             "subject_sd": float(means.std(ddof=1)), "subjects": n_subject})
    condition_ci = pd.DataFrame(rows)

    # 2. Declared contrasts C1-C6 within each setting, Holm-adjusted per setting and metric.
    rows, contrast_boot = [], {}
    for metric, data in cube.items():
        for grid in grids:
            for spec in meta["contrasts"]:
                matrix = data[gi[grid], ci[spec["treatment"]]] - data[gi[grid], ci[spec["reference"]]]
                row, replicates = summarize_difference(boot, matrix, all_subjects, {
                    "family": "condition_contrast", "grid_id": grid, "metric": metric,
                    "contrast_id": spec["contrast_id"], "treatment": spec["treatment"], "reference": spec["reference"]})
                rows.append(row)
                contrast_boot[(metric, grid, spec["contrast_id"])] = replicates
    contrasts = pd.DataFrame(rows)
    contrasts["holm_bootstrap_p"] = np.nan
    contrasts["holm_subject_t_p"] = np.nan
    for _, index in contrasts.groupby(["grid_id", "metric"]).groups.items():
        contrasts.loc[index, "holm_bootstrap_p"] = holm(contrasts.loc[index, "bootstrap_p"].to_numpy())
        contrasts.loc[index, "holm_subject_t_p"] = holm(contrasts.loc[index, "subject_t_p"].to_numpy())
    # Claimed only when the crossed bootstrap and the subject-level t-test both reject after Holm.
    contrasts["robust_difference"] = (contrasts["holm_bootstrap_p"] < 0.05) & (contrasts["holm_subject_t_p"] < 0.05)

    # 3. Regularization G04 - G01: each condition and the 6-condition mean; all subjects and sub-02-05.
    rows = []
    if {"G01", "G04"} <= set(grids):
        cohorts = {"all_subjects": all_subjects}
        if 1 in subjects:
            cohorts["excluding_selection_subject_01"] = [i for i, s in enumerate(subjects) if s != 1]
        for metric, data in cube.items():
            for cohort, index in cohorts.items():
                for condition in conditions + ["mean_of_conditions"]:
                    if condition == "mean_of_conditions":
                        matrix = data[gi["G04"]].mean(axis=0) - data[gi["G01"]].mean(axis=0)
                    else:
                        matrix = data[gi["G04"], ci[condition]] - data[gi["G01"], ci[condition]]
                    row, _ = summarize_difference(boot, matrix, index, {
                        "family": "regularization", "cohort": cohort, "metric": metric,
                        "condition": condition, "treatment": "G04", "reference": "G01"})
                    rows.append(row)
    regularization = pd.DataFrame(rows)
    if not regularization.empty:
        regularization["robust_difference"] = (regularization["bootstrap_p"] < 0.05) & (regularization["subject_t_p"] < 0.05)

    # 4. Share of the joint-vs-image gap recovered by better captions: C1 / -C5.
    rows = []
    for metric in cube:
        for grid in grids:
            numerator = contrast_boot.get((metric, grid, "C1"))
            denominator = contrast_boot.get((metric, grid, "C5"))
            if numerator is None or denominator is None:
                continue
            gap = -denominator
            valid = gap > 0
            ratio = numerator[valid] / gap[valid]
            point_gap = -contrasts.query("metric == @metric and grid_id == @grid and contrast_id == 'C5'")["estimate"].iloc[0]
            point_c1 = contrasts.query("metric == @metric and grid_id == @grid and contrast_id == 'C1'")["estimate"].iloc[0]
            low, high = np.percentile(ratio, [2.5, 97.5])
            rows.append({"grid_id": grid, "metric": metric, "c1_gain": point_c1, "image_minus_joint_caption_gap": point_gap,
                         "share_recovered": point_c1 / point_gap if point_gap > 0 else float("nan"),
                         "ci95_low": float(low), "ci95_high": float(high), "replicates_with_positive_gap": int(valid.sum())})
    gap_recovered = pd.DataFrame(rows)

    # 5. Per-subject query-bootstrap intervals for each contrast (MRR only, keeps the table readable).
    rows = []
    data = cube[PRIMARY_METRIC]
    for grid in grids:
        for spec in meta["contrasts"]:
            matrix = data[gi[grid], ci[spec["treatment"]]] - data[gi[grid], ci[spec["reference"]]]
            for s_index, subject in enumerate(subjects):
                replicates = boot.queries_only(matrix[s_index])
                low, high = np.percentile(replicates, [2.5, 97.5])
                rows.append({"grid_id": grid, "contrast_id": spec["contrast_id"], "subject": subject,
                             "metric": PRIMARY_METRIC, "estimate": float(matrix[s_index].mean()),
                             "ci95_low": float(low), "ci95_high": float(high),
                             "bootstrap_p": bootstrap_p(replicates, 1 / boot.replicates)})
    by_subject = pd.DataFrame(rows)

    # 6. Variance decomposition of each contrast (which interval is the more trustworthy one).
    rows = []
    for grid in grids:
        for spec in meta["contrasts"]:
            matrix = data[gi[grid], ci[spec["treatment"]]] - data[gi[grid], ci[spec["reference"]]]
            subject_effect = matrix.mean(axis=1, keepdims=True) - matrix.mean()
            query_effect = matrix.mean(axis=0, keepdims=True) - matrix.mean()
            residual = matrix - matrix.mean() - subject_effect - query_effect
            # Approximate variance of the grand mean contributed by each source.
            v_subject = subject_effect.var(ddof=1) / n_subject
            v_query = query_effect.var(ddof=1) / n_query
            v_residual = residual.var() / (n_subject * n_query)
            total = v_subject + v_query + v_residual
            rows.append({"grid_id": grid, "contrast_id": spec["contrast_id"], "metric": PRIMARY_METRIC,
                         "share_subject": v_subject / total, "share_query": v_query / total,
                         "share_residual": v_residual / total})
    variance = pd.DataFrame(rows)

    condition_ci.to_csv(f"{prefix}_condition_ci.csv", index=False)
    contrasts.to_csv(f"{prefix}_contrast_tests.csv", index=False)
    regularization.to_csv(f"{prefix}_regularization_tests.csv", index=False)
    gap_recovered.to_csv(f"{prefix}_gap_recovered.csv", index=False)
    by_subject.to_csv(f"{prefix}_contrast_by_subject.csv", index=False)
    variance.to_csv(f"{prefix}_variance_sources.csv", index=False)
    plot(prefix, contrasts, regularization, grids, meta["contrasts"], data_label)

    primary = contrasts[contrasts["metric"] == PRIMARY_METRIC]
    summary = {
        "status": "complete", "task_id": task_id, "version": VERSION, "key": key,
        "utc": datetime.now(timezone.utc).isoformat(),
        "input": {"study": args.study, "results": input_label,
                  **({"partition": partition, "evaluation_dir": t6_dir.name} if t6_dir is not None
                     else {"prediction_suffix": args.prediction_suffix}),
                  "fits": meta["fits"], "subjects": subjects, "settings": grids, "conditions": conditions,
                  "seeds_averaged": meta["seeds"], "queries": n_query, "metric_checks_passed": meta["metric_checks"]},
        "method": {"primary": "crossed bootstrap over subjects and queries (same resampled queries for all subjects, "
                              "conditions and settings); percentile 95% CI; two-sided bootstrap p; Holm over C1-C6 "
                              "within each setting and metric",
                   "secondary": ["subject-level paired t-test and t interval", "exact subject sign-flip test",
                                 "per-subject query bootstrap"],
                   "decision_rule": "a difference is called robust only if both the crossed bootstrap and the subject "
                                    "t-test reject at 0.05 after Holm; conservative CI = union of the two intervals",
                   "replicates": args.replicates, "seed": args.seed, "primary_metric": PRIMARY_METRIC,
                   "seed_handling": "per-query scores averaged over seeds before any inference",
                   "sign_flip_minimum_p": 2 / 2 ** n_subject},
        "primary_contrasts": primary[["grid_id", "contrast_id", "treatment", "reference", "estimate", "ci95_low",
                                      "ci95_high", "conservative_ci95_low", "conservative_ci95_high", "bootstrap_p",
                                      "holm_bootstrap_p", "subject_t_p", "holm_subject_t_p", "robust_difference",
                                      "sign_flip_p", "subjects_positive", "subjects_negative"]].to_dict(orient="records"),
        "variance_sources_MRR": variance.to_dict(orient="records"),
        "gap_recovered_MRR": gap_recovered[gap_recovered["metric"] == PRIMARY_METRIC].to_dict(orient="records"),
        "regularization_MRR_mean_of_conditions": regularization.query(
            "metric == @PRIMARY_METRIC and condition == 'mean_of_conditions'").to_dict(orient="records"),
        "official_test_evaluated": meta["official_test_evaluated"],
        "note": ("Official test set (evaluated once after protocol freezing). " if partition == "official_test"
                 else "Validation set only. ")
                + "Queries are the same 200 images for every subject, so query resampling is shared "
                "across subjects. With 5 subjects the exact sign-flip test cannot go below p = 0.0625.",
    }
    Path(f"{prefix}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return prefix, contrasts, gap_recovered, regularization, condition_ci


def plot(prefix, contrasts, regularization, grids, specs, data_label="T3 validation predictions"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(grids) + 1, figsize=(6 * (len(grids) + 1), 4.8), squeeze=False)
    for col, grid in enumerate(grids):
        part = contrasts[(contrasts["metric"] == PRIMARY_METRIC) & (contrasts["grid_id"] == grid)].iloc[::-1]
        y = np.arange(len(part))
        for y_value, row in zip(y, part.itertuples()):
            color = "tab:red" if row.robust_difference else "tab:gray"
            axes[0, col].errorbar(row.estimate, y_value, xerr=[[row.estimate - row.conservative_ci95_low],
                                                              [row.conservative_ci95_high - row.estimate]],
                                  fmt="o", color=color, capsize=3)
        axes[0, col].set_yticks(y, [f"{r.contrast_id}: {r.treatment} - {r.reference}" for r in part.itertuples()], fontsize=8)
        axes[0, col].axvline(0, color="black", linewidth=0.8)
        axes[0, col].set_xlabel("MRR difference (conservative 95% CI)")
        axes[0, col].set_title(f"{grid}: condition contrasts (red = robust after Holm)")
        axes[0, col].grid(axis="x", alpha=0.25)
    ax = axes[0, -1]
    if not regularization.empty:
        part = regularization[(regularization["metric"] == PRIMARY_METRIC)].iloc[::-1]
        y = np.arange(len(part))
        ax.errorbar(part["estimate"], y, xerr=[part["estimate"] - part["conservative_ci95_low"],
                                               part["conservative_ci95_high"] - part["estimate"]],
                    fmt="o", color="tab:blue", capsize=3)
        ax.set_yticks(y, [f"{r.condition} ({'sub-02-05' if r.cohort.startswith('excluding') else 'all'})"
                          for r in part.itertuples()], fontsize=7)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("MRR difference G04 - G01 (95% CI)")
        ax.set_title("Regularization (no multiplicity correction)")
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle(f"T5 paired statistics on {data_label}")
    fig.tight_layout()
    fig.savefig(f"{prefix}_forest.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--study", required=True, help="T3 study key, e.g. 5b6af37c64ba")
    parser.add_argument("--prediction-suffix", default="validation_predictions",
                        help="NPZ suffix after <condition>_seed_<seed>_ (validation by default)")
    parser.add_argument("--t6-eval-dir", type=Path,
                        help="A tools/run_t6.py output directory (validation_replay_<UTC> or official_test_<study>); "
                             "reads its manifest, per-seed CSV and predictions, writes to <results-dir>/T6_general/")
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    prefix, contrasts, gap, regularization, _ = run(args)
    show = contrasts[contrasts["metric"] == PRIMARY_METRIC]
    for row in show.itertuples():
        print(f"{row.grid_id} {row.contrast_id} {row.treatment}-{row.reference}: {row.estimate:+.4f} "
              f"boot[{row.ci95_low:+.4f}, {row.ci95_high:+.4f}] cons[{row.conservative_ci95_low:+.4f}, "
              f"{row.conservative_ci95_high:+.4f}] holm_boot={row.holm_bootstrap_p:.4f} holm_t={row.holm_subject_t_p:.3f} "
              f"flip={row.sign_flip_p:.3f} ({row.subjects_positive}+/{row.subjects_negative}-) robust={row.robust_difference}")
    for row in gap[gap["metric"] == PRIMARY_METRIC].itertuples():
        print(f"{row.grid_id} C1 recovers {row.share_recovered:.0%} of the image-joint gap [{row.ci95_low:.0%}, {row.ci95_high:.0%}]")
    print("Outputs:", f"{prefix}_*")


if __name__ == "__main__":
    main()
