"""Score the blinded T3 caption audit (BLIP-base vs BLIP-2).

Reports, per rating set and captioner: object accuracy, attribute accuracy (NA excluded) and hallucination
rate with Wilson 95% intervals, plus an exact paired McNemar test over images. With two or more raters it
also reports Cohen's kappa per field and writes the disagreements to discuss before adjudication.

Example:
    python tools/score_caption_audit.py --audit-dir results/T3_general/T3_caption_audit_<ID> \
        --ratings ratings_jc14141.csv ratings_hw3961.csv [--final ratings_final.csv]
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd

FIELDS = ["object_correct", "attribute_correct", "hallucination"]
OPTIONAL = {"attribute_correct"}  # NA allowed when the caption states no attribute
CAPTIONERS = ["blip", "blip2"]
TRUE_VALUES = {"1", "y", "yes", "true", "t", "是", "对"}
FALSE_VALUES = {"0", "n", "no", "false", "f", "否", "错"}
NA_VALUES = {"", "na", "n/a", "nan", "-", "不适用"}


def parse_value(raw, field, row_id, source):
    text = str(raw).strip().casefold()
    if text in TRUE_VALUES:
        return 1
    if text in FALSE_VALUES:
        return 0
    if text in NA_VALUES:
        if field in OPTIONAL:
            return None
        raise ValueError(f"{source}: row {row_id} leaves required field {field} empty.")
    raise ValueError(f"{source}: row {row_id} has unreadable {field}={raw!r}; use 1, 0 or NA.")


def read_ratings(path, key):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing_columns = {"row_id", *FIELDS} - set(frame.columns)
    if missing_columns:
        raise ValueError(f"{path}: missing columns {sorted(missing_columns)}")
    frame["row_id"] = frame["row_id"].str.strip()
    if frame["row_id"].duplicated().any():
        raise ValueError(f"{path}: duplicated row_id values.")
    expected, observed = set(key["row_id"]), set(frame["row_id"])
    if expected != observed:
        raise ValueError(f"{path}: row_id set differs from the key "
                         f"(missing {sorted(expected - observed)[:5]}, unexpected {sorted(observed - expected)[:5]}).")
    parsed = frame[["row_id"]].copy()
    for field in FIELDS:
        parsed[field] = [parse_value(value, field, row_id, path.name)
                         for value, row_id in zip(frame[field], frame["row_id"])]
    return parsed.merge(key, on="row_id", validate="one_to_one")


def wilson_interval(successes, n, z=1.959963984540054):
    if n == 0:
        return None, None
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(only_first, only_second):
    n = only_first + only_second
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(only_first, only_second) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def is_missing(value):
    return value is None or (isinstance(value, float) and math.isnan(value))


def same_rating(first, second):
    # Two NA entries agree; NA versus a value is a disagreement.
    if is_missing(first) or is_missing(second):
        return is_missing(first) and is_missing(second)
    return int(first) == int(second)


def cohen_kappa(first, second):
    pairs = [(int(a), int(b)) for a, b in zip(first, second) if not is_missing(a) and not is_missing(b)]
    if not pairs:
        return None, 0
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    p_first = sum(a for a, _ in pairs) / n
    p_second = sum(b for _, b in pairs) / n
    expected = p_first * p_second + (1 - p_first) * (1 - p_second)
    if expected == 1:
        return (1.0 if observed == 1 else None), n
    return (observed - expected) / (1 - expected), n


def score(rated, label):
    rows, tests = [], []
    for field in FIELDS:
        for captioner in CAPTIONERS:
            values = rated.loc[rated["captioner"] == captioner, field].dropna()
            n, k = len(values), int(values.sum())
            low, high = wilson_interval(k, n)
            rows.append({"rating_set": label, "field": field, "captioner": captioner, "n": n, "count_1": k,
                         "rate": k / n if n else None, "ci95_low": low, "ci95_high": high})
        wide = rated.pivot(index="item", columns="captioner", values=field).dropna()
        only_blip = int(((wide["blip"] == 1) & (wide["blip2"] == 0)).sum())
        only_blip2 = int(((wide["blip"] == 0) & (wide["blip2"] == 1)).sum())
        tests.append({"rating_set": label, "field": field, "paired_items": len(wide),
                      "only_blip_1": only_blip, "only_blip2_1": only_blip2,
                      "mcnemar_exact_p": mcnemar_exact(only_blip, only_blip2),
                      "better_direction": "lower is better" if field == "hallucination" else "higher is better"})
    return pd.DataFrame(rows), pd.DataFrame(tests)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audit-dir", type=Path, required=True, help="T3_caption_audit_<ID> directory")
    parser.add_argument("--ratings", type=Path, nargs="+", required=True, help="one filled sheet per rater")
    parser.add_argument("--final", type=Path, help="adjudicated sheet used as the primary result")
    parser.add_argument("--out", type=Path, help="output directory (default: <audit-dir>/scores)")
    args = parser.parse_args()

    key = pd.read_csv(args.audit_dir / "unblinded" / "rating_key.csv", dtype={"row_id": str})
    if set(key["captioner"]) != set(CAPTIONERS) or key.groupby("item")["captioner"].nunique().ne(2).any():
        raise ValueError("The key must hold one BLIP and one BLIP-2 caption per item.")
    out = args.out or args.audit_dir / "scores"
    out.mkdir(parents=True, exist_ok=True)

    raters = {path.stem: read_ratings(path, key) for path in args.ratings}
    rating_sets = dict(raters)
    if args.final is not None:
        rating_sets = {"final": read_ratings(args.final, key), **rating_sets}
    rates, tests = zip(*(score(frame, label) for label, frame in rating_sets.items()))
    rates, tests = pd.concat(rates, ignore_index=True), pd.concat(tests, ignore_index=True)
    rates.to_csv(out / "caption_audit_rates.csv", index=False)
    tests.to_csv(out / "caption_audit_mcnemar.csv", index=False)

    agreement = []
    names = list(raters)
    if len(names) >= 2:
        disagreements = []
        for i, first in enumerate(names):
            for second in names[i + 1:]:
                merged = raters[first].merge(raters[second], on=["row_id", "item", "train_row", "captioner"],
                                             suffixes=(f"__{first}", f"__{second}"))
                for field in FIELDS:
                    a_values, b_values = merged[f"{field}__{first}"].tolist(), merged[f"{field}__{second}"].tolist()
                    kappa, n = cohen_kappa(a_values, b_values)
                    agree = [same_rating(a, b) for a, b in zip(a_values, b_values)]
                    # kappa uses rows rated 0/1 by both; percent agreement also counts matching NA entries.
                    agreement.append({"rater_a": first, "rater_b": second, "field": field, "n_both_rated": n,
                                      "cohen_kappa": kappa, "percent_agreement": sum(agree) / len(agree)})
                    for row_id, a, b, ok in zip(merged["row_id"], a_values, b_values, agree):
                        if not ok:
                            disagreements.append({"row_id": row_id, "field": field,
                                                  first: "NA" if is_missing(a) else int(a),
                                                  second: "NA" if is_missing(b) else int(b)})
        pd.DataFrame(agreement).to_csv(out / "caption_audit_agreement.csv", index=False)
        # Captioner identity is left out so the discussion stays blind.
        columns = ["row_id", "field", *names]
        frame = pd.DataFrame(disagreements, columns=list(dict.fromkeys(columns)))
        frame.sort_values(["row_id", "field"]).to_csv(out / "caption_audit_disagreements.csv", index=False)

    primary = "final" if args.final is not None else names[0]
    summary = {"primary_rating_set": primary, "rating_sets": list(rating_sets), "items": int(key["item"].nunique()),
               "rates": rates[rates["rating_set"] == primary].to_dict(orient="records"),
               "paired_tests": tests[tests["rating_set"] == primary].to_dict(orient="records"),
               "agreement": agreement,
               "note": "Wilson 95% intervals; exact two-sided McNemar test over images. "
                       "Use the adjudicated (--final) sheet as the reported result when two raters are available."}
    (out / "caption_audit_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Primary rating set: {primary} ({summary['items']} images)")
    for field in FIELDS:
        part = rates[(rates["rating_set"] == primary) & (rates["field"] == field)].set_index("captioner")
        test = tests[(tests["rating_set"] == primary) & (tests["field"] == field)].iloc[0]
        text = "  ".join(f"{c}: {part.loc[c, 'rate']:.1%} [{part.loc[c, 'ci95_low']:.1%}, {part.loc[c, 'ci95_high']:.1%}] (n={part.loc[c, 'n']})"
                         if part.loc[c, "n"] else f"{c}: n=0" for c in CAPTIONERS)
        print(f"{field:18s} {text}  McNemar p={test['mcnemar_exact_p']:.3g}")
    for row in agreement:
        kappa = "n/a" if row["cohen_kappa"] is None else f"{row['cohen_kappa']:.2f}"
        print(f"kappa {row['rater_a']} vs {row['rater_b']} {row['field']}: {kappa} "
              f"(agreement {row['percent_agreement']:.1%}, both rated {row['n_both_rated']})")
    print("Outputs:", out)


if __name__ == "__main__":
    main()
