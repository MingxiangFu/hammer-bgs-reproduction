#!/usr/bin/env python
"""Spearman correlations between calibrated scores and Galaxy Zoo DECaLS fractions.

Supply a cross-match table that contains one row per galaxy in our catalog
that also has a Galaxy Zoo DECaLS measurement. The table must include ``index``,
matching ``index`` in the morphology catalog, plus the Galaxy Zoo fraction
columns named below. The morphology catalog itself does not contain those
fractions.

The uncertainty is the standard deviation of the correlation across bootstrap
resamples of the matched rows. Rows with a missing score or fraction are omitted
for that pair.
"""

import argparse

import numpy as np
import pandas as pd

PAIRS = [
    ("smooth-or-featured_smooth_fraction", "smooth", 2440),
    ("bar_no_fraction", "unbarred_spirals", 961),
    ("bar_strong_fraction", "barred_spirals", 961),
    ("bulge-size_none_fraction", "irregular", 961),
    ("disk-edge-on_yes_fraction", "edge_on_with_bulge", 1322),
    ("edge-on-bulge_none_fraction", "edge_on_no_bulge", 212),
    ("smooth-or-featured_artifact_fraction", "defective", 2440),
    ("merging_merger_fraction", "mergers", 2131),
]
SCORE_KINDS = ("density", "model", "combined")


def spearman(x, y):
    x_rank = pd.Series(x).rank(method="average").to_numpy()
    y_rank = pd.Series(y).rank(method="average").to_numpy()
    if np.std(x_rank) == 0 or np.std(y_rank) == 0:
        return np.nan
    return float(np.corrcoef(x_rank, y_rank)[0, 1])


def bootstrap_spearman(x, y, rng, n_boot):
    point = spearman(x, y)
    draws = np.empty(n_boot, dtype=float)
    n = len(x)
    for i in range(n_boot):
        choose = rng.integers(0, n, n)
        draws[i] = spearman(x[choose], y[choose])
    return point, float(np.nanstd(draws, ddof=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default="data/labeled_catalog.csv")
    parser.add_argument("--gzd-match", required=True, help="Cross-match CSV with index and Galaxy Zoo fraction columns.")
    parser.add_argument("--output", default="output/table_gzd_spearman.csv")
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    score_columns = [f"{name}_{kind}_score" for _, name, _ in PAIRS for kind in SCORE_KINDS]
    catalog = pd.read_csv(args.catalog, usecols=["index", *score_columns])
    match = pd.read_csv(args.gzd_match)
    if "index" not in match.columns:
        raise SystemExit("The cross-match table must contain an 'index' column.")
    merged = match.merge(catalog, on="index", how="inner")
    print(f"Matched rows: {len(merged)}")

    rng = np.random.default_rng(args.seed)
    rows = []
    for fraction_column, class_name, _paper_count in PAIRS:
        if fraction_column not in merged.columns:
            print(f"Skipping {fraction_column}: column not in the cross-match table.")
            continue
        for kind in SCORE_KINDS:
            score_column = f"{class_name}_{kind}_score"
            frame = merged[[fraction_column, score_column]].apply(pd.to_numeric, errors="coerce")
            frame = frame.replace(-99, np.nan).dropna()
            if len(frame) < 3:
                print(f"Skipping {fraction_column} vs {score_column}: fewer than 3 finite rows.")
                continue
            rho, sigma = bootstrap_spearman(
                frame[score_column].to_numpy(dtype=float),
                frame[fraction_column].to_numpy(dtype=float),
                rng,
                args.bootstrap,
            )
            rows.append(
                {
                    "gzd_fraction": fraction_column,
                    "score": score_column,
                    "spearman": rho,
                    "uncertainty": sigma,
                    "count": int(len(frame)),
                }
            )
            print(f"{fraction_column:42} {score_column:40} {rho:.4f} ± {sigma:.4f}  N={len(frame)}")

    out = pd.DataFrame(rows)
    out.to_csv(args.output, index=False)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
