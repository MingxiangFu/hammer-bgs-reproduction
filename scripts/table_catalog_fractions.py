#!/usr/bin/env python
"""Counts and fractions for the catalog rows of the Galaxy Zoo DECaLS comparison table.

The selections follow the "ours" column of that table. Fractions inside a
partition (smooth versus featured, bar strength, and so on) use the sum of
the rows in that block as the denominator. The two merger rows are alternative
definitions, so each fraction uses the retained, non-defective sample.

Galaxy Zoo rows are not computed here. They require the Galaxy Zoo DECaLS
catalog; see the README.
"""

import argparse

import numpy as np
import pandas as pd

MISSING = {"", "nan", "none", "na", "na_value", "null"}


def clean_label(series):
    text = series.astype(str).str.strip()
    missing = series.isna() | text.str.lower().isin(MISSING)
    return text.mask(missing, other=np.nan)


def fraction(count, denominator):
    if denominator <= 0:
        return np.nan
    return count / denominator


def report(name, count, denominator):
    value = fraction(count, denominator)
    print(f"{name:28} {count:8d}  {value:8.4f}  (N={denominator})")
    return {"selection": name, "count": int(count), "fraction": value, "denominator": int(denominator)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default="data/labeled_catalog.csv")
    parser.add_argument("--output", default="output/table_catalog_fractions.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.catalog, usecols=["quality_score", "main_label", "secondary_label"])
    main = clean_label(df["main_label"])
    secondary = clean_label(df["secondary_label"])
    retained = ~(df["quality_score"] > 0.1)
    non_defective = retained & ~main.eq("defective")

    rows = []
    smooth = int((retained & main.eq("smooth")).sum())
    featured = int((retained & ~main.eq("smooth") & ~main.eq("defective")).sum())
    block = smooth + featured
    print("Smooth / featured")
    rows.append(report("smooth", smooth, block))
    rows.append(report("featured", featured, block))

    edge = int((retained & main.isin(["edge_on_with_bulge", "edge_on_no_bulge"])).sum())
    not_edge = int((retained & main.isin(["irregular", "barred_spirals", "unbarred_spirals"])).sum())
    block = edge + not_edge
    print("\nEdge-on disks")
    rows.append(report("edge-on disk", edge, block))
    rows.append(report("not edge-on disk", not_edge, block))

    strong = int((retained & main.eq("barred_spirals") & secondary.eq("barred_spirals")).sum())
    weak = int((
        retained
        & (
            (main.eq("barred_spirals") & ~secondary.eq("barred_spirals"))
            | (~main.eq("barred_spirals") & ~main.eq("defective") & secondary.eq("barred_spirals"))
        )
    ).sum())
    no_bar = int((retained & main.eq("unbarred_spirals") & ~secondary.eq("barred_spirals")).sum())
    block = strong + weak + no_bar
    print("\nBars")
    rows.append(report("strong bar", strong, block))
    rows.append(report("weak bar", weak, block))
    rows.append(report("no bar", no_bar, block))

    has_arms = int((retained & main.isin(["barred_spirals", "unbarred_spirals"])).sum())
    no_arms = int((
        retained
        & main.isin(["irregular", "smooth"])
        & secondary.isin(["barred_spirals", "unbarred_spirals"])
    ).sum())
    block = has_arms + no_arms
    print("\nSpiral arms")
    rows.append(report("has spiral arms", has_arms, block))
    rows.append(report("no spiral arms", no_arms, block))

    with_bulge = int((retained & main.eq("edge_on_with_bulge")).sum())
    no_bulge = int((retained & main.eq("edge_on_no_bulge")).sum())
    block = with_bulge + no_bulge
    print("\nEdge-on bulge")
    rows.append(report("edge-on with bulge", with_bulge, block))
    rows.append(report("edge-on no bulge", no_bulge, block))

    parent = int(non_defective.sum())
    merger = int((retained & main.eq("irregular") & secondary.eq("mergers")).sum())
    merger_or_overlap = int((retained & ~main.eq("defective") & secondary.eq("mergers")).sum())
    print("\nMergers (fraction of retained, non-defective systems)")
    rows.append(report("merger", merger, parent))
    rows.append(report("merger or overlap", merger_or_overlap, parent))

    out = pd.DataFrame(rows)
    out.to_csv(args.output, index=False)
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
