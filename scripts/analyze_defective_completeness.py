#!/usr/bin/env python
"""Completeness of the defective class in the BGS HITL morphology catalog.

The parent sample has 451,400 cutouts. A quality filter removes images with
quality_score > 0.1 before human annotation. Expert labels exist only for a
subset of the images that passed this filter. This script therefore separates:

1. Direct completeness of human labels and combined-score labels on the
   expert subset (truth is observed).
2. An upper bound on quality-filter completeness, which requires assuming
   that every image removed by the filter is truly defective.

Scores stored as -99 are missing sentinels and are never treated as measurements.
No compression is used.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "data" / "labeled_catalog.csv"
OUT_DIR = ROOT / "output" / "defective_completeness"
FIG_DIR = OUT_DIR

QUALITY_THRESHOLD = 0.1
N_BOOT = 10000
RNG_SEED = 20261026
Z95 = 1.959963984540054

MISSING_STRINGS = {"", "nan", "none", "na", "na_value", "null"}
NORMAL_CLASSES = [
    "barred_spirals",
    "unbarred_spirals",
    "smooth",
    "irregular",
    "edge_on_with_bulge",
    "edge_on_no_bulge",
    "defective",
]
MAPPED_COMBINED_COLUMNS = {
    "barred_spirals": "mapped_barred_spirals_combined_score",
    "edge_on_no_bulge": "mapped_edge_on_no_bulge_combined_score",
    "edge_on_with_bulge": "mapped_edge_on_with_bulge_combined_score",
    "irregular": "mapped_irregular_combined_score",
    "mergers": "mapped_mergers_combined_score",
    "pair_group": "mapped_pair_group_combined_score",
    "defective": "mapped_defective_combined_score",
    "smooth": "mapped_smooth_combined_score",
    "unbarred_spirals": "mapped_unbarred_spirals_combined_score",
}
SPECIAL_CLASSES = {"mergers", "pair_group"}


def clean_label(series):
    text = series.astype(str).str.strip()
    lowered = text.str.lower()
    missing = series.isna() | lowered.isin(MISSING_STRINGS)
    return text.mask(missing, other=np.nan)


def wilson_interval(k, n):
    if n <= 0:
        return {"k": int(k), "n": int(n), "p": None, "low": None, "high": None}
    p = k / n
    z2 = Z95 * Z95
    den = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / den
    margin = Z95 * np.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / den
    return {
        "k": int(k),
        "n": int(n),
        "p": float(p),
        "low": float(max(0.0, center - margin)),
        "high": float(min(1.0, center + margin)),
    }


def classification_counts(truth, pred):
    truth = np.asarray(truth, dtype=bool)
    pred = np.asarray(pred, dtype=bool)
    tp = int(np.sum(truth & pred))
    fn = int(np.sum(truth & ~pred))
    fp = int(np.sum(~truth & pred))
    tn = int(np.sum(~truth & ~pred))
    completeness = wilson_interval(tp, tp + fn)
    purity = wilson_interval(tp, tp + fp)
    false_positive_rate = wilson_interval(fp, fp + tn)
    return {
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "n": int(len(truth)),
        "completeness": completeness,
        "purity": purity,
        "false_positive_rate": false_positive_rate,
    }


def fmt_rate(stats, digits=4):
    if stats["p"] is None:
        return "undefined"
    return (
        f"{stats['k']}/{stats['n']} = {stats['p']:.{digits}f} "
        f"(95% Wilson {stats['low']:.{digits}f}--{stats['high']:.{digits}f})"
    )


def json_ready(obj):
    if isinstance(obj, dict):
        return {str(k): json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_ready(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        if np.isnan(obj):
            return None
        return float(obj)
    if isinstance(obj, np.ndarray):
        return json_ready(obj.tolist())
    return obj


def assign_normalized_label(scores):
    """Paper rule: main label is the highest non-special class with score >= 1."""
    eligible = {name: value for name, value in scores.items() if np.isfinite(value) and value >= 1.0}
    if not eligible:
        return "low_confidence", "low_confidence"
    ordered = sorted(eligible.items(), key=lambda item: (-item[1], item[0]))
    top_name = ordered[0][0]
    nonspecial = [(name, value) for name, value in ordered if name not in SPECIAL_CLASSES]
    if top_name in SPECIAL_CLASSES:
        main = nonspecial[0][0] if nonspecial else "low_confidence"
        secondary = top_name
    else:
        main = top_name
        if len(nonspecial) >= 2:
            secondary = nonspecial[1][0]
        else:
            secondary = main
    return main, secondary


def quantile_summary(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return None
    qs = [0, 10, 25, 50, 75, 90, 95, 100]
    out = {"n": int(len(values)), "mean": float(np.mean(values))}
    for q in qs:
        out[f"p{q}"] = float(np.percentile(values, q))
    return out


def bootstrap_population(expert_truth, expert_pred, n_retained, n_removed, rng):
    """Bootstrap expert rows. Removed and retained counts are censuses."""
    n = len(expert_truth)
    truth = np.asarray(expert_truth, dtype=bool)
    pred = np.asarray(expert_pred, dtype=bool)
    stage2 = np.empty(N_BOOT)
    leakage = np.empty(N_BOOT)
    upper = np.empty(N_BOOT)
    end_to_end = np.empty(N_BOOT)
    purity = np.empty(N_BOOT)
    for i in range(N_BOOT):
        draw = rng.integers(0, n, size=n)
        t = truth[draw]
        p = pred[draw]
        k = int(np.sum(t))
        tp = int(np.sum(t & p))
        fp = int(np.sum(~t & p))
        leakage[i] = k / n
        stage2[i] = np.nan if k == 0 else tp / k
        purity[i] = np.nan if (tp + fp) == 0 else tp / (tp + fp)
        leaked_count = k * n_retained / n
        upper[i] = n_removed / (n_removed + leaked_count)
        end_to_end[i] = (n_removed + tp * n_retained / n) / (n_removed + leaked_count)
    def pack(samples):
        finite = samples[np.isfinite(samples)]
        return {
            "mean": float(np.mean(finite)),
            "low": float(np.percentile(finite, 2.5)),
            "high": float(np.percentile(finite, 97.5)),
        }
    return {
        "stage2_completeness": pack(stage2),
        "leakage_fraction": pack(leakage),
        "filter_completeness_upper": pack(upper),
        "end_to_end_completeness_upper": pack(end_to_end),
        "stage2_purity": pack(purity),
    }


def threshold_curve(scores, truth, grid):
    rows = []
    truth = np.asarray(truth, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    n_true = int(np.sum(truth))
    for threshold in grid:
        selected = np.isfinite(scores) & (scores >= threshold)
        tp = int(np.sum(truth & selected))
        fp = int(np.sum(~truth & selected))
        rows.append(
            {
                "threshold": float(threshold),
                "tp": tp,
                "fp": fp,
                "n_selected": int(np.sum(selected)),
                "completeness": None if n_true == 0 else tp / n_true,
                "purity": None if (tp + fp) == 0 else tp / (tp + fp),
            }
        )
    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    usecols = [
        "index",
        "quality_score",
        "shape_r",
        "flux_r",
        "main_label",
        "secondary_label",
        "invalid_label",
        "main_label_expert",
        "secondary_label_expert",
        "subset_no",
        "combined_score_main_label",
        "combined_score_secondary_label",
        "defective_combined_score",
        *MAPPED_COMBINED_COLUMNS.values(),
    ]
    df = pd.read_csv(CATALOG, usecols=usecols)
    for column in [
        "main_label",
        "secondary_label",
        "invalid_label",
        "main_label_expert",
        "secondary_label_expert",
        "combined_score_main_label",
        "combined_score_secondary_label",
    ]:
        df[column] = clean_label(df[column])

    n_parent = int(len(df))
    removed = df["quality_score"] > QUALITY_THRESHOLD
    retained = ~removed
    n_removed = int(removed.sum())
    n_retained = int(retained.sum())

    invalid_human = df["invalid_label"].eq("invalid")
    valid_human = retained & ~invalid_human

    expert = df["main_label_expert"].notna()
    expert_retained = expert & retained
    expert_removed = expert & removed

    truth_main = df["main_label_expert"].eq("defective")
    truth_either = truth_main | df["secondary_label_expert"].eq("defective")
    human_main = df["main_label"].eq("defective")
    human_either = human_main | df["secondary_label"].eq("defective")
    combined_main = df["combined_score_main_label"].eq("defective")
    combined_either = combined_main | df["combined_score_secondary_label"].eq("defective")
    mapped_def = df["mapped_defective_combined_score"].to_numpy(dtype=float)
    score_at_least_one = np.isfinite(mapped_def) & (mapped_def >= 1.0)

    mapped_matrix = df[list(MAPPED_COMBINED_COLUMNS.values())].to_numpy(dtype=float)
    class_names = list(MAPPED_COMBINED_COLUMNS.keys())
    finite_matrix = np.where(np.isfinite(mapped_matrix), mapped_matrix, -np.inf)
    argmax_idx = np.argmax(finite_matrix, axis=1)
    argmax_name = np.array(class_names, dtype=object)[argmax_idx]
    any_finite = np.isfinite(mapped_matrix).any(axis=1)

    # Reconstruct labels only on retained rows with finite scores.
    recon_main = []
    agree = 0
    compared = 0
    retained_idx = np.flatnonzero(retained.to_numpy() & any_finite)
    # Compare on a deterministic sample of all retained rows, in chunks via numpy.
    paper_main = []
    paper_secondary = []
    for row in finite_matrix[retained_idx]:
        scores = {name: row[i] for i, name in enumerate(class_names)}
        main_label, secondary_label = assign_normalized_label(scores)
        paper_main.append(main_label)
        paper_secondary.append(secondary_label)
    paper_main = np.array(paper_main, dtype=object)
    catalog_main = df.loc[retained_idx, "combined_score_main_label"].to_numpy()
    label_agreement = paper_main == catalog_main
    # low_confidence in the catalog may be stored only when no class exceeds 1.
    n_label_compared = int(len(retained_idx))
    n_label_agree = int(np.sum(label_agreement))

    expert_idx = expert_retained.to_numpy()
    predictors = {
        "human_main": human_main.to_numpy(),
        "human_main_or_secondary": human_either.to_numpy(),
        "combined_main": combined_main.to_numpy(),
        "combined_main_or_secondary": combined_either.to_numpy(),
        "mapped_defective_score_ge_1": score_at_least_one,
        "mapped_defective_is_argmax": (argmax_name == "defective") & any_finite,
    }

    direct = {}
    for truth_name, truth_mask in {
        "expert_main": truth_main.to_numpy(),
        "expert_main_or_secondary": truth_either.to_numpy(),
    }.items():
        direct[truth_name] = {}
        for pred_name, pred_mask in predictors.items():
            direct[truth_name][pred_name] = classification_counts(
                truth_mask[expert_idx], pred_mask[expert_idx]
            )

    # Full retained catalog counts, including images without expert labels.
    catalog_counts = {
        "retained": n_retained,
        "removed_quality_gt_0.1": n_removed,
        "invalid_among_retained": int((retained & invalid_human).sum()),
        "valid_human_labels": int(valid_human.sum()),
        "human_main_defective_retained": int((retained & human_main).sum()),
        "human_either_defective_retained": int((retained & human_either).sum()),
        "combined_main_defective_retained": int((retained & combined_main).sum()),
        "combined_either_defective_retained": int((retained & combined_either).sum()),
        "human_and_combined_main": int((retained & human_main & combined_main).sum()),
        "human_only_main": int((retained & human_main & ~combined_main).sum()),
        "combined_only_main": int((retained & ~human_main & combined_main).sum()),
        "expert_rows": int(expert.sum()),
        "expert_rows_retained": int(expert_retained.sum()),
        "expert_rows_removed": int(expert_removed.sum()),
        "expert_main_defective": int((expert_retained & truth_main).sum()),
        "expert_either_defective": int((expert_retained & truth_either).sum()),
        "expert_secondary_only_defective": int(
            (expert_retained & ~truth_main & df["secondary_label_expert"].eq("defective")).sum()
        ),
    }

    # Quality-score ratio quoted in the draft: human defective vs not.
    valid_scores = df.loc[valid_human, "quality_score"]
    valid_def = df.loc[valid_human & human_main, "quality_score"]
    valid_non = df.loc[valid_human & ~human_main, "quality_score"]
    quality_ratio = {
        "mean_human_main_defective": float(valid_def.mean()),
        "mean_human_main_not_defective": float(valid_non.mean()),
        "ratio_of_means": float(valid_def.mean() / valid_non.mean()),
        "median_human_main_defective": float(valid_def.median()),
        "median_human_main_not_defective": float(valid_non.median()),
        "n_between_0.01_and_0.99": int(
            ((df["quality_score"] > 0.01) & (df["quality_score"] < 0.99)).sum()
        ),
        "fraction_between_0.01_and_0.99": float(
            ((df["quality_score"] > 0.01) & (df["quality_score"] < 0.99)).mean()
        ),
        "removed_score_min": float(df.loc[removed, "quality_score"].min()),
        "removed_score_max": float(df.loc[removed, "quality_score"].max()),
        "retained_score_min": float(df.loc[retained, "quality_score"].min()),
        "retained_score_max": float(df.loc[retained, "quality_score"].max()),
        "n_removed_with_finite_defective_combined_score": int(
            (
                removed
                & df["defective_combined_score"].ge(0)
                & ~df["defective_combined_score"].eq(-99)
            ).sum()
        ),
    }

    # Destination of expert-main defectives.
    expert_def = df.loc[expert_retained & truth_main].copy()
    destination = {
        "human_main": expert_def["main_label"].value_counts(dropna=False).to_dict(),
        "human_secondary": expert_def["secondary_label"].value_counts(dropna=False).to_dict(),
        "combined_main": expert_def["combined_score_main_label"].value_counts(dropna=False).to_dict(),
        "combined_secondary": expert_def["combined_score_secondary_label"]
        .value_counts(dropna=False)
        .to_dict(),
    }
    # Images the combined label calls defective: expert truth mix.
    combined_def_expert = df.loc[expert_retained & combined_main]
    truth_of_combined_def = (
        combined_def_expert["main_label_expert"].value_counts(dropna=False).to_dict()
    )
    human_def_expert = df.loc[expert_retained & human_main]
    truth_of_human_def = human_def_expert["main_label_expert"].value_counts(dropna=False).to_dict()

    # Discordant expert cells.
    def truth_rate(mask):
        sub = df.loc[mask & expert_retained]
        k = int(sub["main_label_expert"].eq("defective").sum())
        return wilson_interval(k, int(len(sub)))

    discordant = {
        "human_and_combined": truth_rate(human_main & combined_main),
        "human_only": truth_rate(human_main & ~combined_main),
        "combined_only": truth_rate(~human_main & combined_main),
        "neither": truth_rate(~human_main & ~combined_main),
    }

    # Expert sampling balance across annotation subsets.
    subset_rows = []
    for subset, sub in df.loc[retained].groupby("subset_no"):
        n_sub = int(len(sub))
        n_exp = int(sub["main_label_expert"].notna().sum())
        n_def = int(sub["main_label_expert"].eq("defective").sum())
        subset_rows.append(
            {
                "subset_no": int(subset) if pd.notna(subset) else None,
                "n_retained": n_sub,
                "n_expert": n_exp,
                "expert_fraction": n_exp / n_sub if n_sub else None,
                "n_expert_main_defective": n_def,
            }
        )

    # Marginal recovery of leaked defectives by lowering the quality threshold.
    # Evaluated on the expert subset, all of which already have score <= 0.1.
    expert_frame = df.loc[expert_retained]
    expert_q = expert_frame["quality_score"].to_numpy(dtype=float)
    expert_is_def = expert_frame["main_label_expert"].eq("defective").to_numpy()
    retained_q = df.loc[retained, "quality_score"].to_numpy(dtype=float)
    leak_curve = []
    for threshold in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 3e-2, 5e-2, 0.1]:
        caught = expert_is_def & (expert_q > threshold)
        extra_expert = (~expert_is_def) & (expert_q > threshold) & (expert_q <= QUALITY_THRESHOLD)
        # Images already above 0.1 are outside this frame.
        extra_retained = int(np.sum((retained_q > threshold) & (retained_q <= QUALITY_THRESHOLD)))
        k_def = int(np.sum(expert_is_def))
        leak_curve.append(
            {
                "lowered_threshold": threshold,
                "expert_defectives_still_above": int(np.sum(caught)),
                "fraction_of_expert_defectives": None if k_def == 0 else float(np.sum(caught) / k_def),
                "extra_nondefective_experts_rejected": int(np.sum(extra_expert)),
                "extra_retained_images_rejected": extra_retained,
            }
        )

    quality_of_groups = {
        "expert_main_defective": quantile_summary(expert_def["quality_score"]),
        "expert_main_not_defective": quantile_summary(
            df.loc[expert_retained & ~truth_main, "quality_score"]
        ),
        "human_main_defective_valid": quantile_summary(valid_def),
        "mapped_score_expert_defective": quantile_summary(
            expert_def["mapped_defective_combined_score"]
        ),
        "mapped_score_expert_not_defective": quantile_summary(
            df.loc[expert_retained & ~truth_main, "mapped_defective_combined_score"]
        ),
        "shape_r_expert_defective": quantile_summary(expert_def["shape_r"]),
        "shape_r_expert_not_defective": quantile_summary(
            df.loc[expert_retained & ~truth_main, "shape_r"]
        ),
        "flux_r_expert_defective": quantile_summary(expert_def["flux_r"]),
        "flux_r_expert_not_defective": quantile_summary(
            df.loc[expert_retained & ~truth_main, "flux_r"]
        ),
    }

    # Population extrapolation under filter purity = 1.
    k_def = catalog_counts["expert_main_defective"]
    n_exp = catalog_counts["expert_rows_retained"]
    leakage = wilson_interval(k_def, n_exp)
    leaked_census = {
        "point": None if leakage["p"] is None else leakage["p"] * n_retained,
        "low": None if leakage["low"] is None else leakage["low"] * n_retained,
        "high": None if leakage["high"] is None else leakage["high"] * n_retained,
    }

    def upper_from_leaked(leaked):
        if leaked is None:
            return None
        return n_removed / (n_removed + leaked)

    filter_upper = {
        "point": upper_from_leaked(leaked_census["point"]),
        "low": upper_from_leaked(leaked_census["high"]),
        "high": upper_from_leaked(leaked_census["low"]),
        "assumption": (
            "Every image with quality_score > 0.1 is truly defective, and the "
            "expert subset is an unbiased sample of the retained images."
        ),
    }

    rng = np.random.default_rng(RNG_SEED)
    bootstrap = {
        "combined_main": bootstrap_population(
            truth_main.to_numpy()[expert_idx],
            combined_main.to_numpy()[expert_idx],
            n_retained,
            n_removed,
            rng,
        ),
        "human_main": bootstrap_population(
            truth_main.to_numpy()[expert_idx],
            human_main.to_numpy()[expert_idx],
            n_retained,
            n_removed,
            rng,
        ),
        "combined_either": bootstrap_population(
            truth_main.to_numpy()[expert_idx],
            combined_either.to_numpy()[expert_idx],
            n_retained,
            n_removed,
            rng,
        ),
    }

    # Science-sample contamination: expert defectives that remain unlabeled
    # as defective by the combined main label, divided by experts the catalog
    # would keep (combined main is not defective).
    kept = expert_idx & ~combined_main.to_numpy()
    contamination = wilson_interval(
        int(np.sum(truth_main.to_numpy() & kept)),
        int(np.sum(kept)),
    )

    score_grid = np.unique(
        np.concatenate(
            [
                np.quantile(mapped_def[expert_idx & np.isfinite(mapped_def)], np.linspace(0, 1, 201)),
                np.array([0.0, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]),
            ]
        )
    )
    curve = threshold_curve(mapped_def[expert_idx], truth_main.to_numpy()[expert_idx], score_grid)
    curve_df = pd.DataFrame(curve)
    curve_df.to_csv(OUT_DIR / "mapped_score_threshold_curve.csv", index=False)

    # Fixed operating points already encoded by the catalog, plus a few round thresholds.
    fixed_thresholds = {}
    for threshold in [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]:
        fixed_thresholds[str(threshold)] = classification_counts(
            truth_main.to_numpy()[expert_idx],
            np.isfinite(mapped_def) & (mapped_def >= threshold) & expert_idx
            if False
            else (np.isfinite(mapped_def[expert_idx]) & (mapped_def[expert_idx] >= threshold)),
        )

    value_counts = {
        "invalid_label": df["invalid_label"].value_counts(dropna=False).head(12).to_dict(),
        "main_label": df["main_label"].value_counts(dropna=False).to_dict(),
        "main_label_expert": df["main_label_expert"].value_counts(dropna=False).to_dict(),
        "combined_score_main_label": df["combined_score_main_label"].value_counts(dropna=False).to_dict(),
    }

    summary = {
        "n_parent": n_parent,
        "quality_threshold": QUALITY_THRESHOLD,
        "catalog_counts": catalog_counts,
        "quality_ratio": quality_ratio,
        "label_rule_agreement": {
            "n_compared_retained_finite": n_label_compared,
            "n_agree_main": n_label_agree,
            "fraction_agree_main": n_label_agree / n_label_compared if n_label_compared else None,
        },
        "direct_on_expert": direct,
        "destination_of_expert_main_defective": destination,
        "expert_truth_of_human_main_defective": truth_of_human_def,
        "expert_truth_of_combined_main_defective": truth_of_combined_def,
        "discordant_expert_truth_rate": discordant,
        "subset_balance": subset_rows,
        "leak_curve_by_lowering_quality_threshold": leak_curve,
        "quality_of_groups": quality_of_groups,
        "leakage_of_filter_on_expert": leakage,
        "extrapolated_leaked_defectives_in_retained": leaked_census,
        "filter_completeness_upper_bound": filter_upper,
        "bootstrap_95": bootstrap,
        "contamination_of_combined_nondefective_expert_sample": contamination,
        "fixed_mapped_thresholds_expert_main_truth": fixed_thresholds,
        "value_counts": value_counts,
        "n_bootstrap": N_BOOT,
        "bootstrap_seed": RNG_SEED,
    }
    with open(OUT_DIR / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(json_ready(summary), handle, indent=2, ensure_ascii=False)

    write_figure(
        df.loc[retained, "quality_score"].to_numpy(dtype=float),
        df.loc[expert_retained & truth_main, "quality_score"].to_numpy(dtype=float),
        df.loc[expert_retained & ~truth_main, "quality_score"].to_numpy(dtype=float),
        df.loc[valid_human & human_main, "quality_score"].to_numpy(dtype=float),
        curve_df,
        direct["expert_main"]["combined_main"],
    )
    write_text_summary(summary)
    print(f"Wrote {OUT_DIR / 'summary.json'}")
    print(f"Label-rule agreement: {n_label_agree}/{n_label_compared}")
    print(f"Expert retained: {n_exp}; expert main defective: {k_def}")
    print("Combined main", fmt_rate(direct["expert_main"]["combined_main"]["completeness"]))
    print("Human main", fmt_rate(direct["expert_main"]["human_main"]["completeness"]))


def write_text_summary(summary):
    lines = []
    c = summary["catalog_counts"]
    lines.append(f"parent={summary['n_parent']} removed={c['removed_quality_gt_0.1']} retained={c['retained']}")
    lines.append(
        f"expert_retained={c['expert_rows_retained']} expert_removed={c['expert_rows_removed']} "
        f"expert_main_defective={c['expert_main_defective']}"
    )
    q = summary["quality_ratio"]
    lines.append(
        f"quality mean defective/not = {q['mean_human_main_defective']:.6g} / "
        f"{q['mean_human_main_not_defective']:.6g} = {q['ratio_of_means']:.4f}"
    )
    lines.append(
        f"scores in (0.01, 0.99): {q['n_between_0.01_and_0.99']} "
        f"({q['fraction_between_0.01_and_0.99']:.4%})"
    )
    for truth_name, preds in summary["direct_on_expert"].items():
        lines.append(f"## {truth_name}")
        for pred_name, stats in preds.items():
            lines.append(
                f"{pred_name}: completeness {fmt_rate(stats['completeness'])}; "
                f"purity {fmt_rate(stats['purity'])}; "
                f"TP/FN/FP/TN={stats['tp']}/{stats['fn']}/{stats['fp']}/{stats['tn']}"
            )
    lines.append(f"filter upper {summary['filter_completeness_upper_bound']}")
    lines.append(f"leakage {summary['leakage_of_filter_on_expert']}")
    lines.append(f"extrapolated leak {summary['extrapolated_leaked_defectives_in_retained']}")
    lines.append(f"contamination {summary['contamination_of_combined_nondefective_expert_sample']}")
    lines.append(f"destination human main {summary['destination_of_expert_main_defective']['human_main']}")
    lines.append(f"destination combined main {summary['destination_of_expert_main_defective']['combined_main']}")
    lines.append(f"subsets {summary['subset_balance']}")
    lines.append(f"leak curve {summary['leak_curve_by_lowering_quality_threshold']}")
    lines.append(f"quality groups {json.dumps(json_ready(summary['quality_of_groups']), indent=2)}")
    lines.append(f"discordant {json.dumps(json_ready(summary['discordant_expert_truth_rate']), indent=2)}")
    lines.append(f"bootstrap {json.dumps(json_ready(summary['bootstrap_95']), indent=2)}")
    text = "\n".join(lines)
    (OUT_DIR / "summary.txt").write_text(text, encoding="utf-8")
    print(text[:4000])


def write_figure(retained_q, expert_def_q, expert_ok_q, human_def_q, curve_df, combined_stats):
    from FIG16_defective_quality_score import save_quality_score_figure

    save_quality_score_figure(
        {
            "retained": retained_q,
            "expert_ok": expert_ok_q,
            "human_def": human_def_q,
            "expert_def": expert_def_q,
        },
        FIG_DIR / "defective_completeness_a.png",
        FIG_DIR / "defective_completeness_a.pdf",
    )

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 12,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig_b, ax_b = plt.subplots(figsize=(4.4, 3.7))

    ax = ax_b
    curve = curve_df.replace({None: np.nan}).dropna(subset=["completeness", "purity"])
    order = np.argsort(curve["threshold"].to_numpy(dtype=float))
    completeness = curve["completeness"].to_numpy(dtype=float)[order]
    purity = curve["purity"].to_numpy(dtype=float)[order]
    ax.plot(completeness, purity, color="#1f4e79", lw=1.8, label="Score threshold")
    c_stat = combined_stats["completeness"]["p"]
    p_stat = combined_stats["purity"]["p"]
    ax.scatter(
        [c_stat],
        [p_stat],
        s=42,
        color="#e31a1c",
        zorder=3,
        label="Combined main label",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Completeness")
    ax.set_ylabel("Purity")
    ax.grid(True, ls=":", lw=0.4, alpha=0.7)
    legend_b = ax.legend(
        frameon=True,
        loc="lower left",
        fancybox=False,
        edgecolor="black",
        framealpha=1.0,
        borderpad=0.55,
    )
    legend_b.get_frame().set_linewidth(0.7)

    fig_b.tight_layout()
    fig_b.savefig(FIG_DIR / "defective_completeness_b.pdf", bbox_inches="tight")
    fig_b.savefig(FIG_DIR / "defective_completeness_b.png", dpi=220, bbox_inches="tight")
    plt.close(fig_b)


if __name__ == "__main__":
    main()
