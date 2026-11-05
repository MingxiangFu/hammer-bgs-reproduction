#!/usr/bin/env python
"""Train/test precision, recall, F1, average precision, and AUC for each class.

This follows the comparison described in the Calibration section. The expert-labeled
systems are split into two halves with the same positive fraction. For a score
column, the threshold is the value that maximizes F1 on the training half.
Average precision and AUC use the continuous score and do not depend on that
threshold.

The released catalog already contains the mapped scores, so this script does
not repeat the search over the mapping parameters. The original published
table used one particular random partition that is not stored in the catalog.
The seed below makes this evaluation repeatable; it is not guaranteed to
reproduce every published digit.
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

SEED = 42
MAIN_CLASSES = [
    "smooth",
    "barred_spirals",
    "unbarred_spirals",
    "edge_on_with_bulge",
    "edge_on_no_bulge",
    "irregular",
    "defective",
]
SECONDARY_CLASSES = ["mergers", "pair_group"]
SCORE_KINDS = ("density", "model", "combined")
MISSING = {"", "nan", "none", "na", "na_value", "null"}


def clean_label(series):
    text = series.astype(str).str.strip()
    missing = series.isna() | text.str.lower().isin(MISSING)
    return text.mask(missing, other=np.nan)


def stratified_split(truth, rng):
    """Return boolean train and test masks with matched positive fractions."""
    truth = np.asarray(truth, dtype=bool)
    train = np.zeros(len(truth), dtype=bool)
    test = np.zeros(len(truth), dtype=bool)
    for value in (False, True):
        index = np.flatnonzero(truth == value)
        rng.shuffle(index)
        mid = len(index) // 2
        train[index[:mid]] = True
        test[index[mid:]] = True
    return train, test


def counts(truth, predicted):
    truth = np.asarray(truth, dtype=bool)
    predicted = np.asarray(predicted, dtype=bool)
    tp = int(np.sum(truth & predicted))
    fp = int(np.sum(~truth & predicted))
    fn = int(np.sum(truth & ~predicted))
    precision = tp / (tp + fp) if (tp + fp) else np.nan
    recall = tp / (tp + fn) if (tp + fn) else np.nan
    if np.isnan(precision) or np.isnan(recall) or (precision + recall) == 0:
        f1 = np.nan
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def best_f1_threshold(scores, truth):
    order = np.argsort(scores)
    scores = scores[order]
    truth = truth[order]
    # A threshold just below each distinct score predicts that score and everything above it.
    change = np.flatnonzero(np.diff(scores)) + 1
    boundaries = np.concatenate(([0], change, [len(scores)]))
    best = (-1.0, np.nan, np.nan, np.nan, np.nan)
    total_pos = int(truth.sum())
    for start in boundaries[:-1]:
        # Predict scores[start:] as positive. The threshold is scores[start].
        predicted_pos = truth[start:]
        tp = int(predicted_pos.sum())
        fp = int(len(predicted_pos) - tp)
        fn = total_pos - tp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        if f1 > best[0]:
            best = (f1, float(scores[start]), precision, recall, f1)
    return best[1]


def ranking_metrics(scores, truth):
    if len(np.unique(truth)) < 2:
        return np.nan, np.nan
    return (
        float(average_precision_score(truth, scores)),
        float(roc_auc_score(truth, scores)),
    )


def finite_scores(values):
    scores = np.asarray(values, dtype=float)
    return np.isfinite(scores) & (scores > -90)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default="data/labeled_catalog.csv")
    parser.add_argument("--output", default="output/table_calibration_metrics.csv")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    score_columns = [
        f"mapped_{name}_{kind}_score"
        for name in MAIN_CLASSES + SECONDARY_CLASSES
        for kind in SCORE_KINDS
    ]
    df = pd.read_csv(
        args.catalog,
        usecols=["main_label", "secondary_label", "main_label_expert", "secondary_label_expert", *score_columns],
    )
    for column in ["main_label", "secondary_label", "main_label_expert", "secondary_label_expert"]:
        df[column] = clean_label(df[column])
    expert = df["main_label_expert"].notna()
    df = df.loc[expert].reset_index(drop=True)
    print(f"Expert systems: {len(df)}")

    rows = []
    rng = np.random.default_rng(args.seed)
    tasks = [(name, "main") for name in MAIN_CLASSES] + [(name, "secondary") for name in SECONDARY_CLASSES]
    for class_name, truth_kind in tasks:
        if truth_kind == "main":
            truth = df["main_label_expert"].eq(class_name).to_numpy()
            label_predictions = {
                "main_label": df["main_label"].eq(class_name).to_numpy(),
                "main_or_secondary_label": (
                    df["main_label"].eq(class_name) | df["secondary_label"].eq(class_name)
                ).to_numpy(),
            }
        else:
            truth = df["secondary_label_expert"].eq(class_name).to_numpy()
            label_predictions = {
                "secondary_label": df["secondary_label"].eq(class_name).to_numpy(),
            }
        train, test = stratified_split(truth, rng)
        for label_name, predicted in label_predictions.items():
            for split_name, mask in (("train", train), ("test", test)):
                precision, recall, f1 = counts(truth[mask], predicted[mask])
                rows.append(
                    {
                        "class": class_name,
                        "source": label_name,
                        "split": split_name,
                        "precision": precision,
                        "recall": recall,
                        "f1": f1,
                        "average_precision": np.nan,
                        "auc": np.nan,
                        "threshold": np.nan,
                    }
                )
        for kind in SCORE_KINDS:
            column = f"mapped_{class_name}_{kind}_score"
            usable = finite_scores(df[column].to_numpy())
            scores = df[column].to_numpy(dtype=float)
            train_fit = train & usable
            threshold = best_f1_threshold(scores[train_fit], truth[train_fit])
            for split_name, mask in (("train", train), ("test", test)):
                split_mask = mask & usable
                precision, recall, f1 = counts(truth[split_mask], scores[split_mask] >= threshold)
                ap, auc = ranking_metrics(scores[split_mask], truth[split_mask])
                rows.append(
                    {
                        "class": class_name,
                        "source": f"{kind}_score",
                        "split": split_name,
                        "precision": precision,
                        "recall": recall,
                        "f1": f1,
                        "average_precision": ap,
                        "auc": auc,
                        "threshold": threshold,
                    }
                )
        print(f"Finished {class_name}")

    out = pd.DataFrame(rows)
    out.to_csv(args.output, index=False)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
