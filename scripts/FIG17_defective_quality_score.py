#!/usr/bin/env python
"""Fig. 17: cumulative quality-score distributions of the retained sample.

Replaces the removed combined-class redshift figure. Only the quality-score
panel is used in the revised article. The legend sits above the axes in a
frame whose left and right edges match the plot frame.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CATALOG = "data/labeled_catalog.csv"
OUTPUT_PNG = "output/Fig17_defective_quality_score.png"
OUTPUT_PDF = "output/Fig17_defective_quality_score.pdf"
QUALITY_THRESHOLD = 0.1

LABEL_SIZE = 18
TICK_SIZE = 16
LEGEND_SIZE = 18
SPINE_WIDTH = 1.3
LINE_WIDTH = 2.2
FIG_W = 9.2
FIG_H = 7.0

# Left column is left-aligned. Right column is right-aligned, with a gap
# between the two columns.
LEGEND_ROWS = (
    (
        ("#4d4d4d", "-", "Retained sample"),
        ("#7570b3", "-", "Expert main = defective"),
    ),
    (
        ("#1b9e77", "-", "Expert, not defective"),
        ("0.15", "--", "Threshold 0.1"),
    ),
    (
        ("#d95f02", "-", "Human main = defective"),
    ),
)

MISSING_STRINGS = {"", "nan", "none", "na", "na_value", "null"}
SERIES = (
    ("retained", "#4d4d4d", "Retained sample"),
    ("expert_ok", "#1b9e77", "Expert, not defective"),
    ("human_def", "#d95f02", "Human main = defective"),
    ("expert_def", "#7570b3", "Expert main = defective"),
)


def clean_label(series):
    text = series.astype(str).str.strip()
    lowered = text.str.lower()
    missing = series.isna() | lowered.isin(MISSING_STRINGS)
    return text.mask(missing, other=np.nan)


def ecdf_curve(values, n_points=400):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    values = np.sort(values)
    if len(values) == 0:
        return np.array([np.nan]), np.array([np.nan])
    positions = np.linspace(0, len(values) - 1, min(n_points, len(values))).astype(int)
    x = values[positions]
    y = (positions + 1) / len(values)
    return x, y


def load_quality_series(catalog_path=CATALOG):
    df = pd.read_csv(
        catalog_path,
        usecols=["quality_score", "main_label", "invalid_label", "main_label_expert"],
    )
    df["main_label"] = clean_label(df["main_label"])
    df["invalid_label"] = clean_label(df["invalid_label"])
    df["main_label_expert"] = clean_label(df["main_label_expert"])

    retained = ~(df["quality_score"] > QUALITY_THRESHOLD)
    valid_human = retained & ~df["invalid_label"].eq("invalid")
    expert = df["main_label_expert"].notna()
    expert_retained = expert & retained
    truth_main = df["main_label_expert"].eq("defective")
    human_main = df["main_label"].eq("defective")

    series = {
        "retained": df.loc[retained, "quality_score"].to_numpy(dtype=float),
        "expert_ok": df.loc[expert_retained & ~truth_main, "quality_score"].to_numpy(dtype=float),
        "human_def": df.loc[valid_human & human_main, "quality_score"].to_numpy(dtype=float),
        "expert_def": df.loc[expert_retained & truth_main, "quality_score"].to_numpy(dtype=float),
    }
    return series


def _text_width_in(fig, text, fontsize):
    artist = fig.text(0, 0, text, fontsize=fontsize, alpha=0)
    fig.canvas.draw()
    width = artist.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    artist.remove()
    return width


def _entry_width(text_in, handle_in, handle_pad_in):
    return handle_in + handle_pad_in + text_in


def _legend_geometry(fig, fontsize, axes_w_in):
    """Left column flush left; right column flush right, with space between them."""
    font_in = fontsize / 72.0
    handle_in = 2.2 * font_in
    handle_pad_in = 0.35 * font_in
    side_pad_in = 0.14
    row_h_in = 1.12 * font_in
    pad_y_in = 0.30 * font_in
    row_items = []
    gaps = []
    for row in LEGEND_ROWS:
        left_color, left_ls, left_text = row[0]
        left_text_in = _text_width_in(fig, left_text, fontsize)
        left_w = _entry_width(left_text_in, handle_in, handle_pad_in)
        placed = [(side_pad_in, left_color, left_ls, left_text, left_text_in)]
        if len(row) == 2:
            right_color, right_ls, right_text = row[1]
            right_text_in = _text_width_in(fig, right_text, fontsize)
            right_w = _entry_width(right_text_in, handle_in, handle_pad_in)
            right_x = axes_w_in - side_pad_in - right_w
            placed.append((right_x, right_color, right_ls, right_text, right_text_in))
            gaps.append(right_x - (side_pad_in + left_w))
        row_items.append(placed)
    return {
        "handle_in": handle_in,
        "handle_pad_in": handle_pad_in,
        "row_h_in": row_h_in,
        "pad_y_in": pad_y_in,
        "block_h": len(LEGEND_ROWS) * row_h_in + 2 * pad_y_in,
        "min_gap": min(gaps) if gaps else 0.0,
        "row_items": row_items,
    }


def save_quality_score_figure(series, png_path, pdf_path):
    """Draw the quality-score CDFs and save PNG and PDF copies."""
    os.makedirs(os.path.dirname(os.path.abspath(png_path)) or ".", exist_ok=True)
    with plt.rc_context(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": LABEL_SIZE,
        }
    ):
        fig = plt.figure(figsize=(FIG_W, FIG_H))
        plot_rect = [0.15, 0.10, 0.81, 0.62]
        axes_w_in = plot_rect[2] * FIG_W
        legend = _legend_geometry(fig, LEGEND_SIZE, axes_w_in)
        if legend["min_gap"] < 0.28:
            raise RuntimeError(
                "Legend columns overlap or sit too close at fontsize "
                f"{LEGEND_SIZE}: gap {legend['min_gap']:.2f} in"
            )
        legend_h = legend["block_h"] / FIG_H
        gap = 0.010
        legend_rect = [
            plot_rect[0],
            plot_rect[1] + plot_rect[3] + gap,
            plot_rect[2],
            legend_h,
        ]
        ax = fig.add_axes(plot_rect)
        ax_leg = fig.add_axes(legend_rect)

        for key, color, label in SERIES:
            x, y = ecdf_curve(series[key])
            ax.plot(x, y, color=color, lw=LINE_WIDTH, label=label)
        ax.axvline(
            QUALITY_THRESHOLD,
            color="0.15",
            ls="--",
            lw=1.5,
            label="Threshold 0.1",
        )
        ax.set_xscale("log")
        ax.set_xlim(1e-16, 1.0)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Quality score", fontsize=LABEL_SIZE)
        ax.set_ylabel("Cumulative fraction", fontsize=LABEL_SIZE)
        ax.tick_params(axis="both", which="major", labelsize=TICK_SIZE, width=SPINE_WIDTH)
        ax.tick_params(axis="both", which="minor", width=SPINE_WIDTH * 0.7)
        ax.grid(True, which="both", ls=":", lw=0.6, alpha=0.7)
        for spine in ax.spines.values():
            spine.set_linewidth(SPINE_WIDTH)
            spine.set_color("black")

        ax_leg.set_xticks([])
        ax_leg.set_yticks([])
        ax_leg.set_xlim(0, 1)
        ax_leg.set_ylim(0, 1)
        for spine in ax_leg.spines.values():
            spine.set_linewidth(SPINE_WIDTH)
            spine.set_color("black")
        for row_index, placed in enumerate(legend["row_items"]):
            y_in = legend["block_h"] - (
                legend["pad_y_in"] + (row_index + 0.5) * legend["row_h_in"]
            )
            y = y_in / legend["block_h"]
            for cursor, color, linestyle, text, text_in in placed:
                x_handle = cursor / axes_w_in
                x_handle_end = (cursor + legend["handle_in"]) / axes_w_in
                ax_leg.plot(
                    [x_handle, x_handle_end],
                    [y, y],
                    transform=ax_leg.transAxes,
                    color=color,
                    linestyle=linestyle,
                    linewidth=2.2,
                    solid_capstyle="butt",
                    clip_on=False,
                )
                ax_leg.text(
                    (cursor + legend["handle_in"] + legend["handle_pad_in"]) / axes_w_in,
                    y,
                    text,
                    transform=ax_leg.transAxes,
                    fontsize=LEGEND_SIZE,
                    va="center",
                    ha="left",
                    color="black",
                    clip_on=False,
                )

        fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
        fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print(f"Saved {png_path}")
    print(f"Saved {pdf_path}")


def main():
    series = load_quality_series()
    for key, _, label in SERIES:
        print(f"{label}: {len(series[key])}")
    save_quality_score_figure(series, OUTPUT_PNG, OUTPUT_PDF)


if __name__ == "__main__":
    main()
