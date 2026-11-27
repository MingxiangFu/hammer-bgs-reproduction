#!/usr/bin/env python
"""
Compare redshift evolution of galaxy morphological category fractions across multiple label columns.

This script generalises `z_relation_test.py` by:
1. Allowing a list of label columns (e.g. `main_label`, `main_label_expert`, `main_label_auto`, …).
2. For each stellar-mass subset (low mass and high mass) it plots the redshift evolution of the
   fractions of the merged morphological classes (`disk`, `smooth`, `irregular`).
   • Same **morphological class** → same colour.
   • Different **label columns**       → different line styles / markers.
3. Produces two figures  – one for the low-mass subset and one for the high-mass subset –
   saved under `./output/`.

The details of data cleaning, label merging and error computation follow `utils.plot_z_relation`.
Run the script directly (no arguments required). Adjust CONFIG section as needed.
"""

import os
import sys
from typing import List, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

# Allow running from this scripts/ directory or the ALL_ARTICLE_FIGURES root.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ARTICLE_ROOT = os.path.dirname(_SCRIPT_DIR)
if _ARTICLE_ROOT not in sys.path:
    sys.path.insert(0, _ARTICLE_ROOT)

from utils.plot_z_relation import (  # noqa: E402
    merge_and_build_pairs,
    process_data,
    plot_single_data_adv,
    color_schemes,
)
from utils.external_legend import (  # noqa: E402
    estimate_legend_height_ratio,
    estimate_title_height_ratio,
    place_legend_on_axis,
)

# ---------- CONFIG --------------------------------------------------------------------------------
CSV_PATH = 'data/labeled_catalog-z-mass_emline.csv'
REDSHIFT_COL = 'DESIDR1_Z'
REDSHIFT_ERR_COL = 'DESIDR1_ZERR'
REDSHIFT_ZWARN_COL = 'DESIDR1_ZWARN'

# Label columns to compare – adjust freely to available columns in the CSV
LABEL_COLS: List[str] = [
    'main_label',
    'model_score_main_label',
    'combined_score_main_label',
    'density_score_main_label',
]

# Mass settings
MASS_COL = 'MassEMLine_MASS_CG'
LOG10_MASS_THRESHOLD = 11  # low-mass < 10^11 M☉, high-mass ≥ 10^11 M☉

# Unified order for merged morphological classes – adjust to taste
CUSTOM_LABEL_ORDER = ['disk', 'smooth', 'irregular']

# Mapping from raw fine-grained labels to merged classes
LABEL_MAPPING: Dict[str, str] = {
    'barred_spirals': 'disk',
    'unbarred_spirals': 'disk',
    'edge_on_with_bulge': 'disk',
    'edge_on_no_bulge': 'disk',
    'irregular': 'irregular',
    'smooth': 'smooth',
}

# Output directory
OUTPUT_DIR = './output'

# Legend / title layout (title → label sources 2×2 → plot;
# morphology categories stay inside the axes as a compact 1×3 legend)
TITLE_FONTSIZE = 24
LEGEND_FONTSIZE = 20
AXIS_LABEL_FONTSIZE = 22
TICK_FONTSIZE = 20
LEGEND_HEIGHT_SCALE = 1.0
STACK_HSPACE = 0.2
# Original interior position for the short morphology legend
MORPH_LEGEND_LOC = (0.01, 0.86)
# --------------------------------------------------------------------------------------------------

# Style lists for different label columns (cyclic)
LINE_STYLES = ['-', '--', ':', '-.']
MARKERS = ['o', 's', '^', 'D']


# ---------- LOAD & PREPARE DATA -------------------------------------------------------------------
print('Reading catalogue …')
df = pd.read_csv(CSV_PATH)

# Basic validity mask (duplicate of the logic in z_relation_test.py)
print('Applying base quality cuts …')
base_mask = (
    df[REDSHIFT_COL] < 0.6
) & (
    df[REDSHIFT_ERR_COL] < 1e-4
) & (
    df[REDSHIFT_ZWARN_COL] == 0
) & (
    df[MASS_COL] > 0
) & (
    df['DESIDR1_SPECTYPE'] == 'GALAXY'
) & (
    df['DESIDR1_Z'] > 0
)

df_valid = df[base_mask].copy()
print(f'Total valid objects: {len(df_valid):,}')

# Pre-compute mass subsets
log_mass = np.log10(df_valid[MASS_COL])
low_mass_mask = log_mass < LOG10_MASS_THRESHOLD
high_mass_mask = ~low_mass_mask  # ≥ threshold

mass_subsets = [
    #(df_valid[low_mass_mask],  f'log₁₀(M/M☉) < {LOG10_MASS_THRESHOLD}',  'low_mass'),
    #(df_valid[high_mass_mask], f'log₁₀(M/M☉) ≥ {LOG10_MASS_THRESHOLD}', 'high_mass'),
    (df_valid[low_mass_mask],  r'Stellar Mass < $10^{11} M_\odot$',  'low_mass'),
    (df_valid[high_mass_mask], r'Stellar Mass ≥ $10^{11} M_\odot$', 'high_mass'),
]

# Create output directory if needed
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------- PROCESS & PLOT ------------------------------------------------------------------------
z_bins = np.linspace(0, 0.6, 30)

for subset_df, subset_name, subset_tag in mass_subsets:
    if subset_df.empty:
        print(f'Warning: subset "{subset_name}" is empty – skipping.')
        continue

    print(f'Processing subset: {subset_name} (N={len(subset_df)})')

    # For consistent colour mapping across label columns we use the same order once
    label_order = CUSTOM_LABEL_ORDER
    style_handles = []  # collect style legend handles

    # Build stacked layout: title → label-source legend (2×2) → plot.
    # Morphology legend is drawn inside the axes (original position).
    plot_title = f'Label fraction evolution – {subset_name}'
    fig = plt.figure(figsize=(12, 6.8))
    fig_h = fig.get_figheight()
    title_h = estimate_title_height_ratio(fig_h, fontsize=TITLE_FONTSIZE)
    # Reserve space for up to 4 label-source entries in a 2×2 grid.
    n_style_slots = max(len(LABEL_COLS), 1)
    style_h = estimate_legend_height_ratio(
        n_style_slots,
        fig_h,
        fontsize=LEGEND_FONTSIZE,
        ncol=2,
        row_scale=LEGEND_HEIGHT_SCALE,
    )
    gs = GridSpec(
        3,
        1,
        figure=fig,
        height_ratios=[title_h, style_h, 1.0],
        hspace=STACK_HSPACE,
    )

    ax_title = fig.add_subplot(gs[0])
    ax_title.set_axis_off()
    ax_title.text(
        0.5,
        0.5,
        plot_title,
        transform=ax_title.transAxes,
        ha='center',
        va='center',
        fontsize=TITLE_FONTSIZE,
        fontweight='bold',
    )

    ax_style_legend = fig.add_subplot(gs[1])
    ax = fig.add_subplot(gs[2])

    for idx, label_col in enumerate(LABEL_COLS):
        if label_col not in subset_df.columns:
            print(f'  • Column "{label_col}" not found in dataframe – skipping.')
            continue

        # ---- 过滤掉不属于关注类别 (CUSTOM_LABEL_ORDER) 的样本 ----
        filtered_df = subset_df[subset_df[label_col].apply(
            lambda raw: LABEL_MAPPING.get(raw, raw) in CUSTOM_LABEL_ORDER
        )].copy()

        if filtered_df.empty:
            print(f'  • After filtering, no valid samples for column "{label_col}" – skipping.')
            continue

        # Build pair dict {merged_label: z_array}
        data_label_pair = merge_and_build_pairs(
            filtered_df,
            label_col=label_col,
            redshift_col=REDSHIFT_COL,
            label_mapping=LABEL_MAPPING,
        )

        # Compute statistics
        raw_counts, percentages, errs_sigma, z_centers = process_data(
            data_label_pair,
            z_bins,
            debug=False,
        )

        # Append label column name as suffix so legend entries are unique
        suffix = label_col
        percentages_named = {f'{lbl} ({suffix})': arr for lbl, arr in percentages.items()}
        errs_named        = {f'{lbl} ({suffix})': arr for lbl, arr in errs_sigma.items()}

        line_style = LINE_STYLES[idx % len(LINE_STYLES)]
        marker     = MARKERS[idx % len(MARKERS)]

        # Plot onto the shared axis (same colours per base label)
        plot_single_data_adv(
            ax,
            z_centers,
            percentages_named,
            errs_sigma=errs_named,
            shading_mode='band',
            line_style=line_style,
            marker=marker,
            title='',  # title lives in the dedicated title row
            label_order=label_order,
        )

        # Prepare style legend handle (only once per label column)
        handle_style = Line2D(
            [], [], color='k', linestyle=line_style, marker=marker,
            linewidth=2, markersize=6, label=label_col,
        )
        style_handles.append(handle_style)

    # Morphology legend stays inside the axes: 1 row × 3 columns
    cat_handles = [
        Line2D(
            [], [], color=color_schemes[i % len(color_schemes)],
            linestyle='-', marker='o', linewidth=2, markersize=6, label=lbl,
        )
        for i, lbl in enumerate(label_order)
    ]
    ax.legend(
        handles=cat_handles,
        loc=MORPH_LEGEND_LOC,
        ncol=3,
        frameon=False,
        fontsize=LEGEND_FONTSIZE,
    )

    # Label-source legend: 2 rows × 2 columns between title and plot
    place_legend_on_axis(
        ax_style_legend,
        style_handles,
        [h.get_label() for h in style_handles],
        fontsize=LEGEND_FONTSIZE,
        ncol=2,
    )

    # Axis formatting
    ax.set_xlabel('redshift', fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_ylabel('Percentage (%)', fontsize=AXIS_LABEL_FONTSIZE)
    ax.tick_params(axis='both', which='major', labelsize=TICK_FONTSIZE)
    ax.set_ylim(0, 100)

    panel = {'low_mass': 'a', 'high_mass': 'b'}.get(subset_tag, '')
    out_path = os.path.join(OUTPUT_DIR, f'Fig11{panel}_z_relation_compare_labels_{subset_tag}.png')
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'  → Saved figure to {out_path}')

print('All done.')
