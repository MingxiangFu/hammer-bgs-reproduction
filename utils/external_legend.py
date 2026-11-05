"""Helpers for placing legends in a dedicated axes between title and plot.

This module is intentionally vendored beside each figure script directory
(e.g. ``ALL_ARTICLE_FIGURES/utils/``) so those directories can be copied to
another machine without depending on ``scripts/utils``. Keep copies in sync
when editing this file.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec, SubplotSpec
from matplotlib.legend import Legend
from matplotlib.legend_handler import HandlerBase
from matplotlib.patches import Rectangle


def estimate_legend_height_ratio(
    n_items: int,
    fig_height_inches: float,
    *,
    fontsize: float = 12,
    ncol: Optional[int] = None,
    min_ratio: float = 0.04,
    max_ratio: float = 0.35,
    row_scale: float = 1.0,
) -> float:
    """Estimate legend-row height as a fraction of figure height."""
    if n_items <= 0:
        return min_ratio

    ncol = ncol or min(n_items, 4)
    ncol = max(1, ncol)
    n_rows = int(np.ceil(n_items / ncol))

    # Convert font size (pt) to inches and add padding for legend frame/handle rows.
    row_height_in = (fontsize / 72.0) * 1.55 * row_scale
    legend_height_in = n_rows * row_height_in + 0.12
    ratio = legend_height_in / max(fig_height_inches, 1.0)
    return float(np.clip(ratio, min_ratio, max_ratio))


def estimate_title_height_ratio(
    fig_height_inches: float,
    *,
    fontsize: float = 16,
    min_ratio: float = 0.03,
    max_ratio: float = 0.12,
) -> float:
    """Estimate a compact title-row height as a fraction of figure height."""
    title_height_in = (fontsize / 72.0) * 1.8 + 0.08
    ratio = title_height_in / max(fig_height_inches, 1.0)
    return float(np.clip(ratio, min_ratio, max_ratio))


def place_legend_on_axis(
    legend_ax: Axes,
    handles: Sequence,
    labels: Sequence[str],
    *,
    fontsize: float = 12,
    ncol: Optional[int] = None,
    frameon: bool = False,
    loc: str = "center",
    **legend_kwargs,
) -> Legend:
    """Draw a legend inside a dedicated, axis-off legend panel."""
    legend_ax.set_axis_off()
    ncol = ncol or min(len(labels), 4)
    ncol = max(1, ncol)
    return legend_ax.legend(
        handles,
        labels,
        loc=loc,
        ncol=ncol,
        fontsize=fontsize,
        frameon=frameon,
        handlelength=1.6,
        handletextpad=0.5,
        columnspacing=1.0,
        borderaxespad=0.0,
        **legend_kwargs,
    )


def add_title_legend_plot_stack(
    fig: Figure,
    gridspec_cell: SubplotSpec,
    *,
    title: Optional[str] = None,
    title_fontsize: float = 16,
    legend_handles: Optional[Sequence] = None,
    legend_labels: Optional[Sequence[str]] = None,
    legend_fontsize: float = 12,
    legend_ncol: Optional[int] = None,
    legend_height_scale: float = 1.0,
    title_height_scale: float = 1.0,
    stack_hspace: float = 0.05,
    include_title_row: bool = True,
) -> Tuple[Optional[Axes], Optional[Axes], SubplotSpec]:
    """Reserve title and legend rows above a plot cell; return legend/title axes + plot spec."""
    n_items = len(legend_labels or [])
    fig_h = fig.get_figheight()

    height_ratios = []
    if include_title_row and title:
        height_ratios.append(
            estimate_title_height_ratio(fig_h, fontsize=title_fontsize) * title_height_scale
        )
    if n_items > 0:
        height_ratios.append(
            estimate_legend_height_ratio(
                n_items,
                fig_h,
                fontsize=legend_fontsize,
                ncol=legend_ncol,
                row_scale=legend_height_scale,
            )
        )
    height_ratios.append(1.0)

    if hasattr(gridspec_cell, 'subgridspec'):
        stack_gs = gridspec_cell.subgridspec(
            len(height_ratios),
            1,
            height_ratios=height_ratios,
            hspace=stack_hspace,
        )
    else:
        from matplotlib.gridspec import GridSpecFromSubplotSpec
        stack_gs = GridSpecFromSubplotSpec(
            len(height_ratios),
            1,
            subplot_spec=gridspec_cell,
            height_ratios=height_ratios,
            hspace=stack_hspace,
        )

    row = 0
    ax_title = None
    ax_legend = None

    if include_title_row and title:
        ax_title = fig.add_subplot(stack_gs[row])
        ax_title.set_axis_off()
        ax_title.text(
            0.5,
            0.5,
            title,
            transform=ax_title.transAxes,
            ha="center",
            va="center",
            fontsize=title_fontsize,
            fontweight="bold",
        )
        row += 1

    if n_items > 0:
        ax_legend = fig.add_subplot(stack_gs[row])
        place_legend_on_axis(
            ax_legend,
            legend_handles,
            legend_labels,
            fontsize=legend_fontsize,
            ncol=legend_ncol,
        )
        row += 1

    plot_spec = stack_gs[row]
    return ax_title, ax_legend, plot_spec


def create_single_panel_figure_with_external_legend(
    figsize: Tuple[float, float],
    *,
    title: Optional[str] = None,
    title_fontsize: float = 16,
    legend_handles: Optional[Sequence] = None,
    legend_labels: Optional[Sequence[str]] = None,
    legend_fontsize: float = 12,
    legend_ncol: Optional[int] = None,
    legend_height_scale: float = 1.0,
    title_height_scale: float = 1.0,
    stack_hspace: float = 0.06,
) -> Tuple[Figure, Axes, Optional[Axes], Optional[Axes]]:
    """Create a single-panel figure with optional title and external legend rows."""
    fig = plt.figure(figsize=figsize)
    # Prefer GridSpec for broader Matplotlib compatibility (add_gridspec is newer).
    gs = GridSpec(1, 1, figure=fig)
    ax_title, ax_legend, plot_spec = add_title_legend_plot_stack(
        fig,
        gs[0],
        title=title,
        title_fontsize=title_fontsize,
        legend_handles=legend_handles,
        legend_labels=legend_labels,
        legend_fontsize=legend_fontsize,
        legend_ncol=legend_ncol,
        legend_height_scale=legend_height_scale,
        title_height_scale=title_height_scale,
        stack_hspace=stack_hspace,
    )
    ax_plot = fig.add_subplot(plot_spec)
    return fig, ax_plot, ax_legend, ax_title


class HandlerInvisiblePatch(HandlerBase):
    """Legend handler that keeps text-only entries without reserving patch width."""

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        return [Rectangle((0, 0), 0, 0, linewidth=0, transform=trans)]


def compact_hist_legend_elements(
    n_all,
    n_bgs,
    *,
    all_color,
    bgs_color,
    shape_r_min_color,
    shape_r_max_color,
):
    """Build the top-row legend: series styles + SHAPE_R boundaries (no region counts)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    return [
        Patch(facecolor=all_color, alpha=0.85, label=f"DESI Bright Target (N={n_all:,})"),
        Patch(
            facecolor="none",
            edgecolor=bgs_color,
            linewidth=1.8,
            label=f"BGS BRIGHT Sample (N={n_bgs:,})",
        ),
        Line2D([0], [0], color=shape_r_min_color, linestyle="--", linewidth=2, label="SHAPE_R = 6.4"),
        Line2D([0], [0], color=shape_r_max_color, linestyle="--", linewidth=2, label="SHAPE_R = 25.6"),
    ]


def region_stats_legend_elements(
    all_below_min,
    all_middle,
    all_above_max,
    bgs_below_min,
    bgs_middle,
    bgs_above_max,
    n_all,
    n_bgs,
):
    """Build text-only legend entries for SHAPE_R region counts and percentages."""
    from matplotlib.lines import Line2D

    def _fmt(name, below, mid, above, n_tot):
        return (
            f"{name}: ≤6.4 / 6.4–25.6 / ≥25.6 = "
            f"{below:,} ({below / n_tot * 100:.1f}%) / "
            f"{mid:,} ({mid / n_tot * 100:.1f}%) / "
            f"{above:,} ({above / n_tot * 100:.1f}%)"
        )

    return [
        Line2D([0], [0], color="none", label=_fmt("DESI", all_below_min, all_middle, all_above_max, n_all)),
        Line2D([0], [0], color="none", label=_fmt("BGS", bgs_below_min, bgs_middle, bgs_above_max, n_bgs)),
    ]
