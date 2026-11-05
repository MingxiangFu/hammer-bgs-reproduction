#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Sample Grid Visualizer
----------------------
Build a 2 × 2 image grid that contrasts original versus calibrated
predictions for a chosen category.

Quadrants (clock-wise from top-left):
1. Original ≠ category  &  Calibrated = category
2. Original = category  &  Calibrated = category
3. Original ≠ category  &  Calibrated ≠ category
4. Original = category  &  Calibrated ≠ category

The script is agnostic to catalog layout – you only need to specify:
* a column holding the image identifier (mapped to <id>.jpg)
* a column with the *original* label
* a column with the *calibrated* label

Example usage
-------------
python scripts/sample_grid_visualizer.py \
    --csv labeled_catalog_weighted.csv \
    --img-dir ../WebDemo2024/Dataset/BGS_ALL_jpg_128 \
    --category barred_spirals \
    --orig-col main_label \
    --cal-col combined_score_main_label

If titles or layout don’t meet your needs, tweak the parameters at
runtime (see --help) or modify the constants near the bottom.
"""
import argparse
import os
import random
from typing import List, Tuple

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------

def _autoload_font(size: int = 20) -> ImageFont.ImageFont:
    """Attempt to load a truetype font; fall back to Pillow default."""
    try:
        return ImageFont.truetype("/System/Library/Fonts/Arial.ttf", size)
    except (IOError, OSError):
        print("Arial.ttf not found, using default font")
        return ImageFont.load_default()

def _select_samples(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Return *n* random rows (or fewer if df is smaller)."""
    if len(df) <= n:
        return df.copy()
    return df.sample(n, random_state=seed)

def _build_quadrant_data(
    df: pd.DataFrame,
    category: str,
    orig_col: str,
    cal_col: str,
    samples_per_quadrant: int,
    seed: int,
) -> List[Tuple[str, pd.DataFrame]]:
    """Prepare title + dataframe pairs for all four quadrants."""

    masks = {
        "orig_eq": df[orig_col] == category,
        "orig_ne": df[orig_col] != category,
        "cal_eq": df[cal_col] == category,
        "cal_ne": df[cal_col] != category,
    }

    quadrant_defs = [
        ("Orig ≠ cat, Cal = cat", masks["orig_ne"] & masks["cal_eq"]),
        ("Orig = cat, Cal = cat", masks["orig_eq"] & masks["cal_eq"]),
        ("Orig ≠ cat, Cal ≠ cat", masks["orig_ne"] & masks["cal_ne"]),
        ("Orig = cat, Cal ≠ cat", masks["orig_eq"] & masks["cal_ne"]),
    ]

    quadrants = []
    for title, mask in quadrant_defs:
        subset = _select_samples(df[mask], samples_per_quadrant, seed)
        quadrants.append((title, subset))
    return quadrants

def _load_dataframe(path: str) -> pd.DataFrame:
    """Load a DataFrame from *path*, supporting CSV and HDF5 formats.

    If *path* ends with .csv or .txt the file is read via ``pd.read_csv``.
    For HDF5 files (extensions .h5, .hdf, .hdf5) we first attempt the default
    ``pd.read_hdf`` call.  When the store contains multiple keys, the first key
    is used automatically.
    """
    lower = path.lower()
    if lower.endswith((".csv", ".txt")):
        return pd.read_csv(path)
    elif lower.endswith((".h5", ".hdf5", ".hdf")):
        # Try the most common case – a single DataFrame stored without a key
        try:
            return pd.read_hdf(path)
        except (ValueError, KeyError):
            # Multiple keys – fall back to the first one in the store
            with pd.HDFStore(path, "r") as store:
                first_key = store.keys()[0]
            return pd.read_hdf(path, key=first_key)
    else:
        raise ValueError(f"Unsupported file format: {path}")

# -----------------------------------------------------------------------------
# Text measurement / rendering helpers
# (handles Pillow ≥10 where getsize()/textsize() were removed)
# -----------------------------------------------------------------------------


def _text_bbox(text: str, font: ImageFont.ImageFont) -> Tuple[int, int, int, int]:
    """Return (left, top, right, bottom) for *text* in *font*.

    Pillow ≥8 provides ``font.getbbox()``.  The returned box is relative to the
    text origin (baseline), so ``top`` is often non-zero.  Older Pillow falls
    back to ``getsize()`` and a (0, 0, w, h) box.
    """
    try:
        return font.getbbox(text)
    except AttributeError:
        width, height = font.getsize(text)
        return (0, 0, width, height)


def _measure_text(text: str, font: ImageFont.ImageFont) -> Tuple[int, int]:
    """Return (width, height) of *text* rendered in *font*."""
    left, top, right, bottom = _text_bbox(text, font)
    return right - left, bottom - top


def _render_text_image(
    text: str,
    font: ImageFont.ImageFont,
    fill=(0, 0, 0, 255),
) -> Image.Image:
    """Rasterize *text* onto a tight RGBA image without clipping.

    Using ``getbbox()`` size while drawing at ``(0, 0)`` clips glyphs whenever
    ``top``/``left`` are non-zero (common on Pillow ≥8 / FreeType).  Offset the
    draw origin by ``(-left, -top)`` so the full ink fits the measured box.
    """
    left, top, right, bottom = _text_bbox(text, font)
    width = max(right - left, 1)
    height = max(bottom - top, 1)
    text_img = Image.new("RGBA", (width, height), (255, 255, 255, 0))
    ImageDraw.Draw(text_img).text((-left, -top), text, fill=fill, font=font)
    return text_img

# -----------------------------------------------------------------------------
# Core drawing routine
# -----------------------------------------------------------------------------

def create_sample_grid(
    df: pd.DataFrame,
    category: str,
    img_dir: str,
    index_col: str,
    orig_col: str,
    cal_col: str,
    output_path: str,
    *,
    orig_name: str = "Original",
    cal_name: str = "Calibrated",
    img_size: int = 128,
    samples_per_row: int = 5,
    rows_per_quadrant: int = 2,
    border: int = 5,
    top_label_height: int = 30,
    left_label_width: int = 120,
    random_seed: int = 42,
    font_size: int = 20,
) -> None:
    """Create and save the 2×2 comparison grid."""

    # How many images will each quadrant contain?
    samples_per_quadrant = samples_per_row * rows_per_quadrant

    # Pick images for every quadrant
    quadrants = _build_quadrant_data(
        df, category, orig_col, cal_col, samples_per_quadrant, random_seed
    )

    # Geometry – quadrant dimensions exclude axis labels.
    quad_w = samples_per_row * (img_size + border) + border
    quad_h = rows_per_quadrant * (img_size + border) + border

    image_grid_w, image_grid_h = quad_w * 2, quad_h * 2

    canvas_w = left_label_width + image_grid_w
    canvas_h = top_label_height + image_grid_h

    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = _autoload_font(font_size)

    # Iterate over quadrants --------------------------------------------------
    for q_idx, (title, subset) in enumerate(quadrants):
        qx, qy = (q_idx % 2) * quad_w, (q_idx // 2) * quad_h

        # Offset by axis labels for absolute positioning
        abs_x0 = left_label_width + qx
        abs_y0 = top_label_height + qy

        # Optional quadrant background colours (only image area)
        if q_idx == 1:
            #bg_colour = (125, 255, 125)  # light green (Quadrant I, upper right)
            bg_colour = (80,255,80)
        elif q_idx == 2:
            #bg_colour = (255, 125, 125)  # light red (Quadrant III, lower left)
            bg_colour = (255,80,80)
        else:
            bg_colour = None
        if bg_colour:
            draw.rectangle(
                [abs_x0, abs_y0, abs_x0 + quad_w, abs_y0 + quad_h],
                fill=bg_colour,
            )

        # Draw images within this quadrant
        for i, (_, row) in enumerate(subset.iterrows()):
            col_idx, row_idx = i % samples_per_row, i // samples_per_row
            px = abs_x0 + border + col_idx * (img_size + border)
            py = abs_y0 + border + row_idx * (img_size + border)

            img_path = os.path.join(img_dir, f"{int(row[index_col])}.jpg")
            if os.path.exists(img_path):
                try:
                    img = Image.open(img_path).resize((img_size, img_size))
                    canvas.paste(img, (px, py))
                except Exception as exc:  # corrupted file etc.
                    _draw_placeholder(draw, px, py, img_size, font, str(exc))
            else:
                _draw_placeholder(draw, px, py, img_size, font, "missing")


    # Axis labels ------------------------------------------------------------
    horiz_labels = [
        f"{orig_name}: Others",
        f"{orig_name}: {category.replace('_', ' ').capitalize()}",
    ]
    for col_idx, text in enumerate(horiz_labels):
        # Rasterize via the same offset-aware path used for vertical labels so
        # Pillow ≥8 getbbox metrics do not clip glyphs on the canvas either.
        text_img = _render_text_image(text, font, fill=(0, 0, 0, 255))
        tw, th = text_img.size
        xx = left_label_width + col_idx * quad_w + (quad_w - tw) // 2
        yy = (top_label_height - th) // 2
        canvas.paste(text_img, (xx, yy), text_img)

    vert_labels = [
        f"{cal_name}: {category.replace('_', ' ').capitalize()}",
        f"{cal_name}: Others",
    ]

    for row_idx, text in enumerate(vert_labels):
        # Render text horizontally (offset-aware), then rotate 90° CCW
        text_img = _render_text_image(text, font, fill=(0, 0, 0, 255))
        rot = text_img.rotate(90, expand=True)
        rx, ry = rot.size
        px = (left_label_width - rx) // 2
        py = top_label_height + row_idx * quad_h + (quad_h - ry) // 2
        canvas.paste(rot, (px, py), rot)
    # Ensure destination directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    canvas.save(output_path)
    print(f"[✓] Grid saved to {output_path}")


def _draw_placeholder(draw: ImageDraw.ImageDraw, x: int, y: int, size: int,
                      font: ImageFont.ImageFont, msg: str = "?") -> None:
    """Render a gray square with a message when the target image is absent."""
    draw.rectangle([x, y, x + size, y + size], fill=(200, 200, 200), outline=(0, 0, 0))
    mw, mh = _measure_text(msg, font)
    draw.text((x + (size - mw) // 2, y + (size - mh) // 2), msg, fill=(0, 0, 0), font=font)

# -----------------------------------------------------------------------------
# CLI entry-point
# -----------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualise original vs calibrated label agreement for a category.")
    parser.add_argument("--orig-file", required=True, help="File (CSV/HDF5) containing the original labels.")
    parser.add_argument("--cal-file", required=True, help="File (CSV/HDF5) containing the calibrated labels.")
    parser.add_argument("--img-dir", required=True, help="Folder with <id>.jpg images.")
    parser.add_argument("--category", required=True, help="Target category to visualise.")
    parser.add_argument("--orig-col", required=True, help="Column with the original label.")
    parser.add_argument("--cal-col", required=True, help="Column with the calibrated label.")
    parser.add_argument("--index-col", default="index", help="Column mapping to image file names.")
    parser.add_argument("--output", default="output/category_sample_grid.png", help="Where to store the output image.")
    parser.add_argument("--orig-name", default="Original", help="Display name for original label source.")
    parser.add_argument("--cal-name", default="Calibrated", help="Display name for calibrated label source.")
    parser.add_argument("--img-size", type=int, default=128, help="Side length of each thumb (pixels).")
    parser.add_argument("--samples-per-row", type=int, default=4, help="#images per row inside each quadrant.")
    parser.add_argument("--rows-per-quadrant", type=int, default=3, help="#rows of images per quadrant.")
    parser.add_argument("--border", type=int, default=5, help="Padding between thumbs (pixels).")
    parser.add_argument("--top-label-height", type=int, default=60, help="Height reserved for top axis labels (pixels).")
    parser.add_argument("--left-label-width", type=int, default=60, help="Width reserved for left axis labels (pixels).")
    parser.add_argument("--font-size", type=int, default=44, help="Font size for axis labels.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible sampling.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    # ------------------------------------------------------------------
    # Load both label sources (CSV or HDF5) and prepare a merged dataframe
    # ------------------------------------------------------------------
    df_orig = _load_dataframe(args.orig_file)
    df_cal = _load_dataframe(args.cal_file)

    # Validate columns
    for col_name, df_, fname in [
        (args.index_col, df_orig, args.orig_file),
        (args.index_col, df_cal, args.cal_file),
    ]:
        if col_name not in df_.columns:
            raise KeyError(f"Index column '{col_name}' not found in {fname}")

    if args.orig_col not in df_orig.columns:
        raise KeyError(f"Column '{args.orig_col}' not found in {args.orig_file}")
    if args.cal_col not in df_cal.columns:
        raise KeyError(f"Column '{args.cal_col}' not found in {args.cal_file}")

    # Standardise column names to avoid duplicates after merge
    df_orig = df_orig[[args.index_col, args.orig_col]].rename(columns={args.orig_col: "orig_label"})
    df_cal = df_cal[[args.index_col, args.cal_col]].rename(columns={args.cal_col: "cal_label"})

    df_merged = pd.merge(df_orig, df_cal, on=args.index_col, how="inner")

    create_sample_grid(
        df=df_merged,
        category=args.category,
        img_dir=args.img_dir,
        index_col=args.index_col,
        orig_col="orig_label",
        cal_col="cal_label",
        output_path=args.output,
        img_size=args.img_size,
        samples_per_row=args.samples_per_row,
        rows_per_quadrant=args.rows_per_quadrant,
        border=args.border,
        top_label_height=args.top_label_height,
        left_label_width=args.left_label_width,
        font_size=args.font_size,
        random_seed=args.seed,
        orig_name=args.orig_name,
        cal_name=args.cal_name,
    )


if __name__ == "__main__":
    main() 

'''
python sample_grid_visualizer_for_gzd.py \
    --orig-file ../labeled_catalog_weighted.csv \
    --cal-file gzdecals_match_400k_smooth-5votes.csv \
    --orig-col main_label \
    --cal-col label \
    --orig-name Our \
    --cal-name GZD-5 \
    --category smooth \
    --img-dir ../../WebDemo2024/Dataset/BGS_ALL_jpg_128 \
    --output outout/gzd_smooth_comparison_grid-5votes.png
'''