import os
import random
import argparse
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import yaml
import json


def load_font(size: int = 24) -> ImageFont.ImageFont:
    """Return a TrueType font of given *size* if possible.

    1. Attempt common system font paths (macOS, Linux, Windows).
    2. Fallback to the font discovered by *matplotlib* (usually DejaVuSans).
    3. As a last resort, use PIL's built-in default font (fixed size).
    """

    # Candidate font paths for various OSes
    candidates = [
        # macOS supplemental fonts
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Helvetica.ttf",
        # Older macOS path
        "/System/Library/Fonts/Arial.ttf",
        # Common Linux path (DejaVu)
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        # Liberation (also common on Linux)
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]

    # Windows default fonts (if script is executed on Windows machine)
    if os.name == "nt":
        candidates.extend([
            os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts", "arial.ttf"),
            os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts", "ARIAL.TTF"),
        ])

    for font_path in candidates:
        if os.path.exists(font_path):
            try:
                return ImageFont.truetype(font_path, size)
            except Exception:
                # Keep searching other candidates
                print(f"Warning: could not load font {font_path}")

    # Try to leverage matplotlib's font manager (typically ships DejaVu)
    try:
        import matplotlib.font_manager as fm

        ttf_path = fm.findfont("DejaVu Sans")
        if os.path.exists(ttf_path):
            return ImageFont.truetype(ttf_path, size)
    except Exception:
        pass

    # Final fallback to PIL default (fixed small size)
    print(
        "Warning: falling back to PIL built-in font which has fixed size; text size may not scale as expected."
    )
    return ImageFont.load_default()


def build_bins(start: float = 0.0, stop: float = 0.6, step: float = 0.1) -> List[Tuple[float, float]]:
    """Return list of (low, high) tuples for redshift bins."""
    edges = np.arange(start, stop + 1e-6, step)
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


def select_sample_indices(
    df: pd.DataFrame,
    label: str,
    z_low: float,
    z_high: float,
    n_per_bin: int = 2,
    seed: int = 42,
) -> List[int]:
    """Filter dataframe by label and redshift range then randomly sample indices.

    If the number of available samples in the specified redshift bin is less than
    *n_per_bin*, **do not** duplicate indices. Instead, return the (shuffled)
    list of available indices as-is. The caller is responsible for handling
    fewer-than-expected samples (it already draws a gray placeholder when no
    image path is provided).
    """
    subset = df[(df["main_label"] == label) & (df["secondary_label"] == label) & (df["DESIDR1_Z"] >= z_low) & (df["DESIDR1_Z"] < z_high)]
    idx_list = subset["index"].dropna().astype(int).tolist()
    if len(idx_list) == 0:
        return []
    random.Random(seed).shuffle(idx_list)
    if len(idx_list) >= n_per_bin:
        return idx_list[: n_per_bin]
    # If fewer than required, return available indices (no duplication)
    return idx_list


def resolve_image_path(idx: int, image_dir: str) -> str:
    """Return path to image file (jpg or png). If not found returns empty string."""
    for ext in (".jpg", ".png"):
        path = os.path.join(image_dir, f"{idx}{ext}")
        if os.path.exists(path):
            return path
    return ""


def _draw_left_label_separator(
    draw: ImageDraw.ImageDraw,
    y: float,
    label_space_left: int,
    line_width: int = 4,
) -> None:
    """Draw a horizontal separator confined to the left label column."""
    draw.line([(0, y), (label_space_left, y)], fill="black", width=line_width)


def _row_group_separator_y(
    row_below: int,
    label_space_top: int,
    padding: int,
    sample_size: int,
) -> float:
    """Return the y-coordinate midway through padding below *row_below*."""
    return (
        label_space_top
        + padding
        + (row_below + 1) * (sample_size + padding)
        - padding / 2.0
    )


def create_grid_image(
    images: Dict[Tuple[int, int], Tuple[str, int]],
    category_labels: List[str],
    bin_labels: List[str],
    layout: str,
    sample_size: int,
    padding: int,
    label_space_left: int,
    label_space_top: int,
    index_font_size: int,
    placeholder_color: str = "lightgray",
    out_path: str = "redshift_class_grid.png",
):
    """Draw the composite grid image with labels.

    layout:
      - categories_as_rows: each row is a category, each redshift bin spans two columns
      - categories_as_columns: each column is a category, each redshift bin spans two rows
    """
    if layout == "categories_as_rows":
        rows = len(category_labels)
        cols = len(bin_labels) * 2
    elif layout == "categories_as_columns":
        rows = len(bin_labels) * 2
        cols = len(category_labels)
    else:
        raise ValueError(
            f"Unsupported layout '{layout}'. "
            "Expected 'categories_as_rows' or 'categories_as_columns'."
        )

    width = label_space_left + padding + cols * sample_size + (cols - 1) * padding + padding
    height = label_space_top + padding + rows * sample_size + (rows - 1) * padding + padding

    bg = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(bg)

    font_bin = load_font(font_size_bin)
    font_cat = load_font(font_size_category)
    font_index = load_font(index_font_size)

    if layout == "categories_as_rows":
        # Column (bin) labels centered over the two-image block
        for b_idx, b_label in enumerate(bin_labels):
            col0 = b_idx * 2
            x0 = label_space_left + padding + col0 * (sample_size + padding)
            x_center = x0 + sample_size + padding / 2.0
            draw.text(
                (x_center, label_space_top / 2),
                b_label,
                fill="black",
                anchor="mm",
                font=font_bin,
                align="center",
            )

        # Row (category) labels
        for r_idx, r_label in enumerate(category_labels):
            y0 = label_space_top + padding + r_idx * (sample_size + padding) + sample_size / 2
            draw.text(
                (label_space_left / 2, y0),
                r_label,
                fill="black",
                anchor="mm",
                font=font_cat,
                align="center",
            )
    else:
        # Left-side header and separators for redshift bins (confined to label column)
        _draw_left_label_separator(draw, label_space_top+10, label_space_left)
        for b_idx in range(len(bin_labels) - 1):
            row_below = b_idx * 2 + 1
            y_sep = _row_group_separator_y(row_below, label_space_top, padding, sample_size)
            _draw_left_label_separator(draw, y_sep, label_space_left)

        draw.text(
            (label_space_left / 2, label_space_top / 2),
            "Redshift\nRange",
            fill="black",
            anchor="mm",
            font=font_cat,
            align="center",
        )

        # Column (category) labels centered over each column
        for c_idx, c_label in enumerate(category_labels):
            x0 = label_space_left + padding + c_idx * (sample_size + padding) + sample_size / 2
            draw.text(
                (x0, label_space_top / 2),
                c_label,
                fill="black",
                anchor="mm",
                font=font_cat,
                align="center",
            )

        # Row (bin) labels centered over the two-image block
        for b_idx, b_label in enumerate(bin_labels):
            row0 = b_idx * 2
            y0 = label_space_top + padding + row0 * (sample_size + padding)
            y_center = y0 + sample_size + padding / 2.0
            draw.text(
                (label_space_left / 2, y_center),
                b_label,
                fill="black",
                anchor="mm",
                font=font_bin,
                align="center",
            )

    # Helper to draw index overlay on thumbnail
    def _overlay_index(thumb: Image.Image, idx_val: int):
        if idx_val is None:
            return thumb
        draw_t = ImageDraw.Draw(thumb)
        txt = str(idx_val)
        pad = 4
        w, h = draw_t.textbbox((0, 0), txt, font=font_index)[2:]
        draw_t.rectangle([0, 0, w + pad * 2, h + pad * 2], fill=(0, 0, 0, 128))
        draw_t.text((pad, pad), txt, font=font_index, fill="white")
        return thumb

    # Place images
    for (r, c), (img_path, idx_val) in images.items():
        x = label_space_left + padding + c * (sample_size + padding)
        y = label_space_top + padding + r * (sample_size + padding)
        if img_path and os.path.exists(img_path):
            with Image.open(img_path) as im:
                im = im.resize((sample_size, sample_size), Image.Resampling.LANCZOS)
                im = _overlay_index(im, idx_val)
                bg.paste(im, (x, y))
        else:
            im = Image.new("RGB", (sample_size, sample_size), placeholder_color)
            im = _overlay_index(im, idx_val)
            bg.paste(im, (x, y))

    bg.save(out_path)
    print(f"Grid saved to {out_path}")

def main():
    parser = argparse.ArgumentParser(description="Visualize galaxy samples across redshift bins and main labels.")
    parser.add_argument("--csv", default="data/labeled_catalog-z-mass_emline.csv", help="Path to CSV catalog containing labels and redshift.")
    parser.add_argument("--image_dir", default="data/BGS_ALL_jpg_128", help="Directory containing galaxy images named <index>.jpg/.png")
    parser.add_argument("--output", default="output/Fig10_redshift_main_label_grid.png", help="Output image filename (PNG)")
    parser.add_argument("--sample_size", type=int, default=128, help="Size of each thumbnail image in pixels")
    parser.add_argument("--padding", type=int, default=10, help="Padding between images in pixels")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--zerr_max", type=float, default=0.0001, help="Maximum allowed DESIDR1_ZERR for valid objects")
    parser.add_argument("--font_size_bin", type=int, default=36, help="Font size for redshift-bin titles")
    parser.add_argument("--font_size_category", type=int, default=28, help="Font size for category labels (rows)")
    parser.add_argument("--index_font_size", type=int, default=30, help="Font size for index overlay")
    parser.add_argument(
        "--layout",
        choices=["categories_as_rows", "categories_as_columns"],
        default="categories_as_columns",
        help=(
            "Grid orientation: categories_as_rows (default) places one category per row and "
            "two samples per redshift bin across columns; categories_as_columns swaps axes so "
            "each category occupies one column and each redshift bin spans two rows."
        ),
    )
    # YAML/JSON config
    parser.add_argument("--config", help="YAML config file to load settings from")
    parser.add_argument("--save_config", help="Save current settings to YAML config file")
    # Display name mapping
    parser.add_argument("--display_name_map_file", default="data/Fig10_display_names.yaml", help="YAML/JSON file mapping class names to display names")
    args = parser.parse_args()

    # -------------------------- Config handling -------------------------
    def _load_yaml(path):
        try:
            with open(path, "r") as f:
                return yaml.safe_load(f) or {}
        except Exception as e:
            print(f"Warning: failed to read config {path}: {e}")
            return {}

    if args.config and os.path.exists(args.config):
        cfg = _load_yaml(args.config)
        # Override args with cfg content (only keys present)
        for k, v in cfg.items():
            if hasattr(args, k):
                setattr(args, k, v)

    # Save current args if requested
    if args.save_config:
        try:
            with open(args.save_config, "w") as f:
                yaml.dump(vars(args), f, default_flow_style=False)
            print(f"Configuration saved to {args.save_config}")
        except Exception as e:
            print(f"Failed to save configuration: {e}")

    # Display name mapping
    display_name_map = {}
    if args.display_name_map_file and os.path.exists(args.display_name_map_file):
        try:
            with open(args.display_name_map_file, "r") as f:
                if args.display_name_map_file.endswith(".json"):
                    display_name_map = json.load(f)
                else:
                    display_name_map = yaml.safe_load(f) or {}
        except Exception as e:
            print(f"Warning: failed to load display_name_map_file: {e}")

    random.seed(args.seed)
    np.random.seed(args.seed)

    # Load data
    print(f"Loading catalog: {args.csv}")
    df = pd.read_csv(args.csv)

    # Basic sanity checks
    required_cols = [
        "main_label",
        "DESIDR1_Z",
        "DESIDR1_ZERR",
        "DESIDR1_ZWARN",
        "index",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")

    # Filter valid rows (similar to z_relation_test.py)
    df_valid = df[
        (df["DESIDR1_Z"] < 0.6)
        & (df["DESIDR1_ZERR"] < args.zerr_max)
        & (df["DESIDR1_ZWARN"] == 0)
    ].copy()

    print(f"Valid sample count: {len(df_valid)}")

    # Define main label categories (7 rows)
    categories = [
        "barred_spirals",
        "unbarred_spirals",
        "edge_on_with_bulge",
        "edge_on_no_bulge",
        "smooth",
        "irregular",
        "defective",
    ]

    # Build redshift bins
    bins = build_bins(0.0, 0.6, 0.1)
    bin_labels = [f"{lo:.1f}-{hi:.1f}" for lo, hi in bins]

    # Convenience local variables for font sizes
    global font_size_bin, font_size_category
    font_size_bin = args.font_size_bin
    font_size_category = args.font_size_category

    # Prepare image mapping dict key=(row, col)
    images: Dict[Tuple[int, int], Tuple[str, int]] = {}

    for cat_idx, label in enumerate(categories):
        for b_idx, (lo, hi) in enumerate(bins):
            inds = select_sample_indices(
                df_valid,
                label,
                lo,
                hi,
                n_per_bin=2,
                seed=args.seed + cat_idx * 10 + b_idx,
            )
            for i_img in range(2):
                if args.layout == "categories_as_rows":
                    row_idx = cat_idx
                    col_idx = b_idx * 2 + i_img
                else:
                    row_idx = b_idx * 2 + i_img
                    col_idx = cat_idx

                img_path = ""
                idx_val = None
                if i_img < len(inds):
                    idx_val = inds[i_img]
                    img_path = resolve_image_path(idx_val, args.image_dir)
                images[(row_idx, col_idx)] = (img_path, idx_val)

    # Helper to convert escaped \n
    def _nl(txt):
        return txt.replace("\\n", "\n")

    labels_display = []
    for lbl in categories:
        disp = display_name_map.get(lbl, lbl.replace("_", " "))
        labels_display.append(_nl(disp))

    # Create grid image
    create_grid_image(
        images,
        category_labels=labels_display,
        bin_labels=bin_labels,
        layout=args.layout,
        sample_size=args.sample_size,
        padding=args.padding,
        label_space_left=140,
        label_space_top=50,
        index_font_size=args.index_font_size,
        out_path=args.output,
    )


if __name__ == "__main__":
    main() 