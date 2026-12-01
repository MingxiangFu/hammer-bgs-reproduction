"""Download Legacy Survey DR9 coadd and inverse-variance cutouts, then
measure how human-label accuracy depends on a physical aperture signal-to-noise
ratio.

The cutout service returns one uncompressed FITS file per galaxy. The primary
HDU is the grz image and the second HDU is the inverse variance, both with
shape (3, height, width). The plotted quality is the r-band flux
signal-to-noise ratio inside a circular aperture of radius 2 * SHAPE_R:

    SNR = sum(flux) / sqrt(sum(1 / ivar))

Pixels with non-positive inverse variance are left out. The ratio uses the
official image and its pixel variance. It is not the JPEG frequency-domain
ratio used in the earlier figure.

Run download and analyze as separate steps. A full download of the 3,960
expert galaxies is intended for a remote machine. Use --limit for a local
smoke test. Existing valid files are skipped, and files that fail the FITS
check are downloaded again.

Examples:

    python scripts/FIG15_accuracy_vs_observables.py download --limit 50 --workers 4
    python scripts/FIG15_accuracy_vs_observables.py analyze

    python scripts/FIG15_accuracy_vs_observables.py download --workers 4 --retries 5
    python scripts/FIG15_accuracy_vs_observables.py analyze
"""

import argparse
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

CATALOG = Path("data/labeled_catalog.csv")
FITS_DIR = Path("data/legacy_survey_fits")
OUTPUT_DIR = Path("output")
PAPER_STEM = "Fig15_accuracy_shape_flux_snr_global"
AUX_DIR = OUTPUT_DIR / "Fig15_accuracy_vs_observables"
PIXEL_SCALE = 0.262
CUTOUT_URL = "https://www.legacysurvey.org/viewer/fits-cutout"
LAYER = "ls-dr9"
BANDS = "grz"
APERTURE_SCALE = 2.0
N_BINS = 8
USER_AGENT = "bgs-hitl-fits-cutout/1.0"
MISSING = {"", "nan", "none", "na", "na_value", "null"}
LABEL_SIZE = 16
TICK_SIZE = 14
PANEL_SIZE = 15
COLOR = "#d95f02"
BLOCK = 2880


def clean_label(value):
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    if text.lower() in MISSING:
        return np.nan
    return text


def stamp_side(shape_r):
    """Pixel side of the classification cutout for this half-light radius."""
    if not np.isfinite(shape_r) or shape_r <= 6.4 or shape_r >= 25.6:
        return None
    if shape_r < 9.6:
        return 192
    if shape_r < 12.8:
        return 256
    if shape_r < 19.2:
        return 384
    return 512


def load_expert_sample(catalog):
    columns = [
        "index",
        "ra",
        "dec",
        "flux_r",
        "shape_r",
        "main_label",
        "main_label_expert",
    ]
    frame = pd.read_csv(catalog, usecols=columns)
    frame["main_label"] = frame["main_label"].map(clean_label)
    frame["main_label_expert"] = frame["main_label_expert"].map(clean_label)
    sample = frame.loc[frame["main_label_expert"].notna()].copy()
    sample["index"] = sample["index"].astype(int)
    sample["width"] = sample["shape_r"].map(stamp_side)
    sample = sample.loc[sample["width"].notna()].copy()
    sample["width"] = sample["width"].astype(int)
    sample["height"] = sample["width"]
    return sample.sort_values("index").reset_index(drop=True)


def cutout_url(ra, dec, side):
    query = urllib.parse.urlencode(
        {
            "ra": f"{ra:.7f}",
            "dec": f"{dec:.7f}",
            "pixscale": PIXEL_SCALE,
            "layer": LAYER,
            "width": int(side),
            "height": int(side),
            "bands": BANDS,
            "invvar": "True",
        }
    )
    return CUTOUT_URL + "?" + query


def _parse_header(handle):
    cards = []
    while True:
        card = handle.read(80)
        if len(card) != 80:
            raise ValueError("truncated FITS header")
        text = card.decode("ascii", errors="replace")
        cards.append(text)
        if text.startswith("END"):
            break
    consumed = 80 * len(cards)
    padding = (BLOCK - consumed % BLOCK) % BLOCK
    if padding and len(handle.read(padding)) != padding:
        raise ValueError("truncated FITS header padding")
    header = {}
    for card in cards:
        if card[8:10] != "= ":
            continue
        key = card[:8].strip()
        raw = card[10:].split("/", 1)[0].strip()
        if raw.startswith("'"):
            stop = raw.find("'", 1)
            raw = raw[1:stop] if stop > 0 else raw.strip("'")
        header[key] = raw.strip()
    return header


def _read_image(handle, header):
    if int(header.get("BITPIX", "0")) != -32:
        raise ValueError("expected 32-bit floating-point image")
    if int(header.get("NAXIS", "0")) != 3:
        raise ValueError("expected a 3-axis image")
    width = int(header["NAXIS1"])
    height = int(header["NAXIS2"])
    depth = int(header["NAXIS3"])
    count = width * height * depth
    payload = count * 4
    raw = handle.read(payload)
    if len(raw) != payload:
        raise ValueError("truncated image data")
    padding = (BLOCK - payload % BLOCK) % BLOCK
    if padding and len(handle.read(padding)) != padding:
        raise ValueError("truncated image padding")
    image = np.frombuffer(raw, dtype=">f4").reshape((depth, height, width))
    return np.array(image, dtype=np.float64)


def read_cutout(path):
    """Return the grz image and inverse variance, each shaped (3, height, width)."""
    with path.open("rb") as handle:
        primary = _parse_header(handle)
        image = _read_image(handle, primary)
        extension = _parse_header(handle)
        inverse_variance = _read_image(handle, extension)
    return primary, image, extension, inverse_variance


def validate_cutout(path, side):
    try:
        if not path.is_file() or path.stat().st_size < BLOCK * 2:
            return False, "file too small"
        primary, image, extension, inverse_variance = read_cutout(path)
    except Exception as exc:
        return False, str(exc)
    if primary.get("IMAGETYP", "").upper() != "IMAGE":
        return False, "primary HDU is not the coadd image"
    if extension.get("IMAGETYP", "").upper() != "INVVAR":
        return False, "second HDU is not the inverse variance"
    if primary.get("BANDS", "").strip() != BANDS:
        return False, "bands are not grz"
    expected = (3, int(side), int(side))
    if image.shape != expected or inverse_variance.shape != expected:
        return False, f"shape {image.shape} does not match {expected}"
    if not np.isfinite(image).any() or not np.isfinite(inverse_variance).any():
        return False, "image or inverse variance is entirely non-finite"
    return True, "ok"


def download_file(url, path, side, timeout):
    temporary = path.with_suffix(".fits.part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read()
        temporary.write_bytes(payload)
        temporary.replace(path)
    except Exception as exc:
        if temporary.exists():
            temporary.unlink()
        return False, f"{type(exc).__name__}: {exc}"
    ok, reason = validate_cutout(path, side)
    if not ok and path.exists():
        path.unlink()
    return ok, reason


def download_task(task, timeout, attempts):
    last_reason = "not attempted"
    for attempt in range(1, attempts + 1):
        ok, reason = download_file(task["url"], task["path"], task["side"], timeout)
        if ok:
            return {**task, "ok": True, "message": "ok", "attempts": attempt}
        last_reason = reason
        if "429" in reason:
            time.sleep(15.0 * attempt)
        else:
            time.sleep(min(2.0 * attempt, 8.0))
    return {**task, "ok": False, "message": last_reason, "attempts": attempts}


def select_pending(sample, fits_dir):
    pending = []
    ready = 0
    for row in sample.itertuples(index=False):
        path = fits_dir / f"{int(row.index)}.fits"
        ok, _reason = validate_cutout(path, row.width)
        if ok:
            ready += 1
            continue
        if path.exists():
            path.unlink()
        pending.append(
            {
                "index": int(row.index),
                "ra": float(row.ra),
                "dec": float(row.dec),
                "side": int(row.width),
                "url": cutout_url(row.ra, row.dec, row.width),
                "path": path,
            }
        )
    return pending, ready


def write_manifest(sample, fits_dir, manifest_path):
    rows = []
    for row in sample.itertuples(index=False):
        path = fits_dir / f"{int(row.index)}.fits"
        ok, reason = validate_cutout(path, row.width)
        rows.append(
            {
                "index": int(row.index),
                "ra": float(row.ra),
                "dec": float(row.dec),
                "shape_r": float(row.shape_r),
                "width": int(row.width),
                "height": int(row.height),
                "bytes": path.stat().st_size if path.is_file() else 0,
                "status": "ok" if ok else "failed",
                "message": reason,
            }
        )
    manifest = pd.DataFrame(rows)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)
    return manifest


def command_download(args):
    sample = load_expert_sample(args.catalog)
    if args.limit > 0:
        sample = sample.head(args.limit).copy()
    args.fits_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"targets={len(sample)} dir={args.fits_dir} workers={args.workers} "
        f"passes={args.retries}"
    )
    for pass_id in range(1, args.retries + 1):
        pending, ready = select_pending(sample, args.fits_dir)
        print(f"pass={pass_id} ready={ready} pending={len(pending)}")
        if not pending:
            break
        failures = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(download_task, task, args.timeout, 2) for task in pending
            ]
            for done, future in enumerate(as_completed(futures), start=1):
                result = future.result()
                if not result["ok"]:
                    failures += 1
                    print(
                        f"failed index={result['index']} attempts={result['attempts']} "
                        f"reason={result['message']}"
                    )
                elif done % 10 == 0 or done == len(pending):
                    print(f"downloaded {done}/{len(pending)}")
        if failures == 0:
            break
    manifest = write_manifest(sample, args.fits_dir, args.manifest)
    failed = int((manifest["status"] != "ok").sum())
    print(f"manifest={args.manifest} ok={(manifest['status'] == 'ok').sum()} failed={failed}")
    return 1 if failed else 0


def aperture_snr(image, inverse_variance, shape_r):
    """Flux SNR of one band inside a circle of radius 2 * SHAPE_R."""
    height, width = image.shape
    center = (width - 1) / 2.0
    yy, xx = np.ogrid[0:height, 0:width]
    radius = np.hypot(xx - center, yy - center)
    limit = APERTURE_SCALE * shape_r / PIXEL_SCALE
    usable = (
        (radius <= limit)
        & np.isfinite(image)
        & np.isfinite(inverse_variance)
        & (inverse_variance > 0)
    )
    count = int(usable.sum())
    if count < 10:
        return np.nan, count
    flux = float(image[usable].sum())
    variance = float(np.sum(1.0 / inverse_variance[usable]))
    if not np.isfinite(variance) or variance <= 0:
        return np.nan, count
    return flux / np.sqrt(variance), count


def measure_file(path, shape_r, side):
    ok, reason = validate_cutout(path, side)
    if not ok:
        return {"status": reason}
    _primary, image, _extension, inverse_variance = read_cutout(path)
    measured = {"status": "ok", "aperture_pixels": 0}
    for band, plane in (("g", 0), ("r", 1), ("z", 2)):
        value, count = aperture_snr(image[plane], inverse_variance[plane], shape_r)
        measured[f"snr_{band}"] = value
        measured["aperture_pixels"] = count
    return measured


def command_analyze(args):
    sample = load_expert_sample(args.catalog)
    if args.limit > 0:
        sample = sample.head(args.limit).copy()
    rows = []
    missing = 0
    for row in sample.itertuples(index=False):
        path = args.fits_dir / f"{int(row.index)}.fits"
        measured = measure_file(path, float(row.shape_r), int(row.width))
        if measured.get("status") != "ok":
            missing += 1
        rows.append(
            {
                "index": int(row.index),
                "ra": float(row.ra),
                "dec": float(row.dec),
                "shape_r": float(row.shape_r),
                "flux_r": float(row.flux_r),
                "width": int(row.width),
                "main_label": row.main_label,
                "main_label_expert": row.main_label_expert,
                "human_correct": bool(row.main_label == row.main_label_expert),
                **measured,
            }
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    aux = args.output_dir / "Fig15_accuracy_vs_observables"
    aux.mkdir(parents=True, exist_ok=True)
    measurements = pd.DataFrame(rows)
    measurements.to_csv(aux / "fits_snr_measurements.csv", index=False)
    usable = measurements.loc[
        (measurements["status"] == "ok") & (measurements["snr_r"] > 0)
    ].copy()
    nonpositive = 0
    if "snr_r" in measurements.columns:
        nonpositive = int((measurements["snr_r"] <= 0).sum())
    print(
        f"requested={len(sample)} measured={len(usable)} "
        f"missing_or_invalid={missing} nonpositive_r={nonpositive}"
    )
    if usable.empty:
        print("no positive r-band aperture SNR values to bin")
        return 1
    tables = []
    correct = usable["human_correct"].to_numpy()
    values = usable["snr_r"].to_numpy()
    for scheme in ("equal_width", "equal_count"):
        table = bin_accuracy(values, correct, args.bins, scheme)
        table.insert(0, "quantity", "snr_r")
        tables.append(table)
    binned = pd.concat(tables, ignore_index=True)
    binned.to_csv(aux / "fits_snr_bins.csv", index=False)
    draw(binned, aux / "fits_snr_accuracy")
    article = article_tables(measurements, args.bins)
    article.to_csv(aux / "article_accuracy_bins.csv", index=False)
    draw_article_global_band(
        article, measurements, args.output_dir / PAPER_STEM
    )
    print(binned.to_string(index=False))
    print(
        f"snr_r min={usable['snr_r'].min():.4g} "
        f"median={usable['snr_r'].median():.4g} "
        f"max={usable['snr_r'].max():.4g}"
    )
    print(f"accuracy={usable['human_correct'].mean():.4f}")
    return 0


def bin_accuracy(values, correct, n_bins, scheme, logarithmic=True):
    usable = np.isfinite(values) & np.isfinite(correct.astype(float))
    if logarithmic:
        usable = usable & (values > 0)
    coordinate = np.full(values.shape, np.nan)
    coordinate[usable] = np.log10(values[usable]) if logarithmic else values[usable]
    kept_index = np.flatnonzero(usable)
    kept = coordinate[kept_index]
    order = np.argsort(kept, kind="mergesort")
    if scheme == "equal_width":
        edges = np.linspace(kept.min(), kept.max(), n_bins + 1)
        edges[-1] = np.nextafter(edges[-1], np.inf)
        membership = np.digitize(kept, edges) - 1
        bin_ids = range(n_bins)
    elif scheme == "equal_count":
        membership = np.empty(kept.size, dtype=int)
        splits = np.array_split(order, n_bins)
        for bin_id, positions in enumerate(splits):
            membership[positions] = bin_id
        bin_ids = range(len(splits))
    else:
        raise ValueError(scheme)
    rows = []
    for bin_id in bin_ids:
        chosen = kept_index[membership == bin_id]
        count = int(chosen.size)
        if count == 0:
            continue
        accuracy = float(correct[chosen].mean())
        error = float(np.sqrt(max(accuracy * (1.0 - accuracy), 0.0) / count))
        bin_values = coordinate[chosen]
        low, high = np.percentile(bin_values, [15.865, 84.135])
        rows.append(
            {
                "scheme": scheme,
                "bin": int(bin_id),
                "n": count,
                "accuracy": accuracy,
                "error": error,
                "left": float(bin_values.min()),
                "right": float(bin_values.max()),
                "center": float(np.median(bin_values)),
                "x_low": float(low),
                "x_high": float(high),
            }
        )
    return pd.DataFrame(rows)


def draw(tables, stem):
    figure, axes = plt.subplots(1, 2, figsize=(9.4, 4.6), sharey=True)
    titles = ("equal_width", "equal_count")
    for axis, scheme in zip(axes, titles):
        table = tables.loc[tables["scheme"] == scheme].sort_values("bin")
        center = table["center"].to_numpy()
        accuracy = table["accuracy"].to_numpy()
        if scheme == "equal_count":
            for band, (_, row) in enumerate(table.iterrows()):
                axis.axvspan(
                    row["left"],
                    row["right"],
                    color="#f3f3f3" if band % 2 == 0 else "#e4e4e4",
                    zorder=0,
                    lw=0,
                )
            central = np.vstack(
                [center - table["x_low"].to_numpy(), table["x_high"].to_numpy() - center]
            )
            axis.errorbar(
                center,
                accuracy,
                xerr=np.maximum(central, 0.0),
                fmt="none",
                ecolor=COLOR,
                elinewidth=1.3,
                capsize=2.5,
                zorder=3,
            )
        axis.errorbar(
            center,
            accuracy,
            yerr=table["error"].to_numpy(),
            color=COLOR,
            marker="o",
            markersize=5,
            linewidth=1.6,
            capsize=3,
            zorder=4,
        )
        axis.set_xlabel(r"$\log_{10}$ r-band aperture SNR", fontsize=LABEL_SIZE)
        axis.set_ylabel("Accuracy", fontsize=LABEL_SIZE)
        low = float(np.min(accuracy - table["error"].to_numpy()))
        high = float(np.max(accuracy + table["error"].to_numpy()))
        axis.set_ylim(max(0.0, low - 0.08), min(1.05, max(high + 0.08, 1.0)))
        axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        axis.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        axis.tick_params(
            direction="in",
            top=True,
            right=True,
            labelsize=TICK_SIZE,
            width=1.1,
            length=5,
        )
    for axis, label in zip(axes, ["(a) equal width", "(b) equal count"]):
        axis.text(
            0.03,
            0.96,
            label,
            transform=axis.transAxes,
            va="top",
            ha="left",
            fontsize=PANEL_SIZE,
        )
    figure.tight_layout()
    figure.savefig(stem.with_suffix(".pdf"))
    figure.savefig(stem.with_suffix(".png"), dpi=160)
    plt.close(figure)


ARTICLE_X = {
    "shape_r": ("SHAPE_R (arcsec)", False, [10, 15, 20, 25], "%.0f"),
    "flux_r": (r"$\log_{10}$ flux$_r$ (nanomaggy)", True, [1, 2, 3, 4], "%.0f"),
    "snr_r": (r"$\log_{10}$ SNR$_r$", True, [0, 1, 2, 3, 4], "%.0f"),
}


def article_tables(measurements, n_bins):
    usable = measurements.loc[
        (measurements["status"] == "ok") & (measurements["snr_r"] > 0)
    ].copy()
    correct = usable["human_correct"].to_numpy()
    tables = []
    for quantity, (_label, logarithmic, _ticks, _fmt) in ARTICLE_X.items():
        table = bin_accuracy(
            usable[quantity].to_numpy(), correct, n_bins, "equal_count", logarithmic
        )
        table.insert(0, "quantity", quantity)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def draw_article(tables, stem):
    """One-row figure for the two-column article: size, flux, and aperture SNR."""
    figure, axes = plt.subplots(1, 3, figsize=(7.6, 3.75), sharey=True)
    y_ticks = [0.6, 0.7, 0.8, 0.9, 1.0]
    for axis, (quantity, (label, _logarithmic, ticks, fmt)) in zip(axes, ARTICLE_X.items()):
        table = tables.loc[tables["quantity"] == quantity].sort_values("bin")
        center = table["center"].to_numpy()
        accuracy = table["accuracy"].to_numpy()
        for band, (_, row) in enumerate(table.iterrows()):
            axis.axvspan(
                row["left"],
                row["right"],
                color="#f3f3f3" if band % 2 == 0 else "#e4e4e4",
                zorder=0,
                lw=0,
            )
        central = np.vstack(
            [center - table["x_low"].to_numpy(), table["x_high"].to_numpy() - center]
        )
        axis.errorbar(
            center,
            accuracy,
            xerr=np.maximum(central, 0.0),
            fmt="none",
            ecolor=COLOR,
            elinewidth=1.2,
            capsize=2.0,
            zorder=3,
        )
        axis.errorbar(
            center,
            accuracy,
            yerr=table["error"].to_numpy(),
            color=COLOR,
            marker="o",
            markersize=4.2,
            linewidth=1.4,
            capsize=2.2,
            zorder=4,
        )
        span = float(table["right"].max() - table["left"].min())
        pad = 0.04 * span
        axis.set_xlim(float(table["left"].min()) - pad, float(table["right"].max()) + pad)
        axis.set_xticks(ticks)
        axis.xaxis.set_major_formatter(FormatStrFormatter(fmt))
        axis.set_ylim(0.55, 1.02)
        axis.set_yticks(y_ticks)
        axis.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        axis.set_xlabel(label, fontsize=12)
        axis.tick_params(
            direction="in", top=True, right=True, labelsize=10, width=0.9, length=3.5
        )
    axes[0].set_ylabel("Accuracy", fontsize=12)
    accuracy_proxy = plt.Line2D(
        [0], [0], color=COLOR, marker="o", markersize=5.5, linewidth=1.6
    )
    central_proxy = plt.Line2D([0], [0], color=COLOR, linewidth=1.8, marker="|", markersize=10)
    span_proxy = Patch(facecolor="#e4e4e4", edgecolor="none")
    figure.legend(
        [accuracy_proxy, central_proxy, span_proxy],
        ["Accuracy, 1σ", "Central 68% of x", "Full range of bin"],
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=12,
        bbox_to_anchor=(0.55, 1.01),
        handlelength=1.8,
        columnspacing=1.2,
    )
    for axis, label in zip(axes, ["(a)", "(b)", "(c)"]):
        axis.text(
            0.04, 0.96, label, transform=axis.transAxes, va="top", ha="left", fontsize=11
        )
    figure.tight_layout(rect=(0, 0, 1, 0.86))
    figure.savefig(stem.with_suffix(".pdf"))
    figure.savefig(stem.with_suffix(".png"), dpi=200)
    plt.close(figure)


def draw_article_global_band(tables, measurements, stem):
    """Same article figure, with the catalog accuracy and its 1σ interval shaded."""
    usable = measurements.loc[
        (measurements["status"] == "ok") & (measurements["snr_r"] > 0)
    ]
    catalog_accuracy = float(usable["human_correct"].mean())
    catalog_count = int(len(usable))
    catalog_error = float(
        np.sqrt(catalog_accuracy * (1.0 - catalog_accuracy) / catalog_count)
    )
    figure, axes = plt.subplots(1, 3, figsize=(7.6, 4.15), sharey=True)
    y_ticks = [0.6, 0.7, 0.8, 0.9, 1.0]
    for axis, (quantity, (label, _logarithmic, ticks, fmt)) in zip(axes, ARTICLE_X.items()):
        table = tables.loc[tables["quantity"] == quantity].sort_values("bin")
        center = table["center"].to_numpy()
        accuracy = table["accuracy"].to_numpy()
        for band, (_, row) in enumerate(table.iterrows()):
            axis.axvspan(
                row["left"],
                row["right"],
                color="#f3f3f3" if band % 2 == 0 else "#e4e4e4",
                zorder=0,
                lw=0,
            )
        axis.axhspan(
            catalog_accuracy - catalog_error,
            catalog_accuracy + catalog_error,
            color=COLOR,
            alpha=0.35,
            zorder=1,
            lw=0,
        )
        central = np.vstack(
            [center - table["x_low"].to_numpy(), table["x_high"].to_numpy() - center]
        )
        axis.errorbar(
            center,
            accuracy,
            xerr=np.maximum(central, 0.0),
            fmt="none",
            ecolor=COLOR,
            elinewidth=1.2,
            capsize=2.0,
            zorder=3,
        )
        axis.errorbar(
            center,
            accuracy,
            yerr=table["error"].to_numpy(),
            color=COLOR,
            marker="o",
            markersize=4.2,
            linewidth=1.4,
            capsize=2.2,
            zorder=4,
        )
        span = float(table["right"].max() - table["left"].min())
        pad = 0.04 * span
        axis.set_xlim(float(table["left"].min()) - pad, float(table["right"].max()) + pad)
        axis.set_xticks(ticks)
        axis.xaxis.set_major_formatter(FormatStrFormatter(fmt))
        axis.set_ylim(0.55, 1.02)
        axis.set_yticks(y_ticks)
        axis.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        axis.set_xlabel(label, fontsize=12)
        axis.tick_params(
            direction="in", top=True, right=True, labelsize=10, width=0.9, length=3.5
        )
    axes[0].set_ylabel("Accuracy", fontsize=12)
    accuracy_proxy = plt.Line2D(
        [0], [0], color=COLOR, marker="o", markersize=5.5, linewidth=1.6
    )
    central_proxy = plt.Line2D([0], [0], color=COLOR, linewidth=1.8, marker="|", markersize=10)
    span_proxy = Patch(facecolor="#e4e4e4", edgecolor="none")
    global_proxy = Patch(facecolor=COLOR, alpha=0.35, edgecolor="none")
    figure.legend(
        [accuracy_proxy, central_proxy, span_proxy, global_proxy],
        ["Accuracy, 1σ", "Central 68% of x", "Full range of bin", "Catalog accuracy, 1σ"],
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=12,
        bbox_to_anchor=(0.55, 1.02),
        handlelength=1.6,
        columnspacing=1.2,
    )
    for axis, label in zip(axes, ["(a)", "(b)", "(c)"]):
        axis.text(
            0.04, 0.96, label, transform=axis.transAxes, va="top", ha="left", fontsize=11
        )
    figure.tight_layout(rect=(0, 0, 1, 0.82))
    figure.savefig(stem.with_suffix(".pdf"))
    figure.savefig(stem.with_suffix(".png"), dpi=200)
    plt.close(figure)
    print(
        f"catalog_accuracy={catalog_accuracy:.6f} "
        f"catalog_error={catalog_error:.6f} n={catalog_count}"
    )


def command_figure(args):
    measurements = pd.read_csv(args.measurements)
    tables = article_tables(measurements, args.bins)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    aux = args.output_dir / "Fig15_accuracy_vs_observables"
    aux.mkdir(parents=True, exist_ok=True)
    tables.to_csv(aux / "article_accuracy_bins.csv", index=False)
    draw_article_global_band(
        tables, measurements, args.output_dir / PAPER_STEM
    )
    print(tables.to_string(index=False))
    return 0


def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--catalog", type=Path, default=CATALOG)
    common.add_argument("--fits-dir", type=Path, default=FITS_DIR)
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)

    download = subcommands.add_parser("download", parents=[common])
    download.add_argument("--limit", type=int, default=0, help="Download only the first N expert galaxies. 0 means all.")
    download.add_argument("--workers", type=int, default=4)
    download.add_argument("--retries", type=int, default=4, help="Verification passes, including the first download.")
    download.add_argument("--timeout", type=float, default=120.0)
    download.add_argument("--manifest", type=Path, default=AUX_DIR / "download_manifest.csv")
    download.set_defaults(func=command_download)

    analyze = subcommands.add_parser("analyze", parents=[common])
    analyze.add_argument("--limit", type=int, default=0, help="Analyze only the first N expert galaxies. 0 means all.")
    analyze.add_argument("--bins", type=int, default=N_BINS)
    analyze.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    analyze.set_defaults(func=command_analyze)

    figure = subcommands.add_parser("figure")
    figure.add_argument("--measurements", type=Path, default=AUX_DIR / "fits_snr_measurements.csv")
    figure.add_argument("--bins", type=int, default=N_BINS)
    figure.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    figure.set_defaults(func=command_figure)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
