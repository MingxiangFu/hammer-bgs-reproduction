# Reproducing the figures and tables

This repository reproduces the figures and quantitative tables of *A Visual Morphology Catalog of Galaxies from DESI BGS with Human-in-the-Loop Calibration* (submitted to ApJS). The released dataset is HAMMER-BGS (Human Annotated Morphology with Machine and Expert Refinement for BGS). Run the commands below from the repository root. Figures and tables are written to `output/`, and the output filenames follow the figure numbers in the paper.

Two products require data that are not distributed with this code, and one figure downloads cutouts while it runs. Section 5 describes these cases. The sky-coverage map in Fig. 2 requires the full DESI Legacy Surveys catalog. Fig. 15 measures an aperture signal-to-noise ratio on DR9 FITS cutouts. Comparisons that use Galaxy Zoo DECaLS (GZD) vote fractions require the official GZD tables.

## 1. Environment

Python 3.8 or a later release is required. Install the dependencies, then set `PYTHONPATH` so that the figure scripts can import the modules in `utils/`. Repeat the `PYTHONPATH` assignment in each new shell.

```bash
python -m pip install -r requirements.txt
export PYTHONPATH=.
mkdir -p output
```

## 2. Input data

HAMMER-BGS is distributed separately from this code. The release contains the morphology catalog, the DESI DR1 redshift and stellar-mass catalog, and one 128×128 RGB JPEG per galaxy. Full-size JPEGs and FITS cutouts are not in the release. Place the released files at the paths expected by the scripts:

| File | Path |
| --- | --- |
| Morphology catalog, `labeled_catalog.csv` | `data/labeled_catalog.csv` |
| DESI DR1 match, `labeled_catalog-z-mass_emline.csv` | `data/labeled_catalog-z-mass_emline.csv` |
| 128-pixel JPEGs from `BGS_ALL_jpg_128.zip` | `data/BGS_ALL_jpg_128/<index>.jpg` |

Unpacking `BGS_ALL_jpg_128.zip` creates the folder `BGS_ALL_jpg_128/`. Download locations are in [data/README.md](data/README.md). The repository already contains the smaller inputs used by individual figures: the Fig. 4 score file, the Fig. 5 index list, the Fig. 18 class probabilities, and the YAML configuration files.

Figs. 9, 10, and 11 read the redshift catalog. The image grids read `data/BGS_ALL_jpg_128/`. Fig. 15 downloads DR9 FITS cutouts. The remaining figures read the morphology catalog or a small file already stored in `data/`.

## 3. Figures

Fig. 1 is a schematic of the analysis workflow and is not produced by these scripts.

### Fig. 3 — neighbors before and after fine-tuning

This grid uses pre-cropped neighbor images rather than the full cutout directory. Under `data/Fig3_closest_samples/`, create one directory for each comparison:

```text
pre-edge_on_cosine/   finetuned-edge_on_cosine/
pre-star_cosine/      finetuned-star_cosine/
pre-mergers_cosine/   finetuned-mergers_cosine/
```

Name the images `0_*.jpg`, `1_*.jpg`, and so on, then run:

```bash
python scripts/FIG3_draw_comparison_sample_grids.py
```

The grid is written to `output/Fig3_comparison_sample_grids.jpg`.

### Fig. 4 — quality filter

Panel (a) shows the ten images used to initialize the quality filter. Panels (b) and (c) show the score distribution and examples on either side of the threshold 0.1.

```bash
python scripts/FIG4a_draw_quality_start_images.py
python scripts/FIG4bc_visualize_h5_scores.py --show_threshold_samples
```

Panel (a) is saved as `output/Fig4a_quality_startup_images.pdf` and `.png`. Panels (b) and (c) are saved in `output/Fig4bc_defective_shuffled_components_thresh_0.10_with_samples_seed_42/` as `Fig4b_defective_shuffled_curve.png` and `Fig4c_defective_shuffled_threshold_samples.png`.

### Fig. 5 — reference images

```bash
python scripts/FIG5_draw_ref_sample_grids.py
```

The grid is written to `output/Fig5_ref_sample_grids.jpg`.

### Fig. 6 — examples of each main class

```bash
python scripts/FIG6_visualize_main_label_samples.py --config data/Fig6_main_config.yaml
```

### Figs. 7 and 8 — label counts and agreement matrices

The first command uses the human labels. The second uses the labels assigned from the combined score.

The first command writes Fig. 7a and Fig. 8a from the human labels. The second writes Fig. 7b and Fig. 8b from the combined-score labels.

```bash
python scripts/FIG7AND8_process_and_visualize_labels.py \
  --plot_counts --prefix original \
  --input_file data/labeled_catalog.csv --output_dir output \
  --bar_stem Fig7a_original_user_count_matrix_bar \
  --matrix_stem Fig8a_original_user_count_matrix_matrix

python scripts/FIG7AND8_process_and_visualize_labels.py \
  --plot_counts --prefix combined \
  --input_file data/labeled_catalog.csv --output_dir output \
  --bar_stem Fig7b_combined_user_count_matrix_bar \
  --matrix_stem Fig8b_combined_user_count_matrix_matrix \
  --main_label_key combined_score_main_label \
  --secondary_label_key combined_score_secondary_label
```

### Fig. 9 — morphology versus redshift

```bash
python scripts/FIG9_z_relation_test.py --legend_layout row_grouped
```

The three-class figure is written to `output/Fig9_z_relation_3class_mass_11_overlay.png`.

### Fig. 10 — images across redshift

```bash
python scripts/FIG10_plot_redshift_class_image_grid_without_mass.py
```

The grid is written to `output/Fig10_redshift_main_label_grid.png`.

### Fig. 11 — low-mass and high-mass redshift trends

```bash
python scripts/FIG11_z_relation_compare_labelcols.py
```

Fig. 11a is `output/Fig11a_z_relation_compare_labels_low_mass.png`. Fig. 11b is `output/Fig11b_z_relation_compare_labels_high_mass.png`.

### Fig. 12 — size histogram of the parent sample

This histogram is constructed from the full DESI Bright Target catalog, as is the sky-coverage map in Fig. 2. The corresponding program is not included. See [Section 5](#5-data-and-figures-not-included).

### Fig. 13 — UMAP of the labels

The coordinates `umap_x` and `umap_y` are columns of the morphology catalog.

```bash
python scripts/FIG13_visualize_umap_labels.py --config data/Fig13_umap_labels_config.yaml
```

The figure is written to `output/Fig13_umap_labels_visualization.png`.

### Fig. 14 — comparison with Galaxy Zoo DECaLS

Fig. 14 compares `main_label` with a GZD smooth or featured label. Prepare a CSV containing `index`, identical to `index` in `labeled_catalog.csv`, and a column `label` for the GZD class. The commands below use a GZD-5 vote threshold and a stricter threshold of 40 votes. Supply each file through `--cal-file`:

```bash
python scripts/FIG14AND16_sample_grid_visualizer.py \
  --orig-file data/labeled_catalog.csv \
  --cal-file data/gzdecals_match_smooth-5votes.csv \
  --orig-col main_label \
  --cal-col label \
  --orig-name Ours \
  --cal-name GZD-5 \
  --category smooth \
  --img-dir data/BGS_ALL_jpg_128 \
  --output output/Fig14a_gzd_smooth_comparison_grid-5votes.png

python scripts/FIG14AND16_sample_grid_visualizer.py \
  --orig-file data/labeled_catalog.csv \
  --cal-file data/gzdecals_match_smooth-40votes.csv \
  --orig-col main_label \
  --cal-col label \
  --orig-name Ours \
  --cal-name GZD-5-strict \
  --category smooth \
  --img-dir data/BGS_ALL_jpg_128 \
  --output output/Fig14b_gzd_smooth_comparison_grid-40votes.png
```

The source of the GZD catalog is given in [Section 5](#5-data-and-figures-not-included).

### Fig. 15 — accuracy versus size, flux, and aperture SNR

On the 3,960 galaxies with an expert main label, this figure compares `main_label` with `main_label_expert` in equal-count bins of `shape_r`, `flux_r`, and an *r*-band aperture signal-to-noise ratio. The signal-to-noise ratio is measured on a DESI Legacy Imaging Surveys DR9 coadd and its inverse-variance image, inside a circle of radius `2 * shape_r`. The paper figure is the version with the catalog-wide accuracy drawn as a horizontal band.

The FITS cutouts are not in HAMMER-BGS. The download command retrieves one uncompressed cutout per expert galaxy and writes it under `data/legacy_survey_fits/`. A full run is about 3,960 files. Use `--limit` for a short test.

```bash
python scripts/FIG15_accuracy_vs_observables.py download --workers 4
python scripts/FIG15_accuracy_vs_observables.py analyze
```

The paper figure is `output/Fig15_accuracy_shape_flux_snr_global.pdf`. Measurements and the signal-to-noise diagnostic are written to `output/Fig15_accuracy_vs_observables/`. To redraw the paper figure from an existing measurement table:

```bash
python scripts/FIG15_accuracy_vs_observables.py figure
```

### Fig. 16 — calibration example for barred spirals

Fig. 16 compares the human main label with the combined-score main label. It requires only the released catalog and cutouts:

```bash
python scripts/FIG14AND16_sample_grid_visualizer.py \
  --orig-file data/labeled_catalog.csv \
  --cal-file data/labeled_catalog.csv \
  --orig-col main_label \
  --cal-col combined_score_main_label \
  --orig-name Original \
  --cal-name Calibrated \
  --rows-per-quadrant 4 \
  --category barred_spirals \
  --img-dir data/BGS_ALL_jpg_128 \
  --output output/Fig16_combined_score_barred_spirals_sample_grid.png
```

### Fig. 17 — quality scores of defective systems

```bash
python scripts/FIG17_defective_quality_score.py
```

The figure is written to `output/Fig17_defective_quality_score.png` and `.pdf`.

The completeness counts quoted in the text, including the human and combined-score results on the expert subset and the results in the size bins, are produced by:

```bash
python scripts/analyze_defective_completeness.py
```

This command writes `output/defective_completeness/summary.txt` and two panels. The paper shows the quality-score panel, which is Fig. 17. The second panel is retained as a diagnostic and is not included in the paper.

### Fig. 18 — confusion matrix and ROC curves

```bash
python scripts/FIG18_analyze_classification_performance.py
```

Fig. 18a is `output/Fig18a_confusion_matrix_normalized.png`. Fig. 18b is `output/Fig18b_roc_curves.png`. Additional diagnostic plots remain in `output/Fig18_performance_analysis/`. The class probabilities are supplied in `data/`.

### Fig. 19 — accuracy as a function of score rank

Panel (a) applies one score scale to every class. Panel (b) ranks the members of each class by that class's own score.

```bash
python scripts/FIG19_accuracy_trend_analysis_with_uncertainty.py
python scripts/FIG19_accuracy_trend_analysis_with_uncertainty.py --per-class
```

Fig. 19a is `output/Fig19a_accuracy_trend_desired_sample_percentage_folds_5.pdf`. Fig. 19b is `output/Fig19b_accuracy_trend_desired_sample_percentage_folds_5_per_class.pdf`.

## 4. Tables

The table of catalog columns is a description of the released schema and has no accompanying script. The three quantitative tables are reproduced as follows.

### Catalog fractions compared with GZD

`scripts/table_catalog_fractions.py` evaluates the selections in the column labeled “ours”: smooth and featured galaxies, edge-on disks, bar strength, spiral arms, edge-on bulges, and the two merger definitions. Within each block, the fraction uses the sum of that block as the denominator. Each merger fraction uses the retained, non-defective sample.

```bash
python scripts/table_catalog_fractions.py
```

The result is `output/table_catalog_fractions.csv`. Rows derived from GZD are not computed by this script.

### Calibration metrics

`scripts/table_calibration_metrics.py` evaluates the 3,960 expert-labeled systems. The systems are divided into two halves with the same positive fraction. For each score, the threshold is the value that maximizes the F1 score on the training half. Precision, recall, F1, average precision, and area under the ROC curve are then reported for both halves. The released catalog contains `mapped_<class>_{density,model,combined}_score`, and the script uses those columns directly.

```bash
python scripts/table_calibration_metrics.py
```

The published table was computed on one random partition, and the mapping parameters `(p, q)` were selected on that partition. Neither the partition nor the parameters are stored in the catalog. The script repeats the evaluation with random seed 42. The procedure is the same as that used for the paper; the printed values can differ in the last digits from the published table.

### Spearman correlation with GZD fractions

`scripts/table_gzd_spearman.py` correlates the unmapped class scores with GZD vote fractions. Provide a CSV containing `index` and the GZD columns named in the paper:

- `smooth-or-featured_smooth_fraction`
- `bar_no_fraction`
- `bar_strong_fraction`
- `bulge-size_none_fraction`
- `disk-edge-on_yes_fraction`
- `edge-on-bulge_none_fraction`
- `smooth-or-featured_artifact_fraction`
- `merging_merger_fraction`

```bash
python scripts/table_gzd_spearman.py --gzd-match data/gzdecals_fractions.csv
```

The script reports the Spearman rank correlation, a bootstrap standard deviation, and the number of galaxies for which both quantities are present. The published uncertainties were measured on the matched sample used in the paper. A different cross-match or a different bootstrap sample changes the final digits.

## 5. Data and figures not included

### Sky coverage and the parent size distribution

An accurate rendering of the sky-coverage map in Fig. 2 requires the full DESI Legacy Surveys catalog for the parent footprint, not only the galaxies retained in the morphology catalog. The same catalog is the parent sample of the `SHAPE_R` histogram in Fig. 12. These files are substantially larger than the released morphology catalog, and the corresponding plotting code is not included. None of the morphology figures in Section 3 requires this catalog.

Full-size JPEGs are not part of HAMMER-BGS. Fig. 15 downloads the DR9 coadd and inverse-variance cutouts it needs. Readers who need other full-size JPEGs or FITS cutouts can contact the authors, or obtain the official DESI Legacy Imaging Surveys DR9 images as described at <https://www.legacysurvey.org/dr9/description/#obtaining-images-and-raw-data>.

### Galaxy Zoo DECaLS

The released data do not include the GZD catalog. Fig. 14, the GZD rows of the comparison table, and the Spearman correlation table require GZD vote fractions or labels derived from those votes. Download the official release and match it to `index` in the morphology catalog:

- Galaxy Zoo DECaLS data release: https://doi.org/10.5281/zenodo.4196266
- Galaxy Zoo data page: https://data.galaxyzoo.org/

The counts in the “ours” column of `table_catalog_fractions.py`, and every figure other than Figs. 2, 12, 14, and 15, use only the released morphology catalog and the small files stored in this repository. Fig. 15 also uses DR9 cutouts downloaded by its script.
