# Reproducing the BGS morphology figures and tables

中文说明：这是给读者用的说明。从仓库根目录运行下面的命令，即可重绘文中大部分图，并重算三张结果表。

This repository draws the figures and recomputes the result tables in the BGS human-in-the-loop morphology paper. Run every command from the repository root. Figures are written to `output/`.

Two results are intentionally left out, and both are explained again at the end of this page:

- The sky-coverage map in Fig. 2 needs the full DESI Legacy Surveys catalog. That catalog is too large to distribute with this code, so the plotting program is not included.
- Galaxy Zoo DECaLS (GZD) is not part of the released catalog. Comparisons that use GZD vote fractions need the official GZD tables.

## 1. Set up the environment

中文说明：建议使用 Python 3.8 及以上。安装依赖后，每次开新终端都要设置 `PYTHONPATH`。

```bash
python -m pip install -r requirements.txt
export PYTHONPATH=.
mkdir -p output
```

`PYTHONPATH=.` lets the figure scripts import the helpers in `utils/`.

## 2. Put the released data in place

中文说明：星表和图像另途发布，本仓库只放小的配置和中间文件。下载地址见 `data/README.md`。

Place the released files where the scripts expect them:

| What you downloaded | Path |
| --- | --- |
| Morphology catalog | `data/labeled_catalog.csv` |
| Redshift and stellar-mass catalog | `data/labeled_catalog-z-mass_emline.csv` |
| 128-pixel cutouts, one `<index>.jpg` per galaxy | `data/BGS_ALL_jpg_128/` |

The placeholders for those downloads are in [data/README.md](data/README.md). Small inputs that belong with the code — the Fig. 4 score file, the Fig. 5 index list, the Fig. 17 probabilities, and the YAML settings — are already in `data/`.

Figs. 9, 10, and 11 read the redshift catalog. The image grids read `data/BGS_ALL_jpg_128/`. The other figures read only the morphology catalog, or a small file already in `data/`.

## 3. Draw the figures

中文说明：下面每条命令对应文中的一幅图。图1是示意图，图2和图12依赖完整巡天星表，因此没有命令。

Fig. 1 is the method schematic. It was drawn as a diagram, not by these scripts.

### Fig. 3 — neighbors before and after fine-tuning

This grid uses the pre-cropped neighbor images, not the full cutout directory. Create one folder per comparison under `data/Fig3_closest_samples/`:

```text
pre-edge_on_cosine/   finetuned-edge_on_cosine/
pre-star_cosine/      finetuned-star_cosine/
pre-mergers_cosine/   finetuned-mergers_cosine/
```

Name the images `0_*.jpg`, `1_*.jpg`, and so on. Then run:

```bash
python scripts/FIG3_draw_comparison_sample_grids.py
```

The grid is `output/Fig3_comparison_sample_grids.jpg`.

### Fig. 4 — quality filter

Panel (a) shows the ten images that started the filter. Panels (b) and (c) show the score curve and examples around the threshold of 0.1.

```bash
python scripts/FIG4a_draw_quality_start_images.py
python scripts/FIG4bc_visualize_h5_scores.py --show_threshold_samples
```

Panel (a) is saved as `output/Fig4a_quality_startup_images.pdf` and `.png`. Panels (b) and (c) are saved in `output/Fig4bc_defective_shuffled_components_thresh_0.10_with_samples_seed_42/` as `Fig4b_defective_shuffled_curve.png` and `Fig4c_defective_shuffled_threshold_samples.png`.

### Fig. 5 — reference images

```bash
python scripts/FIG5_draw_ref_sample_grids.py
```

Output: `output/Fig5_ref_sample_grids.jpg`.

### Fig. 6 — examples of each main class

```bash
python scripts/FIG6_visualize_main_label_samples.py --config data/Fig6_main_config.yaml
```

### Figs. 7 and 8 — label counts and agreement matrices

The first command uses the human labels. The second uses the labels assigned from the combined score.

```bash
python scripts/FIG7AND8_process_and_visualize_labels.py \
  --plot_counts --prefix original \
  --input_file data/labeled_catalog.csv --output_dir output/Fig7and8a

python scripts/FIG7AND8_process_and_visualize_labels.py \
  --plot_counts --prefix combined \
  --input_file data/labeled_catalog.csv --output_dir output/Fig7and8b \
  --main_label_key combined_score_main_label \
  --secondary_label_key combined_score_secondary_label
```

### Fig. 9 — morphology versus redshift

```bash
python scripts/FIG9_z_relation_test.py --legend_layout row_grouped
```

The three-class figure is written under `output/`.

### Fig. 10 — images across redshift

```bash
python scripts/FIG10_plot_redshift_class_image_grid_without_mass.py
```

Output: `output/Fig10_redshift_main_label_grid.png`.

### Fig. 11 — low-mass and high-mass redshift trends

```bash
python scripts/FIG11_z_relation_compare_labelcols.py
```

### Fig. 12 — size histogram of the parent sample

中文说明：这张直方图和天区覆盖图用的是同一套完整 DESI 亮源星表，代码未随仓库发布。

This histogram is produced together with the sky-coverage map, from the full DESI Bright Target catalog. That program is not in this repository. See [What is not included](#5-what-is-not-included).

### Fig. 13 — UMAP of the labels

The coordinates `umap_x` and `umap_y` are already columns in the morphology catalog.

```bash
python scripts/FIG13_visualize_umap_labels.py --config data/Fig13_umap_labels_config.yaml
```

Output: `output/Fig13_umap_labels_visualization.png`.

### Figs. 14 and 15 — image grids that compare two labels

中文说明：图14要先准备 GZD 交叉匹配表。图15只使用我们自己的星表。

Fig. 15 compares the human main label with the combined-score main label. It needs only the released catalog and cutouts:

```bash
python scripts/FIG14AND15_sample_grid_visualizer.py \
  --orig-file data/labeled_catalog.csv \
  --cal-file data/labeled_catalog.csv \
  --orig-col main_label \
  --cal-col combined_score_main_label \
  --orig-name Original \
  --cal-name Calibrated \
  --rows-per-quadrant 4 \
  --category barred_spirals \
  --img-dir data/BGS_ALL_jpg_128 \
  --output output/Fig15_combined_score_barred_spirals_sample_grid.png
```

Fig. 14 compares our `main_label` with a GZD smooth/featured label. Build a CSV that has `index` (the same index as `labeled_catalog.csv`) and a column `label` for the GZD class. Two useful versions are the GZD-5 vote cut and a stricter 40-vote cut. Pass each file as `--cal-file`:

```bash
python scripts/FIG14AND15_sample_grid_visualizer.py \
  --orig-file data/labeled_catalog.csv \
  --cal-file data/gzdecals_match_smooth-5votes.csv \
  --orig-col main_label \
  --cal-col label \
  --orig-name Ours \
  --cal-name GZD-5 \
  --category smooth \
  --img-dir data/BGS_ALL_jpg_128 \
  --output output/Fig14a_gzd_smooth_comparison_grid-5votes.png

python scripts/FIG14AND15_sample_grid_visualizer.py \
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

Where to get the GZD catalog is in [What is not included](#5-what-is-not-included).

### Fig. 16 — quality scores of defective systems

```bash
python scripts/FIG16_defective_quality_score.py
```

Outputs: `output/Fig16_defective_quality_score.png` and `.pdf`.

The counts quoted in the completeness discussion (human and combined-score completeness on the expert subset, and the size bins) come from:

```bash
python scripts/analyze_defective_completeness.py
```

That writes `output/defective_completeness/summary.txt` and two panels. The paper shows only the quality-score panel, which is Fig. 16 above. The second panel is an extra diagnostic.

### Fig. 17 — confusion matrix and ROC curves

```bash
python scripts/FIG17_analyze_classification_performance.py
```

Results go to `output/Fig17_performance_analysis/`. The class probabilities are the file already stored in `data/`.

### Fig. 18 — accuracy as a function of score rank

Panel (a) uses one score scale for every class. Panel (b) ranks each class on its own score.

```bash
python scripts/FIG18_accuracy_trend_analysis_with_uncertainty.py
python scripts/FIG18_accuracy_trend_analysis_with_uncertainty.py --per-class
```

## 4. Recompute the tables

中文说明：字段说明表是对星表列的描述，没有对应脚本。另外三张表都可以用下面的脚本重算。

Table `dataset_details` lists the columns of the released catalog. It is a schema, so there is no script for it.

### Catalog fractions compared with GZD

`scripts/table_catalog_fractions.py` counts the selections in the “ours” column: smooth versus featured, edge-on disks, bar strength, spiral arms, edge-on bulges, and the two merger definitions. Fractions inside a block use that block as the denominator. Each merger row is instead a fraction of the retained, non-defective sample.

```bash
python scripts/table_catalog_fractions.py
```

The table is `output/table_catalog_fractions.csv`. GZD’s own rows are not computed here.

### Calibration metrics

`scripts/table_calibration_metrics.py` evaluates the 3,960 expert-labeled systems. It splits them in half so that each half has the same positive fraction, chooses the score threshold that maximizes F1 on the training half, and reports precision, recall, F1, average precision, and AUC on both halves. The released catalog already contains `mapped_<class>_{density,model,combined}_score`, so the script uses those scores directly.

```bash
python scripts/table_calibration_metrics.py
```

The paper’s published table used one particular random partition, and the mapping parameters `(p, q)` were chosen on that partition. Neither the partition nor those parameters are stored in the catalog. This script repeats the evaluation with seed 42. The procedure matches the paper; individual printed digits can differ from the published table.

### Spearman correlation with GZD fractions

`scripts/table_gzd_spearman.py` correlates our unmapped class scores with GZD vote fractions. Prepare a CSV that includes `index` plus the GZD columns named in the paper:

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

The script prints the Spearman rank correlation, a bootstrap standard deviation, and the number of galaxies with both values present. The published uncertainties were measured on the paper’s matched sample. A different cross-match, or a different bootstrap draw, will move the last digits.

## 5. What is not included

中文说明：下面两条例外是数据体积和发布范围造成的，不是脚本缺失后还能用本仓库里的文件补上。

### Sky coverage (Fig. 2) and the parent size histogram (Fig. 12)

An accurate sky-coverage map needs every DESI Legacy Surveys source in the parent footprint, not only the galaxies in the morphology catalog. The same full catalog is the parent sample of the `SHAPE_R` histogram in Fig. 12. Those files are far larger than the released morphology catalog, so this repository does not include the plotting code. The morphology figures above do not need that catalog.

### Galaxy Zoo DECaLS

The released data do not include the GZD catalog. Fig. 14, the GZD rows of the comparison table, and the Spearman table all need vote fractions or vote-based labels from GZD. Download the official release and match it to our `index` yourself:

- Galaxy Zoo DECaLS data release: https://doi.org/10.5281/zenodo.4196266
- Galaxy Zoo data page: https://data.galaxyzoo.org/

The “ours” counts in `table_catalog_fractions.py`, and every figure other than Fig. 14, use only the released morphology catalog.
