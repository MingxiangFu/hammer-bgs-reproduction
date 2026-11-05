# Data files

中文说明：这里列出读者需要自行放置的数据，以及仓库里已经附带的小文件。

The morphology catalog and the image cutouts are distributed separately from this code. Put them in this directory before running the scripts. The paths below are the ones the scripts expect.

## Files to obtain

中文说明：大文件不在本仓库中，下载后按下列文件名放置。

| File | Used for | Where to put it |
| --- | --- | --- |
| Morphology catalog | Most figures and all tables | `data/labeled_catalog.csv` |
| Redshift and stellar-mass catalog | Figs. 9, 10, and 11 | `data/labeled_catalog-z-mass_emline.csv` |
| 128-pixel cutouts, named `<index>.jpg` | Figs. 4, 5, 6, 10, 14, and 15 | `data/BGS_ALL_jpg_128/` |
| Pre-trained and fine-tuned neighbor images | Fig. 3 | `data/Fig3_closest_samples/` |

Download placeholders:

- Morphology catalog: `[CATALOG_URL]`
- Redshift and stellar-mass catalog: `[REDSHIFT_CATALOG_URL]`
- Cutouts: `[CUTOUT_URL]`

`data/Fig3_closest_samples/` should contain one folder per comparison, with names `pre-<type>_cosine` and `finetuned-<type>_cosine` for `edge_on`, `star`, and `mergers`. Inside each folder, images are named `0_*.jpg`, `1_*.jpg`, and so on.

## Files already in this repository

中文说明：这些小文件随代码一起提供，不必再下载。

- `Fig4a_train_quality_filter.txt`: the ten images used to start the quality filter.
- `Fig4bc_defective_shuffled.h5`: quality scores used for the score curve and example cutouts.
- `Fig5_ref_sample.csv`: indices of the reference images shown to annotators.
- `Fig6_main_config.yaml`, `Fig10_display_names.yaml`, `Fig13_umap_labels_config.yaml`: figure settings.
- `Fig17_classification_probabilities-resnet50-390k-3960-fold0.csv`: class probabilities for the ResNet50 test shown in Fig. 17.

## Not included

中文说明：图2的巡天母样本和图中与 GZD 对比所需的星表都不在释放数据里。

The full DESI Legacy Surveys catalog is not included. It is required only for the sky-coverage map in Fig. 2, and for the parent-sample size histogram in Fig. 12. See the main README.

Galaxy Zoo DECaLS is not included. Download it from the Galaxy Zoo DECaLS data release, [Zenodo 4196266](https://doi.org/10.5281/zenodo.4196266), and build a cross-match before running Fig. 14 or the correlation table. The cross-match CSV must contain an `index` column that matches `index` in `labeled_catalog.csv`.
