# Data files

HAMMER-BGS (Human Annotated Morphology with Machine and Expert Refinement for BGS) is distributed separately from this code. Place the released files in this directory before running the scripts. The paths below are those expected by the scripts.

## Files to obtain

| File | Used for | Path |
| --- | --- | --- |
| Morphology catalog, `labeled_catalog.csv` | Most figures and all tables | `data/labeled_catalog.csv` |
| DESI DR1 redshift and stellar-mass catalog, `labeled_catalog-z-mass_emline.csv` | Figs. 9, 10, and 11 | `data/labeled_catalog-z-mass_emline.csv` |
| 128-pixel JPEGs, named `<index>.jpg` | Figs. 4, 5, 6, 10, 14, and 16 | `data/BGS_ALL_jpg_128/` |
| Pre-trained and fine-tuned neighbor images | Fig. 3 | `data/Fig3_closest_samples/` |

`BGS_ALL_jpg_128.zip` unpacks to `BGS_ALL_jpg_128/`. Each image is `<index>.jpg`.

Download link:

<https://nadc.china-vo.org/res/r101949/>

The link above may not be available for downloading files during the submission, check the temporary link <https://pan.cstcloud.cn/s/RpTFH3x2RJM> in this situation.

Full-size JPEGs are not included. Fig. 15 downloads DR9 coadd and inverse-variance cutouts into `data/legacy_survey_fits/`. For any other full-size JPEG or FITS cutout, contact the authors, or obtain the official DESI Legacy Imaging Surveys DR9 images as described at <https://www.legacysurvey.org/dr9/description/#obtaining-images-and-raw-data>.

`data/Fig3_closest_samples/` should contain one directory per comparison, named `pre-<type>_cosine` and `finetuned-<type>_cosine`, with `<type>` equal to `edge_on`, `star`, or `mergers`. Images within each directory are named `0_*.jpg`, `1_*.jpg`, and so on.

## Files included with the code

- `Fig4a_train_quality_filter.txt`: indices of the ten images used to initialize the quality filter.
- `Fig4bc_defective_shuffled.h5`: quality scores used for the score distribution and the example cutouts.
- `Fig5_ref_sample.csv`: indices of the reference images shown to the annotators.
- `Fig6_main_config.yaml`, `Fig10_display_names.yaml`, `Fig13_umap_labels_config.yaml`: figure settings.
- `Fig18_classification_probabilities-resnet50-390k-3960-fold0.csv`: class probabilities for the ResNet50 evaluation in Fig. 18.

## Files not included

The full DESI Legacy Surveys catalog is not included. It is required for the sky-coverage map in Fig. 2 and for the parent-sample size histogram in Fig. 12. See the main README.

Galaxy Zoo DECaLS is not included. Download it from the Galaxy Zoo DECaLS data release, [Zenodo 4196266](https://doi.org/10.5281/zenodo.4196266), and construct a cross-match before running Fig. 14 or the correlation table. The cross-match CSV must contain an `index` column matching `index` in `labeled_catalog.csv`.
