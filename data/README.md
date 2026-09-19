# Data

The raw Garbage Classification V2 dataset is not redistributed here.

Dataset source:
https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2

For exact reproducibility, add the sanitized experimental manifest:

`manifest_standardized_256_seed42.csv`

The manifest used in the paper contains 12,259 images:
- train: 9,807
- validation: 1,226
- test: 1,226

Do not publish local absolute paths. Use `scripts/sanitize_manifest.py`.
