# Mobile Price Range Classification

A Data Mining project that explores preprocessing techniques and trains Random Forest classifiers to predict mobile phone price ranges.

## Project workflow

1. **Data Integration** – align the shared feature schema in the labeled dirty training file and the unlabeled test file, append the records, and preserve each row's source. The unlabeled test records are not used for supervised training or evaluation.
2. **Data Cleaning** – remove exact duplicate rows, validate binary values, validate numeric ranges, and remove rows with invalid target labels.
3. **Noisy Data** – demonstrate Equal-Frequency and Equal-Width Binning, plus smoothing by bin means, medians, and boundaries. IQR clipping is also applied to continuous features.
4. **Visualization** – class distribution and feature-correlation heatmap.
5. **Missing-Value Handling** – impute binary columns with the most frequent value and numeric columns with the median. Imputers are fitted on training data only.
6. **Data Transformation** – Z-Score, Min-Max, RobustScaler, and Decimal Scaling.
7. **Classification** – Random Forest baseline model.
8. **Data Reduction** – SelectKBest feature selection and PCA.
9. **Evaluation** – compare model accuracy, classification reports, and confusion matrices.

## Repository structure

```text
mobile_price_github_project/
├── data/
│   ├── mobile_price_dirty.csv
│   └── test_unlabeled.csv
├── outputs/                 # Generated automatically when main.py runs
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Dataset files

- `data/mobile_price_dirty.csv`: intentionally corrupted labeled dataset used for cleaning and model training.
- `data/test_unlabeled.csv`: separate unlabeled test partition. It has no `price_range` labels and is not used to calculate accuracy.

The test file is integrated with the training file by aligning their common predictor columns. The target column is added as missing for test rows, and a `data_source` column records the origin. This is a vertical integration of two supplied dataset files/partitions; it should not be described as integration of two unrelated external datasets.

## Setup

Use Python 3.10 or newer.

```bash
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
pip install -r requirements.txt
```

Run the project from the repository root:

```bash
python main.py
```

## Outputs

The script creates the following files in `outputs/`:

- `integrated_dataset.csv`
- `binning_results.csv`
- `normalization_preview.csv`
- `class_distribution.png`
- `correlation_heatmap.png`
- `feature_importance.csv` and `feature_importance.png`
- `selected_features.csv`
- `pca_explained_variance.csv`
- classification reports and confusion matrices for each model
- `model_comparison.csv` and `model_comparison.png`
- `run_summary.json`

## Notes on evaluation

- The labeled dataset is split into training and validation subsets using stratification.
- Imputation, IQR limits, scaling, feature selection, and PCA are fitted on the training split and then applied to the validation split. This helps avoid data leakage.
- Accuracy values may differ across library versions and data changes. Use the values printed by your own run in the final report.
- The supplied unlabeled test file is not suitable for accuracy evaluation because it has no ground-truth labels.
