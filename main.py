"""Mobile Price Range Classification

Data mining workflow: integration, cleaning, noisy-data handling,
visualization, normalization, feature selection, PCA, and Random Forest.
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# 2. PROJECT PATHS AND SETTINGS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

TRAIN_FILE = DATA_DIR / "mobile_price_dirty.csv"
TEST_FILE = DATA_DIR / "test_unlabeled.csv"
TARGET = "price_range"
RANDOM_STATE = 42
TEST_SIZE = 0.20

FEATURE_COLUMNS = [
    "battery_power", "blue", "clock_speed", "dual_sim", "fc",
    "four_g", "int_memory", "m_dep", "mobile_wt", "n_cores",
    "pc", "px_height", "px_width", "ram", "sc_h", "sc_w",
    "talk_time", "three_g", "touch_screen", "wifi",
]

BINARY_COLUMNS = [
    "blue", "dual_sim", "four_g", "three_g", "touch_screen", "wifi"
]

CONTINUOUS_COLUMNS = [
    "battery_power", "clock_speed", "fc", "int_memory", "m_dep",
    "mobile_wt", "n_cores", "pc", "px_height", "px_width", "ram",
    "sc_h", "sc_w", "talk_time",
]

VALID_RANGES = {
    "battery_power": (1, 2500),
    "clock_speed": (0, 5),
    "fc": (0, 30),
    "int_memory": (1, 128),
    "m_dep": (0, 1),
    "mobile_wt": (1, 300),
    "n_cores": (1, 16),
    "pc": (0, 30),
    "px_height": (0, 3000),
    "px_width": (0, 3000),
    "ram": (1, 10000),
    "sc_h": (1, 30),
    "sc_w": (0, 30),
    "talk_time": (1, 30),
}


def print_section(title: str) -> None:
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def save_confusion_matrix(y_true, y_pred, filename: str, title: str) -> None:
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, cmap="Blues")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close()


def evaluate_model(name: str, model, x_valid, y_valid) -> dict:
    predictions = model.predict(x_valid)
    accuracy = accuracy_score(y_valid, predictions)

    print(f"\n{name} Accuracy: {accuracy:.4f}")
    print(classification_report(y_valid, predictions, zero_division=0))

    report = classification_report(
        y_valid, predictions, output_dict=True, zero_division=0
    )
    pd.DataFrame(report).transpose().to_csv(
        OUTPUT_DIR / f"{name.lower().replace(' ', '_')}_classification_report.csv"
    )

    save_confusion_matrix(
        y_valid,
        predictions,
        f"{name.lower().replace(' ', '_')}_confusion_matrix.png",
        f"{name} - Confusion Matrix",
    )

    return {"Model": name, "Accuracy": accuracy}


# ============================================================
# 3. LOAD DATA
# ============================================================

print_section("3. LOAD DATA")

if not TRAIN_FILE.exists():
    raise FileNotFoundError(
        f"Training file not found: {TRAIN_FILE}. "
        "Place mobile_price_dirty.csv inside the data folder."
    )
if not TEST_FILE.exists():
    raise FileNotFoundError(
        f"Unlabeled test file not found: {TEST_FILE}. "
        "Place test_unlabeled.csv inside the data folder."
    )

train_raw = pd.read_csv(TRAIN_FILE)
test_raw = pd.read_csv(TEST_FILE)

missing_train_columns = set(FEATURE_COLUMNS + [TARGET]) - set(train_raw.columns)
if missing_train_columns:
    raise ValueError(f"Missing columns in training data: {sorted(missing_train_columns)}")

missing_test_columns = set(FEATURE_COLUMNS) - set(test_raw.columns)
if missing_test_columns:
    raise ValueError(f"Missing columns in test data: {sorted(missing_test_columns)}")

print("Dirty training data shape:", train_raw.shape)
print("Unlabeled test data shape:", test_raw.shape)
print("Missing values before cleaning:", int(train_raw.isna().sum().sum()))
print("Duplicate rows before cleaning:", int(train_raw.duplicated().sum()))


# ============================================================
# 4. DATA INTEGRATION
# ============================================================
# The two supplied files share the same 20 predictor columns.
# The test file has no target label, so price_range is added as NaN.
# A source column preserves the origin of every row.
# The unlabeled test rows are NOT used for supervised model evaluation.

print_section("4. DATA INTEGRATION")

train_for_integration = train_raw[FEATURE_COLUMNS + [TARGET]].copy()
train_for_integration["data_source"] = "dirty_training_file"

# The test file contains an ID column that is not a predictor.
test_for_integration = test_raw.drop(columns=["id"], errors="ignore")
test_for_integration = test_for_integration.reindex(columns=FEATURE_COLUMNS)
test_for_integration[TARGET] = np.nan
test_for_integration["data_source"] = "unlabeled_test_file"

integrated_data = pd.concat(
    [train_for_integration, test_for_integration],
    ignore_index=True,
    sort=False,
)

integrated_data.to_csv(OUTPUT_DIR / "integrated_dataset.csv", index=False)

print("Integrated dataset shape:", integrated_data.shape)
print("Rows by source:")
print(integrated_data["data_source"].value_counts())
print("Target values missing in integrated data:",
      int(integrated_data[TARGET].isna().sum()))
print("Saved: outputs/integrated_dataset.csv")


# ============================================================
# 5. DATA CLEANING
# ============================================================

print_section("5. DATA CLEANING")

data = train_raw[FEATURE_COLUMNS + [TARGET]].copy()

# 5.1 Convert all expected columns to numeric values.
for column in FEATURE_COLUMNS + [TARGET]:
    data[column] = pd.to_numeric(data[column], errors="coerce")

# 5.2 Remove exact duplicate rows.
duplicates_before = int(data.duplicated().sum())
data = data.drop_duplicates().copy()
print("Removed duplicate rows:", duplicates_before)

# 5.3 Invalid binary values become missing values.
for column in BINARY_COLUMNS:
    data.loc[~data[column].isin([0, 1]), column] = np.nan

# 5.4 Values outside the expected domain become missing values.
for column, (lower, upper) in VALID_RANGES.items():
    data.loc[
        (data[column] < lower) | (data[column] > upper), column
    ] = np.nan

# 5.5 The target must be one of the four known classes.
data = data[data[TARGET].isin([0, 1, 2, 3])].copy()

print("Shape after removing duplicates/invalid targets:", data.shape)
print("Missing values after validation:", int(data.isna().sum().sum()))
print("Duplicate rows after cleaning:", int(data.duplicated().sum()))


# ============================================================
# 6. DATA VISUALIZATION - BEFORE MODELING
# ============================================================

print_section("6. DATA VISUALIZATION")

plt.figure(figsize=(7, 4))
data[TARGET].value_counts().sort_index().plot(kind="bar")
plt.title("Mobile Price Range Distribution")
plt.xlabel("Price Range")
plt.ylabel("Number of Mobiles")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "class_distribution.png", dpi=150)
plt.close()

# Use median/mode only for this exploratory correlation visualization.
visual_data = data[FEATURE_COLUMNS].copy()
for column in BINARY_COLUMNS:
    mode_values = visual_data[column].mode(dropna=True)
    fill_value = mode_values.iloc[0] if not mode_values.empty else 0
    visual_data[column] = visual_data[column].fillna(fill_value)
for column in CONTINUOUS_COLUMNS:
    visual_data[column] = visual_data[column].fillna(visual_data[column].median())

plt.figure(figsize=(14, 10))
sns.heatmap(
    visual_data.corr(numeric_only=True),
    cmap="coolwarm",
    center=0,
    annot=False,
)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=150)
plt.close()


# ============================================================
# 7. PREPARE FEATURES AND TARGET / TRAIN-VALIDATION SPLIT
# ============================================================

print_section("7. TRAIN-VALIDATION SPLIT")

X = data[FEATURE_COLUMNS].copy()
y = data[TARGET].astype(int).copy()

X_train, X_valid, y_train, y_valid = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

print("Training shape:", X_train.shape)
print("Validation shape:", X_valid.shape)


# ============================================================
# 8. HANDLE MISSING VALUES
# ============================================================
# Imputers are fitted on training data only to avoid data leakage.

print_section("8. HANDLE MISSING VALUES")

X_train = X_train.copy()
X_valid = X_valid.copy()

binary_imputer = SimpleImputer(strategy="most_frequent")
numeric_imputer = SimpleImputer(strategy="median")

X_train[BINARY_COLUMNS] = binary_imputer.fit_transform(X_train[BINARY_COLUMNS])
X_valid[BINARY_COLUMNS] = binary_imputer.transform(X_valid[BINARY_COLUMNS])

X_train[CONTINUOUS_COLUMNS] = numeric_imputer.fit_transform(
    X_train[CONTINUOUS_COLUMNS]
)
X_valid[CONTINUOUS_COLUMNS] = numeric_imputer.transform(
    X_valid[CONTINUOUS_COLUMNS]
)

print("Missing values in training data:", int(X_train.isna().sum().sum()))
print("Missing values in validation data:", int(X_valid.isna().sum().sum()))


# ============================================================
# 9. HANDLE EXTREME VALUES USING IQR
# ============================================================

print_section("9. OUTLIER HANDLING - IQR")

iqr_limits = {}
for column in CONTINUOUS_COLUMNS:
    q1 = X_train[column].quantile(0.25)
    q3 = X_train[column].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    iqr_limits[column] = (lower, upper)

    X_train[column] = X_train[column].clip(lower, upper)
    X_valid[column] = X_valid[column].clip(lower, upper)

print("IQR clipping applied to", len(CONTINUOUS_COLUMNS), "continuous features.")


# ============================================================
# 10. BINNING - HANDLING NOISY DATA
# ============================================================
# Bin edges are learned from the training split only.

print_section("10. BINNING - NOISY DATA")

binning_data = X_train[["battery_power"]].copy()

# Equal-Frequency Binning
binning_data["equal_frequency_bin"], frequency_edges = pd.qcut(
    binning_data["battery_power"],
    q=4,
    duplicates="drop",
    retbins=True,
)

# Equal-Width Binning
minimum = float(binning_data["battery_power"].min())
maximum = float(binning_data["battery_power"].max())
width_edges = np.linspace(minimum, maximum, 5)
if len(np.unique(width_edges)) < 2:
    width_edges = np.array([minimum - 0.5, maximum + 0.5])
binning_data["equal_width_bin"] = pd.cut(
    binning_data["battery_power"],
    bins=width_edges,
    include_lowest=True,
    duplicates="drop",
)

# Smoothing by Bin Means
binning_data["smoothed_by_mean"] = (
    binning_data.groupby("equal_frequency_bin", observed=True)["battery_power"]
    .transform("mean")
)

# Smoothing by Bin Medians
binning_data["smoothed_by_median"] = (
    binning_data.groupby("equal_frequency_bin", observed=True)["battery_power"]
    .transform("median")
)

# Smoothing by Bin Boundaries
def smooth_to_bin_boundaries(values):
    low = values.min()
    high = values.max()
    return values.apply(
        lambda value: low if abs(value - low) <= abs(value - high) else high
    )

binning_data["smoothed_by_boundaries"] = (
    binning_data.groupby("equal_frequency_bin", observed=True)["battery_power"]
    .transform(smooth_to_bin_boundaries)
)

binning_data.to_csv(OUTPUT_DIR / "binning_results.csv", index=False)
print("Saved: outputs/binning_results.csv")


# ============================================================
# 11. DATA TRANSFORMATION - NORMALIZATION
# ============================================================

print_section("11. DATA TRANSFORMATION - NORMALIZATION")

# 11.1 Z-Score Normalization
z_scaler = StandardScaler()
X_train_z = X_train.copy()
X_valid_z = X_valid.copy()
X_train_z[CONTINUOUS_COLUMNS] = z_scaler.fit_transform(
    X_train[CONTINUOUS_COLUMNS]
)
X_valid_z[CONTINUOUS_COLUMNS] = z_scaler.transform(
    X_valid[CONTINUOUS_COLUMNS]
)

# 11.2 Min-Max Normalization
minmax_scaler = MinMaxScaler()
X_train_minmax = X_train.copy()
X_valid_minmax = X_valid.copy()
X_train_minmax[CONTINUOUS_COLUMNS] = minmax_scaler.fit_transform(
    X_train[CONTINUOUS_COLUMNS]
)
X_valid_minmax[CONTINUOUS_COLUMNS] = minmax_scaler.transform(
    X_valid[CONTINUOUS_COLUMNS]
)

# 11.3 RobustScaler
robust_scaler = RobustScaler()
X_train_robust = X_train.copy()
X_valid_robust = X_valid.copy()
X_train_robust[CONTINUOUS_COLUMNS] = robust_scaler.fit_transform(
    X_train[CONTINUOUS_COLUMNS]
)
X_valid_robust[CONTINUOUS_COLUMNS] = robust_scaler.transform(
    X_valid[CONTINUOUS_COLUMNS]
)

# 11.4 Decimal Scaling
X_train_decimal = X_train.copy()
X_valid_decimal = X_valid.copy()
for column in CONTINUOUS_COLUMNS:
    maximum_absolute = float(X_train[column].abs().max())
    if maximum_absolute == 0:
        power = 0
    else:
        power = int(np.floor(np.log10(maximum_absolute))) + 1
    divisor = 10 ** power
    X_train_decimal[column] = X_train[column] / divisor
    X_valid_decimal[column] = X_valid[column] / divisor

# Save examples of all normalization methods for documentation.
normalization_preview = pd.concat(
    {
        "original": X_train[CONTINUOUS_COLUMNS].head(5),
        "z_score": X_train_z[CONTINUOUS_COLUMNS].head(5),
        "min_max": X_train_minmax[CONTINUOUS_COLUMNS].head(5),
        "robust": X_train_robust[CONTINUOUS_COLUMNS].head(5),
        "decimal_scaling": X_train_decimal[CONTINUOUS_COLUMNS].head(5),
    },
    names=["method", "row"],
)
normalization_preview.to_csv(OUTPUT_DIR / "normalization_preview.csv")
print("All four normalization methods completed.")
print("Saved: outputs/normalization_preview.csv")


# ============================================================
# 12. RANDOM FOREST - BASELINE MODEL
# ============================================================

print_section("12. RANDOM FOREST - BASELINE MODEL")

baseline_model = RandomForestClassifier(
    n_estimators=200,
    random_state=RANDOM_STATE,
    class_weight="balanced",
    max_features="sqrt",
    n_jobs=-1,
)
baseline_model.fit(X_train, y_train)

results = []
results.append(evaluate_model("Random Forest Baseline", baseline_model, X_valid, y_valid))

# Feature importance
feature_importance = pd.Series(
    baseline_model.feature_importances_, index=FEATURE_COLUMNS
).sort_values(ascending=False)
feature_importance.to_csv(OUTPUT_DIR / "feature_importance.csv", header=["importance"])

plt.figure(figsize=(9, 6))
feature_importance.head(10).sort_values().plot(kind="barh")
plt.title("Top 10 Feature Importances - Random Forest")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=150)
plt.close()

print("Top 10 important features:")
print(feature_importance.head(10))


# ============================================================
# 13. DATA REDUCTION - FEATURE SELECTION
# ============================================================

print_section("13. DATA REDUCTION - FEATURE SELECTION")

number_of_features = min(10, X_train_z.shape[1])
selector = SelectKBest(score_func=f_classif, k=number_of_features)
X_train_selected = selector.fit_transform(X_train_z, y_train)
X_valid_selected = selector.transform(X_valid_z)
selected_features = X_train_z.columns[selector.get_support()]

print("Selected Features:")
print(list(selected_features))
print("Original Number of Features:", X_train.shape[1])
print("Reduced Number of Features:", X_train_selected.shape[1])

pd.DataFrame({"selected_feature": selected_features}).to_csv(
    OUTPUT_DIR / "selected_features.csv", index=False
)

selection_model = RandomForestClassifier(
    n_estimators=200,
    random_state=RANDOM_STATE,
    class_weight="balanced",
    max_features="sqrt",
    n_jobs=-1,
)
selection_model.fit(X_train_selected, y_train)
results.append(
    evaluate_model(
        "Random Forest Feature Selection",
        selection_model,
        X_valid_selected,
        y_valid,
    )
)


# ============================================================
# 14. DATA REDUCTION - PCA
# ============================================================

print_section("14. DATA REDUCTION - PCA")

# PCA is applied after standardizing all features.
pca_scaler = StandardScaler()
X_train_scaled = pca_scaler.fit_transform(X_train)
X_valid_scaled = pca_scaler.transform(X_valid)

pca = PCA(n_components=0.95, svd_solver="full")
X_train_pca = pca.fit_transform(X_train_scaled)
X_valid_pca = pca.transform(X_valid_scaled)

print("Original Number of Features:", X_train.shape[1])
print("Number of PCA Components:", X_train_pca.shape[1])
print("Total Explained Variance:", round(float(pca.explained_variance_ratio_.sum()), 4))

pd.DataFrame({
    "component": [f"PC{i+1}" for i in range(len(pca.explained_variance_ratio_))],
    "explained_variance_ratio": pca.explained_variance_ratio_,
}).to_csv(OUTPUT_DIR / "pca_explained_variance.csv", index=False)

pca_model = RandomForestClassifier(
    n_estimators=200,
    random_state=RANDOM_STATE,
    class_weight="balanced",
    max_features="sqrt",
    n_jobs=-1,
)
pca_model.fit(X_train_pca, y_train)
results.append(
    evaluate_model("Random Forest PCA", pca_model, X_valid_pca, y_valid)
)


# ============================================================
# 15. COMPARE MODELS
# ============================================================

print_section("15. MODEL COMPARISON")

comparison = pd.DataFrame(results).sort_values("Accuracy", ascending=False)
comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
print(comparison.to_string(index=False))

plt.figure(figsize=(9, 5))
sns.barplot(data=comparison, x="Model", y="Accuracy", color="steelblue")
plt.ylim(0, 1)
plt.title("Random Forest Model Comparison")
plt.xticks(rotation=15, ha="right")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "model_comparison.png", dpi=150)
plt.close()

# Save a compact run summary.
summary = {
    "training_rows_after_cleaning": int(len(data)),
    "training_rows_used": int(len(X_train)),
    "validation_rows_used": int(len(X_valid)),
    "features_before_reduction": int(X_train.shape[1]),
    "features_after_selection": int(X_train_selected.shape[1]),
    "pca_components": int(X_train_pca.shape[1]),
    "pca_explained_variance": float(pca.explained_variance_ratio_.sum()),
    "model_results": results,
}
with open(OUTPUT_DIR / "run_summary.json", "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)

print("\nProject completed successfully.")
print("All generated files are saved in:", OUTPUT_DIR)
print("Note: unlabeled test rows were integrated for schema/data organization only;")
print("they were not used to train or evaluate the supervised models.")
