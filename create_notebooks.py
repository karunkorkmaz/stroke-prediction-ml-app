# ============================================================
# 🧠 create_notebooks.py
# ============================================================
#
# This script automatically recreates the Jupyter notebooks
# for the Stroke Prediction ML educational project.
#
# Developed for:
# Karun Korkmaz, MD
# Cardiac Surgeon & Clinical Cardiac Physiologist
#
# What this script does:
# ✅ Creates the notebooks/ folder if needed
# ✅ Recreates 8 educational Jupyter notebooks
# ✅ Adds markdown cells with short theory
# ✅ Adds beginner-friendly code cells with comments
# ✅ Does NOT modify app.py or app2.py
# ✅ Does NOT delete models or data
#
# How to run:
# python create_notebooks.py
# ============================================================

from pathlib import Path
import nbformat as nbf


# ============================================================
# 📁 Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

NOTEBOOKS_DIR.mkdir(exist_ok=True)


# ============================================================
# 🧰 Helper function to create notebooks
# ============================================================

def create_notebook(filename, cells):
    """
    Create a Jupyter notebook from a list of cells.

    Each cell should be a tuple:
        ("markdown", text)
        ("code", code)

    Parameters
    ----------
    filename : str
        Name of the notebook file.

    cells : list
        List of notebook cells.
    """

    nb = nbf.v4.new_notebook()

    notebook_cells = []

    for cell_type, content in cells:
        if cell_type == "markdown":
            notebook_cells.append(nbf.v4.new_markdown_cell(content))
        elif cell_type == "code":
            notebook_cells.append(nbf.v4.new_code_cell(content))
        else:
            raise ValueError(f"Unknown cell type: {cell_type}")

    nb["cells"] = notebook_cells

    output_path = NOTEBOOKS_DIR / filename

    with open(output_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    print(f"✅ Created: {output_path}")


# ============================================================
# 📘 Notebook 01 — Dataset Inspection
# ============================================================

notebook_01_cells = [
    (
        "markdown",
        """# 🧠 Stroke Prediction ML Project  
## Phase 1 — Dataset Inspection

In this notebook, we inspect the raw stroke prediction dataset.

We check:

- 📦 Dataset size
- 🧾 Column names
- 🔢 Numerical variables
- 🔤 Categorical variables
- ❓ Missing values
- 👥 Duplicate rows
- 🎯 Target distribution
- ⚠️ Class imbalance

This is the first step in every healthcare machine learning project because we need to understand the data before training models.
"""
    ),
    (
        "code",
        """# ============================================================
# 📚 Import libraries
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 👀 Show plots inside the notebook
%matplotlib inline

# 🎨 Clean plot style
sns.set_theme(style="whitegrid")

print("✅ Libraries imported successfully!")"""
    ),
    (
        "code",
        """# ============================================================
# 📥 Load the raw stroke dataset
# ============================================================

data_path = "../data/raw/healthcare-dataset-stroke-data.csv"

df = pd.read_csv(data_path)

print("✅ Dataset loaded successfully!")
print(f"📦 Dataset shape: {df.shape}")

df.head()"""
    ),
    (
        "code",
        """# ============================================================
# 📦 Dataset shape
# ============================================================

rows, columns = df.shape

print(f"📦 Number of rows/patients: {rows}")
print(f"🧾 Number of columns: {columns}")"""
    ),
    (
        "code",
        """# ============================================================
# 🧾 Column names
# ============================================================

df.columns.tolist()"""
    ),
    (
        "code",
        """# ============================================================
# 🔍 Basic dataset information
# ============================================================

df.info()"""
    ),
    (
        "code",
        """# ============================================================
# 📊 Summary statistics for numerical columns
# ============================================================

df.describe()"""
    ),
    (
        "code",
        """# ============================================================
# ❓ Missing values
# ============================================================

missing_values = df.isna().sum()

missing_table = pd.DataFrame({
    "missing_count": missing_values,
    "missing_percent": (missing_values / len(df) * 100).round(2)
})

missing_table[missing_table["missing_count"] > 0]"""
    ),
    (
        "code",
        """# ============================================================
# 👥 Duplicate rows
# ============================================================

duplicate_count = df.duplicated().sum()

print(f"👥 Number of duplicate rows: {duplicate_count}")"""
    ),
    (
        "code",
        """# ============================================================
# 🎯 Target distribution
# ============================================================

target_counts = df["stroke"].value_counts()
target_percentages = df["stroke"].value_counts(normalize=True) * 100

print("🎯 Stroke target counts:")
print(target_counts)

print("\\n📊 Stroke target percentages:")
print(target_percentages.round(2))"""
    ),
    (
        "code",
        """# ============================================================
# 📊 Plot target distribution
# ============================================================

plt.figure(figsize=(6, 4))

sns.countplot(
    data=df,
    x="stroke"
)

plt.title("Stroke Target Distribution")
plt.xlabel("Stroke Status")
plt.ylabel("Number of Patients")

plt.xticks(
    ticks=[0, 1],
    labels=["No Stroke", "Stroke"]
)

plt.show()"""
    ),
    (
        "code",
        """# ============================================================
# 🔢🔤 Identify numerical and categorical columns
# ============================================================

numerical_columns = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_columns = df.select_dtypes(include=["object"]).columns.tolist()

print("🔢 Numerical columns:")
print(numerical_columns)

print("\\n🔤 Categorical columns:")
print(categorical_columns)"""
    ),
    (
        "code",
        """# ============================================================
# 🔤 Unique values in categorical columns
# ============================================================

for column in categorical_columns:
    print(f"\\n🔹 Column: {column}")
    print(df[column].value_counts())"""
    ),
    (
        "markdown",
        """# ✅ Phase 1 Summary

The dataset is feasible for an educational stroke prediction ML project.

Important findings:

- The target variable is `stroke`.
- The dataset contains both numerical and categorical features.
- The `id` column is only an identifier and should not be used for modelling.
- The `bmi` column contains missing values.
- The target is strongly imbalanced.

Because stroke cases are rare, accuracy alone is not enough.

We should evaluate models using:

- Recall / sensitivity
- Precision
- F1-score
- ROC-AUC
- PR-AUC
- Confusion matrix
"""
    ),
]


# ============================================================
# 📘 Notebook 02 — EDA
# ============================================================

notebook_02_cells = [
    (
        "markdown",
        """# 🟦 Phase 2 — Exploratory Data Analysis

In this notebook, we explore how patient features relate to stroke.

We study:

- 👵 Age
- 🩸 Hypertension
- ❤️ Heart disease
- 🍬 Average glucose level
- ⚖️ BMI
- 🚬 Smoking status
- 🧑‍💼 Work type
- 💍 Marriage status
- 🏡 Residence type
- 🚻 Gender

EDA helps us understand the data clinically and statistically before modelling.
"""
    ),
    (
        "code",
        """# ============================================================
# 📚 Import libraries and load data
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

%matplotlib inline

sns.set_theme(style="whitegrid")

data_path = "../data/raw/healthcare-dataset-stroke-data.csv"
df = pd.read_csv(data_path)

print("✅ Dataset loaded successfully!")
print(f"📦 Shape: {df.shape}")

df.head()"""
    ),
    (
        "code",
        """# ============================================================
# 🎯 Target distribution reminder
# ============================================================

print("🎯 Stroke counts:")
print(df["stroke"].value_counts())

print("\\n📊 Stroke percentages:")
print((df["stroke"].value_counts(normalize=True) * 100).round(2))"""
    ),
    (
        "markdown",
        """## 👵 Age and Stroke

Age is one of the most important clinical risk factors for stroke.

Stroke risk generally increases with age because of vascular ageing, atherosclerosis, hypertension-related damage, and cardioembolic risk.
"""
    ),
    (
        "code",
        """# ============================================================
# 👵 Age distribution by stroke status
# ============================================================

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="stroke",
    y="age"
)

plt.title("Age Distribution by Stroke Status")
plt.xlabel("Stroke Status")
plt.ylabel("Age")

plt.xticks(
    ticks=[0, 1],
    labels=["No Stroke", "Stroke"]
)

plt.show()"""
    ),
    (
        "code",
        """# ============================================================
# 📊 Age summary by stroke status
# ============================================================

age_summary = df.groupby("stroke")["age"].describe()
age_summary"""
    ),
    (
        "code",
        """# ============================================================
# 📊 Age histogram by stroke status
# ============================================================

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="age",
    hue="stroke",
    bins=30,
    kde=True,
    element="step"
)

plt.title("Age Distribution According to Stroke Status")
plt.xlabel("Age")
plt.ylabel("Number of Patients")

plt.show()"""
    ),
    (
        "markdown",
        """## 🩸 Hypertension and Stroke

Hypertension is a major modifiable risk factor for stroke.

Because `stroke` is coded as 0/1, the mean of `stroke` in each group equals the stroke rate.
"""
    ),
    (
        "code",
        """# ============================================================
# 🩸 Stroke rate by hypertension
# ============================================================

hypertension_stroke_rate = (
    df.groupby("hypertension")["stroke"]
    .mean()
    .reset_index()
)

hypertension_stroke_rate["stroke_rate_percent"] = hypertension_stroke_rate["stroke"] * 100

hypertension_stroke_rate"""
    ),
    (
        "code",
        """# ============================================================
# 📊 Plot stroke rate by hypertension
# ============================================================

plt.figure(figsize=(7, 5))

sns.barplot(
    data=hypertension_stroke_rate,
    x="hypertension",
    y="stroke_rate_percent"
)

plt.title("Stroke Rate by Hypertension Status")
plt.xlabel("Hypertension Status")
plt.ylabel("Stroke Rate (%)")

plt.xticks(
    ticks=[0, 1],
    labels=["No Hypertension", "Hypertension"]
)

plt.show()"""
    ),
    (
        "markdown",
        """## ❤️ Heart Disease and Stroke

Heart disease can increase stroke risk through embolic mechanisms, vascular disease, atrial fibrillation, and shared cardiovascular risk factors.
"""
    ),
    (
        "code",
        """# ============================================================
# ❤️ Stroke rate by heart disease
# ============================================================

heart_disease_stroke_rate = (
    df.groupby("heart_disease")["stroke"]
    .mean()
    .reset_index()
)

heart_disease_stroke_rate["stroke_rate_percent"] = heart_disease_stroke_rate["stroke"] * 100

heart_disease_stroke_rate"""
    ),
    (
        "code",
        """# ============================================================
# 📊 Plot stroke rate by heart disease
# ============================================================

plt.figure(figsize=(7, 5))

sns.barplot(
    data=heart_disease_stroke_rate,
    x="heart_disease",
    y="stroke_rate_percent"
)

plt.title("Stroke Rate by Heart Disease Status")
plt.xlabel("Heart Disease Status")
plt.ylabel("Stroke Rate (%)")

plt.xticks(
    ticks=[0, 1],
    labels=["No Heart Disease", "Heart Disease"]
)

plt.show()"""
    ),
    (
        "markdown",
        """## 🍬 Average Glucose Level and Stroke

Average glucose may reflect diabetes or metabolic risk.

Diabetes and hyperglycemia are associated with vascular disease and increased stroke risk.
"""
    ),
    (
        "code",
        """# ============================================================
# 🍬 Glucose distribution by stroke status
# ============================================================

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="stroke",
    y="avg_glucose_level"
)

plt.title("Average Glucose Level by Stroke Status")
plt.xlabel("Stroke Status")
plt.ylabel("Average Glucose Level")

plt.xticks(
    ticks=[0, 1],
    labels=["No Stroke", "Stroke"]
)

plt.show()"""
    ),
    (
        "code",
        """# ============================================================
# 📊 Glucose summary by stroke status
# ============================================================

glucose_summary = df.groupby("stroke")["avg_glucose_level"].describe()
glucose_summary"""
    ),
    (
        "markdown",
        """## ⚖️ BMI and Stroke

BMI is related to metabolic and vascular risk, but the `bmi` column contains missing values.

We will handle missing BMI later using median imputation inside a pipeline.
"""
    ),
    (
        "code",
        """# ============================================================
# ⚖️ BMI distribution by stroke status
# ============================================================

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="stroke",
    y="bmi"
)

plt.title("BMI Distribution by Stroke Status")
plt.xlabel("Stroke Status")
plt.ylabel("BMI")

plt.xticks(
    ticks=[0, 1],
    labels=["No Stroke", "Stroke"]
)

plt.show()"""
    ),
    (
        "code",
        """# ============================================================
# ❓ BMI missing values by stroke status
# ============================================================

bmi_missing_by_stroke = (
    df.groupby("stroke")["bmi"]
    .apply(lambda x: x.isna().sum())
    .reset_index(name="missing_bmi_count")
)

bmi_missing_by_stroke"""
    ),
    (
        "markdown",
        """## 🚬 Categorical Variables and Stroke

We now examine categorical variables by calculating stroke rates within each category.
"""
    ),
    (
        "code",
        """# ============================================================
# 🔧 Helper function for categorical stroke-rate plots
# ============================================================

def plot_stroke_rate_by_category(data, category_column):
    \"\"\"
    Plot stroke rate for each category of a categorical variable.

    Because stroke is coded as:
        0 = no stroke
        1 = stroke

    The mean stroke value inside a group equals stroke rate.
    \"\"\"

    summary = (
        data.groupby(category_column)["stroke"]
        .mean()
        .reset_index()
    )

    summary["stroke_rate_percent"] = summary["stroke"] * 100

    summary = summary.sort_values(
        by="stroke_rate_percent",
        ascending=False
    )

    plt.figure(figsize=(8, 5))

    sns.barplot(
        data=summary,
        x=category_column,
        y="stroke_rate_percent"
    )

    plt.title(f"Stroke Rate by {category_column}")
    plt.xlabel(category_column)
    plt.ylabel("Stroke Rate (%)")
    plt.xticks(rotation=30, ha="right")
    plt.show()

    return summary"""
    ),
    (
        "code",
        """# 🚬 Smoking status and stroke

plot_stroke_rate_by_category(df, "smoking_status")"""
    ),
    (
        "code",
        """# 🧑‍💼 Work type and stroke

plot_stroke_rate_by_category(df, "work_type")"""
    ),
    (
        "code",
        """# 💍 Marriage status and stroke

plot_stroke_rate_by_category(df, "ever_married")"""
    ),
    (
        "code",
        """# 🏡 Residence type and stroke

plot_stroke_rate_by_category(df, "Residence_type")"""
    ),
    (
        "code",
        """# 🚻 Gender and stroke

plot_stroke_rate_by_category(df, "gender")"""
    ),
    (
        "markdown",
        """# ✅ Phase 2 Summary

Important observations:

- Age appears strongly associated with stroke.
- Hypertension and heart disease show higher crude stroke rates.
- Glucose is higher in stroke patients on average.
- BMI requires missing-value handling.
- Categorical variables may contain useful signals but should be interpreted carefully.

Important lesson:

Exploratory analysis suggests associations, not causality.
"""
    ),
]


# ============================================================
# 📘 Notebook 03 — Preprocessing and Splitting
# ============================================================

notebook_03_cells = [
    (
        "markdown",
        """# 🟩 Phase 3 — Data Cleaning and Preprocessing Pipeline

In this notebook, we prepare the stroke dataset for machine learning.

We will:

- 🧹 Remove the ID column
- 🎯 Separate features and target
- 🔢 Identify numerical features
- 🔤 Identify categorical features
- 🧪 Create train/test split
- ❓ Handle missing values
- 📏 Scale numerical values where needed
- 🔤 One-hot encode categorical variables
- 🛡️ Build preprocessing pipelines to avoid data leakage
- 💾 Save train/test datasets for later notebooks
"""
    ),
    (
        "code",
        """# ============================================================
# 📚 Import libraries
# ============================================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

print("✅ Libraries imported successfully!")

data_path = "../data/raw/healthcare-dataset-stroke-data.csv"
df = pd.read_csv(data_path)

print("✅ Dataset loaded successfully!")
print(f"📦 Shape: {df.shape}")

df.head()"""
    ),
    (
        "code",
        """# ============================================================
# 🔍 Quick data reminder
# ============================================================

print("🧾 Dataset columns:")
print(df.columns.tolist())

print("\\n❓ Missing values:")
print(df.isna().sum())

print("\\n🎯 Target distribution:")
print(df["stroke"].value_counts())"""
    ),
    (
        "markdown",
        """## 🧹 Remove the ID column

The `id` column is only a patient identifier.

It does not contain clinical information for prediction, so we remove it.
"""
    ),
    (
        "code",
        """# ============================================================
# 🧹 Remove ID column
# ============================================================

df_model = df.copy()

df_model = df_model.drop(columns=["id"])

print("✅ ID column removed.")
print(df_model.columns.tolist())

df_model.head()"""
    ),
    (
        "markdown",
        """## 🎯 Separate Features and Target

`X` contains the input features.

`y` contains the target variable:

- 0 = no stroke
- 1 = stroke
"""
    ),
    (
        "code",
        """# ============================================================
# 🎯 Separate features and target
# ============================================================

X = df_model.drop(columns=["stroke"])
y = df_model["stroke"]

print(f"✅ X shape: {X.shape}")
print(f"✅ y shape: {y.shape}")

print("\\n🧾 Feature columns:")
print(X.columns.tolist())"""
    ),
    (
        "code",
        """# ============================================================
# 🔢🔤 Identify numerical and categorical features
# ============================================================

numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

print("🔢 Numerical features:")
print(numeric_features)

print("\\n🔤 Categorical features:")
print(categorical_features)"""
    ),
    (
        "markdown",
        """## 🧪 Train/Test Split

We use stratified splitting because stroke is rare.

This preserves the percentage of stroke cases in both training and test sets.
"""
    ),
    (
        "code",
        """# ============================================================
# 🧪 Train/test split
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("✅ Train/test split completed.")
print(f"📦 X_train shape: {X_train.shape}")
print(f"📦 X_test shape:  {X_test.shape}")
print(f"🎯 y_train shape: {y_train.shape}")
print(f"🎯 y_test shape:  {y_test.shape}")

print("\\n🎯 Training target distribution:")
print(y_train.value_counts(normalize=True).round(4) * 100)

print("\\n🎯 Test target distribution:")
print(y_test.value_counts(normalize=True).round(4) * 100)"""
    ),
    (
        "markdown",
        """## 🛡️ Build Preprocessing Pipelines

Pipelines protect against data leakage.

The preprocessing steps learn only from training data, then apply the same rules to test data.
"""
    ),
    (
        "code",
        """# ============================================================
# 🔢 Numerical preprocessing pipeline
# ============================================================

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

print("✅ Numerical preprocessing pipeline created.")"""
    ),
    (
        "code",
        """# ============================================================
# 🔤 Categorical preprocessing pipeline
# ============================================================

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]
)

print("✅ Categorical preprocessing pipeline created.")"""
    ),
    (
        "code",
        """# ============================================================
# 🧱 Combine preprocessing
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

print("✅ Full preprocessing pipeline created.")"""
    ),
    (
        "code",
        """# ============================================================
# 🧪 Test preprocessing
# ============================================================

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("✅ Preprocessing completed successfully!")
print(f"📦 X_train_processed shape: {X_train_processed.shape}")
print(f"📦 X_test_processed shape:  {X_test_processed.shape}")"""
    ),
    (
        "code",
        """# ============================================================
# 🧾 Get transformed feature names
# ============================================================

numeric_feature_names = numeric_features

categorical_feature_names = (
    preprocessor
    .named_transformers_["cat"]
    .named_steps["onehot"]
    .get_feature_names_out(categorical_features)
    .tolist()
)

all_feature_names = numeric_feature_names + categorical_feature_names

print(f"✅ Total transformed features: {len(all_feature_names)}")

all_feature_names"""
    ),
    (
        "code",
        """# ============================================================
# 👀 Convert processed training data to DataFrame
# ============================================================

if hasattr(X_train_processed, "toarray"):
    X_train_processed_array = X_train_processed.toarray()
else:
    X_train_processed_array = X_train_processed

X_train_processed_df = pd.DataFrame(
    X_train_processed_array,
    columns=all_feature_names
)

X_train_processed_df.head()"""
    ),
    (
        "code",
        """# ============================================================
# 💾 Save train/test data
# ============================================================

X_train.to_csv("../data/processed/X_train.csv", index=False)
X_test.to_csv("../data/processed/X_test.csv", index=False)

y_train.to_csv("../data/processed/y_train.csv", index=False)
y_test.to_csv("../data/processed/y_test.csv", index=False)

print("✅ Train/test datasets saved successfully!")
print("📁 Saved to: ../data/processed/")"""
    ),
    (
        "markdown",
        """# ✅ Phase 3 Summary

We completed:

- Removed `id`
- Separated `X` and `y`
- Created stratified train/test split
- Built preprocessing pipelines
- Tested preprocessing
- Saved train/test datasets

Next step: model training.
"""
    ),
]


# ============================================================
# Shared model notebook helper content
# ============================================================

common_imports_model = """# ============================================================
# 📚 Import libraries
# ============================================================

import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

import joblib

sns.set_theme(style="whitegrid")

print("✅ Libraries imported successfully!")"""

load_train_test_code = """# ============================================================
# 📥 Load saved train/test data
# ============================================================

X_train = pd.read_csv("../data/processed/X_train.csv")
X_test = pd.read_csv("../data/processed/X_test.csv")

y_train = pd.read_csv("../data/processed/y_train.csv").squeeze("columns")
y_test = pd.read_csv("../data/processed/y_test.csv").squeeze("columns")

print("✅ Train/test data loaded successfully!")
print(f"📦 X_train shape: {X_train.shape}")
print(f"📦 X_test shape:  {X_test.shape}")
print(f"🎯 y_train shape: {y_train.shape}")
print(f"🎯 y_test shape:  {y_test.shape}")

X_train.head()"""

identify_features_code = """# ============================================================
# 🔢🔤 Identify numerical and categorical features
# ============================================================

numeric_features = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = X_train.select_dtypes(include=["object"]).columns.tolist()

print("🔢 Numerical features:")
print(numeric_features)

print("\\n🔤 Categorical features:")
print(categorical_features)"""


# ============================================================
# 📘 Notebook 04 — Logistic Regression
# ============================================================

notebook_04_cells = [
    (
        "markdown",
        """# 🟨 Phase 4 — Logistic Regression for Stroke Prediction

Logistic Regression is a classic baseline model for binary classification.

It estimates the probability of the positive class:

- 0 = no stroke
- 1 = stroke

Because stroke is rare, we use `class_weight="balanced"`.
"""
    ),
    ("code", common_imports_model +
     "\n\nfrom sklearn.linear_model import LogisticRegression"),
    ("code", load_train_test_code),
    ("code", identify_features_code),
    (
        "code",
        """# ============================================================
# 🧱 Build preprocessing pipeline
# ============================================================

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

print("✅ Preprocessing pipeline created.")"""
    ),
    (
        "code",
        """# ============================================================
# 🤖 Build Logistic Regression pipeline
# ============================================================

log_reg_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

log_reg_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", log_reg_model)
    ]
)

print("✅ Logistic Regression pipeline created.")"""
    ),
    (
        "code",
        """# ============================================================
# 🏋️ Train model
# ============================================================

start_train_time = time.time()

log_reg_pipeline.fit(X_train, y_train)

end_train_time = time.time()

training_time = end_train_time - start_train_time

print("✅ Logistic Regression model trained successfully!")
print(f"⏱️ Training time: {training_time:.4f} seconds")"""
    ),
    (
        "code",
        """# ============================================================
# 🔮 Predict and measure prediction time
# ============================================================

start_pred_time = time.time()

y_pred = log_reg_pipeline.predict(X_test)
y_proba = log_reg_pipeline.predict_proba(X_test)[:, 1]

end_pred_time = time.time()

total_prediction_time = end_pred_time - start_pred_time
prediction_time_per_patient = total_prediction_time / len(X_test)

print("✅ Predictions completed successfully!")
print(f"⏱️ Total prediction time: {total_prediction_time:.6f} seconds")
print(f"⚡ Prediction time per patient: {prediction_time_per_patient:.8f} seconds")"""
    ),
    (
        "code",
        """# ============================================================
# 📊 Calculate metrics
# ============================================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_proba)
pr_auc = average_precision_score(y_test, y_proba)

metrics = {
    "Model": "Logistic Regression",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1-score": f1,
    "ROC-AUC": roc_auc,
    "PR-AUC": pr_auc,
    "Training Time (seconds)": training_time,
    "Total Prediction Time (seconds)": total_prediction_time,
    "Prediction Time per Patient (seconds)": prediction_time_per_patient
}

metrics_df = pd.DataFrame([metrics])

metrics_df"""
    ),
    (
        "code",
        """# ============================================================
# 🧮 Confusion matrix
# ============================================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Predicted No Stroke", "Predicted Stroke"],
    yticklabels=["Actual No Stroke", "Actual Stroke"]
)

plt.title("Confusion Matrix — Logistic Regression")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.show()

print("🧮 Confusion matrix values:")
print(cm)"""
    ),
    (
        "code",
        """# ============================================================
# 📋 Classification report
# ============================================================

print("📋 Classification Report — Logistic Regression")
print(classification_report(
    y_test,
    y_pred,
    target_names=["No Stroke", "Stroke"],
    zero_division=0
))"""
    ),
    (
        "code",
        """# ============================================================
# 📈 ROC Curve
# ============================================================

RocCurveDisplay.from_estimator(
    log_reg_pipeline,
    X_test,
    y_test
)

plt.title("ROC Curve — Logistic Regression")
plt.show()"""
    ),
    (
        "code",
        """# ============================================================
# 📈 Precision-Recall Curve
# ============================================================

PrecisionRecallDisplay.from_estimator(
    log_reg_pipeline,
    X_test,
    y_test
)

plt.title("Precision-Recall Curve — Logistic Regression")
plt.show()"""
    ),
    (
        "code",
        """# ============================================================
# 💾 Save model and metrics
# ============================================================

joblib.dump(
    log_reg_pipeline,
    "../models/logistic_regression_model.pkl"
)

metrics_df.to_csv(
    "../models/logistic_regression_metrics.csv",
    index=False
)

print("✅ Logistic Regression model and metrics saved.")"""
    ),
    (
        "markdown",
        """# ✅ Phase 4 Summary

Logistic Regression is a strong baseline.

In this project it achieved good recall, but low precision, meaning it detected many stroke cases but also created many false positives.
"""
    ),
]


# ============================================================
# 📘 Notebook 05 — KNN
# ============================================================

notebook_05_cells = [
    (
        "markdown",
        """# 🟦 Phase 5 — KNN Classifier

K-Nearest Neighbors is a similarity-based classifier.

It classifies a new patient based on nearby training patients.

KNN is sensitive to scaling and can struggle with imbalanced data.
"""
    ),
    ("code", common_imports_model +
     "\n\nfrom sklearn.neighbors import KNeighborsClassifier"),
    ("code", load_train_test_code),
    ("code", identify_features_code),
    (
        "code",
        """# ============================================================
# 🧱 Build preprocessing pipeline
# ============================================================

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

print("✅ Preprocessing pipeline created.")"""
    ),
    (
        "code",
        """# ============================================================
# 🤖 Build KNN pipeline
# ============================================================

knn_model = KNeighborsClassifier(
    n_neighbors=15,
    weights="distance",
    metric="minkowski",
    p=2
)

knn_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", knn_model)
    ]
)

print("✅ KNN pipeline created.")"""
    ),
    (
        "code",
        """# ============================================================
# 🏋️ Train model
# ============================================================

start_train_time = time.time()

knn_pipeline.fit(X_train, y_train)

end_train_time = time.time()

training_time = end_train_time - start_train_time

print("✅ KNN model trained successfully!")
print(f"⏱️ Training time: {training_time:.4f} seconds")"""
    ),
    (
        "code",
        """# ============================================================
# 🔮 Predict and measure prediction time
# ============================================================

start_pred_time = time.time()

y_pred = knn_pipeline.predict(X_test)
y_proba = knn_pipeline.predict_proba(X_test)[:, 1]

end_pred_time = time.time()

total_prediction_time = end_pred_time - start_pred_time
prediction_time_per_patient = total_prediction_time / len(X_test)

print("✅ Predictions completed successfully!")
print(f"⏱️ Total prediction time: {total_prediction_time:.6f} seconds")
print(f"⚡ Prediction time per patient: {prediction_time_per_patient:.8f} seconds")"""
    ),
    (
        "code",
        """# ============================================================
# 📊 Calculate metrics
# ============================================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_proba)
pr_auc = average_precision_score(y_test, y_proba)

metrics = {
    "Model": "KNN Classifier",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1-score": f1,
    "ROC-AUC": roc_auc,
    "PR-AUC": pr_auc,
    "Training Time (seconds)": training_time,
    "Total Prediction Time (seconds)": total_prediction_time,
    "Prediction Time per Patient (seconds)": prediction_time_per_patient
}

metrics_df = pd.DataFrame([metrics])

metrics_df"""
    ),
    (
        "code",
        """# ============================================================
# 🧮 Confusion matrix
# ============================================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Predicted No Stroke", "Predicted Stroke"],
    yticklabels=["Actual No Stroke", "Actual Stroke"]
)

plt.title("Confusion Matrix — KNN")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.show()

print("🧮 Confusion matrix values:")
print(cm)"""
    ),
    (
        "code",
        """# ============================================================
# 📋 Classification report
# ============================================================

print("📋 Classification Report — KNN")
print(classification_report(
    y_test,
    y_pred,
    target_names=["No Stroke", "Stroke"],
    zero_division=0
))"""
    ),
    (
        "code",
        """# ============================================================
# 📈 ROC Curve
# ============================================================

RocCurveDisplay.from_estimator(
    knn_pipeline,
    X_test,
    y_test
)

plt.title("ROC Curve — KNN")
plt.show()"""
    ),
    (
        "code",
        """# ============================================================
# 📈 Precision-Recall Curve
# ============================================================

PrecisionRecallDisplay.from_estimator(
    knn_pipeline,
    X_test,
    y_test
)

plt.title("Precision-Recall Curve — KNN")
plt.show()"""
    ),
    (
        "code",
        """# ============================================================
# 💾 Save model and metrics
# ============================================================

joblib.dump(
    knn_pipeline,
    "../models/knn_model.pkl"
)

metrics_df.to_csv(
    "../models/knn_metrics.csv",
    index=False
)

print("✅ KNN model and metrics saved.")"""
    ),
    (
        "markdown",
        """# ✅ Phase 5 Summary

KNN showed a major educational lesson:

A model can have high accuracy but still fail clinically if it misses all stroke cases.
"""
    ),
]


# ============================================================
# 📘 Notebook 06 — Random Forest
# ============================================================

notebook_06_cells = [
    (
        "markdown",
        """# 🟧 Phase 6 — Random Forest Classifier

Random Forest is an ensemble method that combines many decision trees.

It can capture non-linear patterns and feature interactions.

We use `class_weight="balanced"` to help with class imbalance.
"""
    ),
    (
        "code",
        common_imports_model.replace(
            "from sklearn.preprocessing import StandardScaler, OneHotEncoder",
            "from sklearn.preprocessing import OneHotEncoder"
        ) + "\n\nfrom sklearn.ensemble import RandomForestClassifier"
    ),
    ("code", load_train_test_code),
    ("code", identify_features_code),
    (
        "code",
        """# ============================================================
# 🧱 Build preprocessing pipeline
# ============================================================

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

print("✅ Preprocessing pipeline created.")"""
    ),
    (
        "code",
        """# ============================================================
# 🌲 Build Random Forest pipeline
# ============================================================

random_forest_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=6,
    min_samples_leaf=10,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

random_forest_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", random_forest_model)
    ]
)

print("✅ Random Forest pipeline created.")"""
    ),
    (
        "code",
        """# ============================================================
# 🏋️ Train model
# ============================================================

start_train_time = time.time()

random_forest_pipeline.fit(X_train, y_train)

end_train_time = time.time()

training_time = end_train_time - start_train_time

print("✅ Random Forest model trained successfully!")
print(f"⏱️ Training time: {training_time:.4f} seconds")"""
    ),
    (
        "code",
        """# ============================================================
# 🔮 Predict and measure prediction time
# ============================================================

start_pred_time = time.time()

y_pred = random_forest_pipeline.predict(X_test)
y_proba = random_forest_pipeline.predict_proba(X_test)[:, 1]

end_pred_time = time.time()

total_prediction_time = end_pred_time - start_pred_time
prediction_time_per_patient = total_prediction_time / len(X_test)

print("✅ Predictions completed successfully!")
print(f"⏱️ Total prediction time: {total_prediction_time:.6f} seconds")
print(f"⚡ Prediction time per patient: {prediction_time_per_patient:.8f} seconds")"""
    ),
    (
        "code",
        """# ============================================================
# 📊 Calculate metrics
# ============================================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_proba)
pr_auc = average_precision_score(y_test, y_proba)

metrics = {
    "Model": "Random Forest Classifier",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1-score": f1,
    "ROC-AUC": roc_auc,
    "PR-AUC": pr_auc,
    "Training Time (seconds)": training_time,
    "Total Prediction Time (seconds)": total_prediction_time,
    "Prediction Time per Patient (seconds)": prediction_time_per_patient
}

metrics_df = pd.DataFrame([metrics])

metrics_df"""
    ),
    (
        "code",
        """# ============================================================
# 🧮 Confusion matrix
# ============================================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=["Predicted No Stroke", "Predicted Stroke"],
    yticklabels=["Actual No Stroke", "Actual Stroke"]
)

plt.title("Confusion Matrix — Random Forest")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.show()

print("🧮 Confusion matrix values:")
print(cm)"""
    ),
    (
        "code",
        """# ============================================================
# 📋 Classification report
# ============================================================

print("📋 Classification Report — Random Forest")
print(classification_report(
    y_test,
    y_pred,
    target_names=["No Stroke", "Stroke"],
    zero_division=0
))"""
    ),
    (
        "code",
        """# ============================================================
# 🌟 Feature importance
# ============================================================

fitted_preprocessor = random_forest_pipeline.named_steps["preprocessor"]

numeric_feature_names = numeric_features

categorical_feature_names = (
    fitted_preprocessor
    .named_transformers_["cat"]
    .named_steps["onehot"]
    .get_feature_names_out(categorical_features)
    .tolist()
)

all_feature_names = numeric_feature_names + categorical_feature_names

importances = random_forest_pipeline.named_steps["model"].feature_importances_

feature_importance_df = pd.DataFrame({
    "feature": all_feature_names,
    "importance": importances
}).sort_values(by="importance", ascending=False)

feature_importance_df.head(15)"""
    ),
    (
        "code",
        """# ============================================================
# 📊 Plot feature importance
# ============================================================

top_features = feature_importance_df.head(15)

plt.figure(figsize=(9, 6))

sns.barplot(
    data=top_features,
    x="importance",
    y="feature"
)

plt.title("Top 15 Feature Importances — Random Forest")
plt.xlabel("Importance")
plt.ylabel("Feature")

plt.show()"""
    ),
    (
        "code",
        """# ============================================================
# 💾 Save model, metrics, and feature importance
# ============================================================

joblib.dump(
    random_forest_pipeline,
    "../models/random_forest_model.pkl"
)

metrics_df.to_csv(
    "../models/random_forest_metrics.csv",
    index=False
)

feature_importance_df.to_csv(
    "../models/random_forest_feature_importance.csv",
    index=False
)

print("✅ Random Forest model, metrics, and feature importance saved.")"""
    ),
    (
        "markdown",
        """# ✅ Phase 6 Summary

Random Forest achieved good recall but produced many false positives.

Feature importance suggested clinically reasonable predictors such as age, glucose, BMI, hypertension, and heart disease.
"""
    ),
]


# ============================================================
# 📘 Notebook 07 — XGBoost
# ============================================================

notebook_07_cells = [
    (
        "markdown",
        """# 🟥 Phase 7 — XGBoost Classifier

XGBoost is a gradient boosting model.

It builds trees sequentially, where each tree tries to correct previous errors.

We use `scale_pos_weight` to handle class imbalance.
"""
    ),
    (
        "code",
        common_imports_model.replace(
            "from sklearn.preprocessing import StandardScaler, OneHotEncoder",
            "from sklearn.preprocessing import OneHotEncoder"
        ) + "\n\nfrom xgboost import XGBClassifier"
    ),
    ("code", load_train_test_code),
    ("code", identify_features_code),
    (
        "code",
        """# ============================================================
# ⚖️ Calculate scale_pos_weight
# ============================================================

negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

scale_pos_weight = negative_count / positive_count

print("⚖️ Class balance in training data:")
print(f"No stroke cases: {negative_count}")
print(f"Stroke cases:    {positive_count}")
print(f"✅ scale_pos_weight: {scale_pos_weight:.2f}")"""
    ),
    (
        "code",
        """# ============================================================
# 🧱 Build preprocessing pipeline
# ============================================================

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

print("✅ Preprocessing pipeline created.")"""
    ),
    (
        "code",
        """# ============================================================
# 🚀 Build XGBoost pipeline
# ============================================================

xgb_model = XGBClassifier(
    n_estimators=200,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

xgb_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", xgb_model)
    ]
)

print("✅ XGBoost pipeline created.")"""
    ),
    (
        "code",
        """# ============================================================
# 🏋️ Train model
# ============================================================

start_train_time = time.time()

xgb_pipeline.fit(X_train, y_train)

end_train_time = time.time()

training_time = end_train_time - start_train_time

print("✅ XGBoost model trained successfully!")
print(f"⏱️ Training time: {training_time:.4f} seconds")"""
    ),
    (
        "code",
        """# ============================================================
# 🔮 Predict and measure prediction time
# ============================================================

start_pred_time = time.time()

y_pred = xgb_pipeline.predict(X_test)
y_proba = xgb_pipeline.predict_proba(X_test)[:, 1]

end_pred_time = time.time()

total_prediction_time = end_pred_time - start_pred_time
prediction_time_per_patient = total_prediction_time / len(X_test)

print("✅ Predictions completed successfully!")
print(f"⏱️ Total prediction time: {total_prediction_time:.6f} seconds")
print(f"⚡ Prediction time per patient: {prediction_time_per_patient:.8f} seconds")"""
    ),
    (
        "code",
        """# ============================================================
# 📊 Calculate metrics
# ============================================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_proba)
pr_auc = average_precision_score(y_test, y_proba)

metrics = {
    "Model": "XGBoost Classifier",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1-score": f1,
    "ROC-AUC": roc_auc,
    "PR-AUC": pr_auc,
    "Training Time (seconds)": training_time,
    "Total Prediction Time (seconds)": total_prediction_time,
    "Prediction Time per Patient (seconds)": prediction_time_per_patient
}

metrics_df = pd.DataFrame([metrics])

metrics_df"""
    ),
    (
        "code",
        """# ============================================================
# 🧮 Confusion matrix
# ============================================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Reds",
    xticklabels=["Predicted No Stroke", "Predicted Stroke"],
    yticklabels=["Actual No Stroke", "Actual Stroke"]
)

plt.title("Confusion Matrix — XGBoost")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.show()

print("🧮 Confusion matrix values:")
print(cm)"""
    ),
    (
        "code",
        """# ============================================================
# 📋 Classification report
# ============================================================

print("📋 Classification Report — XGBoost")
print(classification_report(
    y_test,
    y_pred,
    target_names=["No Stroke", "Stroke"],
    zero_division=0
))"""
    ),
    (
        "code",
        """# ============================================================
# 🌟 Feature importance
# ============================================================

fitted_preprocessor = xgb_pipeline.named_steps["preprocessor"]

numeric_feature_names = numeric_features

categorical_feature_names = (
    fitted_preprocessor
    .named_transformers_["cat"]
    .named_steps["onehot"]
    .get_feature_names_out(categorical_features)
    .tolist()
)

all_feature_names = numeric_feature_names + categorical_feature_names

importances = xgb_pipeline.named_steps["model"].feature_importances_

feature_importance_df = pd.DataFrame({
    "feature": all_feature_names,
    "importance": importances
}).sort_values(by="importance", ascending=False)

feature_importance_df.head(15)"""
    ),
    (
        "code",
        """# ============================================================
# 📊 Plot feature importance
# ============================================================

top_features = feature_importance_df.head(15)

plt.figure(figsize=(9, 6))

sns.barplot(
    data=top_features,
    x="importance",
    y="feature"
)

plt.title("Top 15 Feature Importances — XGBoost")
plt.xlabel("Importance")
plt.ylabel("Feature")

plt.show()"""
    ),
    (
        "code",
        """# ============================================================
# 💾 Save model, metrics, and feature importance
# ============================================================

joblib.dump(
    xgb_pipeline,
    "../models/xgboost_model.pkl"
)

metrics_df.to_csv(
    "../models/xgboost_metrics.csv",
    index=False
)

feature_importance_df.to_csv(
    "../models/xgboost_feature_importance.csv",
    index=False
)

print("✅ XGBoost model, metrics, and feature importance saved.")"""
    ),
    (
        "markdown",
        """# ✅ Phase 7 Summary

XGBoost showed the best overall balance among the sensitive models in this project.

It kept recall high while reducing false positives compared with Logistic Regression and Random Forest.
"""
    ),
]


# ============================================================
# 📘 Notebook 08 — Model Comparison
# ============================================================

notebook_08_cells = [
    (
        "markdown",
        """# 🟪 Phase 8 — Model Comparison

In this notebook, we compare all four trained models:

1. Logistic Regression
2. KNN Classifier
3. Random Forest Classifier
4. XGBoost Classifier

Because stroke is rare, we focus on:

- Recall
- Precision
- F1-score
- ROC-AUC
- PR-AUC
- Prediction time

Accuracy alone can be misleading.
"""
    ),
    (
        "code",
        """# ============================================================
# 📚 Import libraries
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

print("✅ Libraries imported successfully!")"""
    ),
    (
        "code",
        """# ============================================================
# 📥 Load saved metrics
# ============================================================

log_reg_metrics = pd.read_csv("../models/logistic_regression_metrics.csv")
knn_metrics = pd.read_csv("../models/knn_metrics.csv")
rf_metrics = pd.read_csv("../models/random_forest_metrics.csv")
xgb_metrics = pd.read_csv("../models/xgboost_metrics.csv")

comparison_df = pd.concat(
    [
        log_reg_metrics,
        knn_metrics,
        rf_metrics,
        xgb_metrics
    ],
    ignore_index=True
)

print("✅ All model metrics loaded successfully!")

comparison_df"""
    ),
    (
        "code",
        """# ============================================================
# 🧾 Rounded comparison table
# ============================================================

comparison_rounded = comparison_df.copy()

numeric_columns = comparison_rounded.select_dtypes(include="number").columns
comparison_rounded[numeric_columns] = comparison_rounded[numeric_columns].round(4)

comparison_rounded"""
    ),
    (
        "code",
        """# ============================================================
# 🎯 Sort by Recall
# ============================================================

comparison_rounded.sort_values(
    by="Recall",
    ascending=False
)"""
    ),
    (
        "code",
        """# ============================================================
# ⚖️ Sort by F1-score
# ============================================================

comparison_rounded.sort_values(
    by="F1-score",
    ascending=False
)"""
    ),
    (
        "code",
        """# ============================================================
# 📈 Sort by ROC-AUC
# ============================================================

comparison_rounded.sort_values(
    by="ROC-AUC",
    ascending=False
)"""
    ),
    (
        "code",
        """# ============================================================
# 📊 Helper function for model metric plots
# ============================================================

def plot_metric(metric_name):
    plt.figure(figsize=(9, 5))

    sns.barplot(
        data=comparison_rounded,
        x="Model",
        y=metric_name
    )

    plt.title(f"Model Comparison — {metric_name}")
    plt.xlabel("Model")
    plt.ylabel(metric_name)
    plt.xticks(rotation=25, ha="right")
    plt.show()"""
    ),
    (
        "code",
        """# 📊 Compare Recall

plot_metric("Recall")"""
    ),
    (
        "code",
        """# 📊 Compare Precision

plot_metric("Precision")"""
    ),
    (
        "code",
        """# 📊 Compare F1-score

plot_metric("F1-score")"""
    ),
    (
        "code",
        """# 📊 Compare ROC-AUC

plot_metric("ROC-AUC")"""
    ),
    (
        "code",
        """# 📊 Compare PR-AUC

plot_metric("PR-AUC")"""
    ),
    (
        "code",
        """# ⚡ Compare prediction time

plot_metric("Prediction Time per Patient (seconds)")"""
    ),
    (
        "code",
        """# ============================================================
# 💾 Save combined model comparison
# ============================================================

comparison_rounded.to_csv(
    "../models/model_comparison.csv",
    index=False
)

print("✅ Combined model comparison saved successfully!")
print("📁 Saved to: ../models/model_comparison.csv")"""
    ),
    (
        "markdown",
        """# ✅ Phase 8 Summary

Main findings:

- Logistic Regression detected many stroke cases but produced many false positives.
- KNN had high accuracy but detected zero stroke cases.
- Random Forest behaved similarly to Logistic Regression.
- XGBoost had the best overall balance among the sensitive models.
- Accuracy alone was misleading.
- Recall, F1-score, ROC-AUC, and PR-AUC were more informative.

This comparison supports the educational message in the Streamlit app.
"""
    ),
]


# ============================================================
# 🚀 Create all notebooks
# ============================================================

create_notebook("01_dataset_inspection.ipynb", notebook_01_cells)
create_notebook("02_eda_stroke_dataset.ipynb", notebook_02_cells)
create_notebook("03_preprocessing_and_splitting.ipynb", notebook_03_cells)
create_notebook("04_logistic_regression_model.ipynb", notebook_04_cells)
create_notebook("05_knn_classifier_model.ipynb", notebook_05_cells)
create_notebook("06_random_forest_model.ipynb", notebook_06_cells)
create_notebook("07_xgboost_model.ipynb", notebook_07_cells)
create_notebook("08_model_comparison.ipynb", notebook_08_cells)

print("\n🎉 All notebooks were recreated successfully!")
print(f"📁 Notebook folder: {NOTEBOOKS_DIR}")
print("\n✅ You can now open them in VS Code.")
print("✅ Select your .venv kernel if VS Code asks for a kernel.")
