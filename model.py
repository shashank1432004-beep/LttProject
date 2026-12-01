"""
model.py - FlixPatrol baseline training script (robust to sklearn version differences)

Place this file in the same folder as your flixpatrol.csv (the LTT folder).
Usage:
    python model.py
    python model.py --target Rank
    python model.py --no-plot
"""

import os
import sys
import argparse
import inspect
import pandas as pd
import numpy as np
from joblib import dump
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, f1_score, classification_report
import matplotlib.pyplot as plt

# ---- Config ----
RANDOM_STATE = 42
TEST_SIZE = 0.20

# ---- CLI ----
parser = argparse.ArgumentParser(description="Train baseline model on flixpatrol.csv")
parser.add_argument("--target", type=str, help="Name of the target column")
parser.add_argument("--no-plot", action="store_true", help="Disable plotting (useful for headless)")
args = parser.parse_args()

# ---- locate CSV in same folder as script ----
script_dir = os.path.dirname(os.path.abspath(__file__))
expected = os.path.join(script_dir, "flixpatrol.csv")

csv_path = None
if os.path.exists(expected):
    csv_path = expected
else:
    # fallback: first CSV in folder
    for fn in os.listdir(script_dir):
        if fn.lower().endswith(".csv"):
            csv_path = os.path.join(script_dir, fn)
            print(f"[info] 'flixpatrol.csv' not found; using first CSV found: {fn}")
            break

if csv_path is None:
    print(f"Error: No CSV found in folder '{script_dir}'. Place 'flixpatrol.csv' there and re-run.")
    sys.exit(1)

print(f"Loading data from: {csv_path}")
df = pd.read_csv(csv_path)
print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# ---- target selection ----
TARGET_COLUMN = args.target
if TARGET_COLUMN is None:
    common = [c for c in df.columns if c.lower() in ("target", "label", "popularity", "rating", "score", "views", "votes", "rank")]
    if common:
        TARGET_COLUMN = common[0]
        print(f"[info] Auto-selected target column by name: {TARGET_COLUMN}")
    else:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        large_num = [c for c in numeric_cols if df[c].nunique() > 20]
        if large_num:
            TARGET_COLUMN = large_num[0]
            print(f"[info] Auto-selected numeric target (regression candidate): {TARGET_COLUMN}")
        else:
            small_card = [c for c in df.columns if 1 < df[c].nunique() <= 30]
            if small_card:
                TARGET_COLUMN = small_card[0]
                print(f"[info] Auto-selected small-cardinality target (classification candidate): {TARGET_COLUMN}")
            else:
                print("Error: Could not auto-detect a target column. Re-run with --target COLUMN_NAME")
                sys.exit(1)

if TARGET_COLUMN not in df.columns:
    print(f"Error: Specified target '{TARGET_COLUMN}' not found in CSV columns.")
    print("Available columns:", list(df.columns))
    sys.exit(1)

print(f"Using target column: {TARGET_COLUMN}")

# ---- infer task ----
y = df[TARGET_COLUMN]
if y.dtype.kind in "biufc" and y.nunique() > 20:
    task = "regression"
else:
    task = "classification"
print(f"Inferred task: {task}")

# ---- prepare features ----
X = df.drop(columns=[TARGET_COLUMN])

# drop id-like columns (unique per row or name ending with id)
id_like = [c for c in X.columns if (X[c].nunique() == X.shape[0]) or c.lower().endswith("id")]
if id_like:
    print(f"[info] Dropping ID-like columns: {id_like}")
    X = X.drop(columns=id_like)

numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

print(f"Numeric features ({len(numeric_features)}): {numeric_features}")
print(f"Categorical features ({len(categorical_features)}): {categorical_features}")

# ---- OneHotEncoder compatibility ----
ohe_kwargs = {"handle_unknown": "ignore"}
sig = inspect.signature(OneHotEncoder)
if "sparse_output" in sig.parameters:
    ohe_kwargs["sparse_output"] = False
elif "sparse" in sig.parameters:
    ohe_kwargs["sparse"] = False
# else: leave defaults (may return sparse matrix)

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(**ohe_kwargs)),
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features),
], remainder="drop")

# ---- train/test split ----
stratify_arg = None
if task == "classification" and y.nunique() > 1 and y.nunique() <= 30:
    stratify_arg = y

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=stratify_arg
)
print(f"Train rows: {X_train.shape[0]}, Test rows: {X_test.shape[0]}")

# ---- baseline model ----
label_encoder = None
encode_labels = False

if task == "regression":
    model = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])
    print("Training RandomForestRegressor (baseline)...")
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    # compute RMSE in a version-robust way
    try:
        # newer sklearn may accept squared=False, but older may not
        rmse = np.sqrt(mean_squared_error(y_test, preds))
    except TypeError:
        rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    print(f"Baseline regression: RMSE = {rmse:.4f}, R2 = {r2:.4f}")
else:
    if y_train.dtype.name in ("object", "category"):
        label_encoder = LabelEncoder()
        y_train_enc = label_encoder.fit_transform(y_train)
        y_test_enc = label_encoder.transform(y_test)
        encode_labels = True
    else:
        y_train_enc = y_train.values
        y_test_enc = y_test.values

    model = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])
    print("Training RandomForestClassifier (baseline)...")
    pipeline.fit(X_train, y_train_enc)
    preds = pipeline.predict(X_test)
    acc = accuracy_score(y_test_enc, preds)
    f1 = f1_score(y_test_enc, preds, average="weighted")
    print(f"Baseline classification: Accuracy = {acc:.4f}, F1-weighted = {f1:.4f}")
    print("Classification report:")
    print(classification_report(y_test_enc, preds))

# ---- feature importances ----
if hasattr(pipeline.named_steps["model"], "feature_importances_"):
    try:
        num_cols = numeric_features
        cat_ohe_names = []
        if categorical_features:
            # try to fetch onehot feature names safely
            try:
                ohe = pipeline.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"]
                # try get_feature_names_out (newer sklearn)
                try:
                    cat_ohe_names = ohe.get_feature_names_out(categorical_features).tolist()
                except Exception:
                    # fallback to get_feature_names (very old sklearn)
                    try:
                        cat_ohe_names = ohe.get_feature_names(categorical_features)
                        cat_ohe_names = list(cat_ohe_names)
                    except Exception:
                        # fallback: make placeholder names
                        cat_ohe_names = [f"{c}__ohe_{i}" for c in categorical_features for i in range(1)]
            except Exception:
                cat_ohe_names = []
        feature_names = num_cols + cat_ohe_names
        importances = pipeline.named_steps["model"].feature_importances_
        # handle mismatched lengths gracefully
        if len(importances) == len(feature_names):
            fi = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(30)
        else:
            fi = pd.Series(importances).sort_values(ascending=False).head(30)
        print("Top feature importances:")
        print(fi.to_string())

        if not args.no_plot:
            plt.figure(figsize=(10, 6))
            fi.plot(kind="bar")
            plt.title("Top feature importances")
            plt.tight_layout()
            plt.show()
    except Exception as e:
        print("Warning: could not compute feature importances:", e)

# ---- save pipeline ----
out_path = os.path.join(script_dir, "baseline_pipeline.joblib")
try:
    dump({"pipeline": pipeline, "label_encoder": label_encoder if encode_labels else None}, out_path)
    print(f"Saved pipeline to: {out_path}")
except Exception as e:
    print("Warning: could not save pipeline:", e)

print("Done ✅")
