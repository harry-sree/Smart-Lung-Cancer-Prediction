"""Validation and isolated model training for user-uploaded lung-cancer datasets."""
import json
import os

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from xgboost import XGBClassifier

FEATURES = [
    "GENDER", "AGE", "SMOKING", "YELLOW_FINGERS", "ANXIETY",
    "PEER_PRESSURE", "CHRONIC_DISEASE", "FATIGUE", "ALLERGY",
    "WHEEZING", "ALCOHOL_CONSUMING", "COUGHING",
    "SHORTNESS_OF_BREATH", "SWALLOWING_DIFFICULTY", "CHEST_PAIN",
]
TARGET = "LUNG_CANCER"
BINARY_FEATURES = FEATURES[2:]


def read_and_validate_dataset(file_path):
    """Read CSV/XLSX, normalize headers and validate the project's schema."""
    extension = os.path.splitext(file_path)[1].lower()
    if extension == ".csv":
        df = pd.read_csv(file_path)
    elif extension in {".xlsx", ".xls"}:
        df = pd.read_excel(file_path)
    else:
        raise ValueError("Only CSV, XLSX and XLS files are supported.")

    if df.empty:
        raise ValueError("The uploaded dataset is empty.")

    df.columns = (
        df.columns.astype(str).str.strip()
        .str.replace(r"\s+", "_", regex=True).str.upper()
    )
    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate column names after cleanup: {duplicates}")

    required = FEATURES + [TARGET]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    # Ignore unrelated columns so every uploaded dataset uses the same model schema.
    df = df[required].copy()
    original_rows = len(df)
    df = df.drop_duplicates().reset_index(drop=True)

    df["GENDER"] = df["GENDER"].astype(str).str.strip().str.upper()
    df["GENDER"] = df["GENDER"].replace({"MALE": "M", "FEMALE": "F"})
    if not set(df["GENDER"].dropna().unique()).issubset({"M", "F"}):
        raise ValueError("GENDER must contain M/F or Male/Female values.")

    df["AGE"] = pd.to_numeric(df["AGE"], errors="coerce")
    if df["AGE"].isna().any() or not df["AGE"].between(1, 110).all():
        raise ValueError("AGE must contain numeric values from 1 to 110.")

    for column in BINARY_FEATURES:
        raw = df[column].astype(str).str.strip().str.upper()
        text_map = {"NO": 1, "N": 1, "FALSE": 1, "YES": 2, "Y": 2, "TRUE": 2}
        if raw.isin(text_map).all():
            df[column] = raw.map(text_map)
            continue

        numeric = pd.to_numeric(df[column], errors="coerce")
        unique = set(numeric.dropna().unique().tolist())
        if unique.issubset({0, 1}):
            numeric = numeric.map({0: 1, 1: 2})
        elif unique.issubset({1, 2}):
            pass
        else:
            raise ValueError(
                f"{column} must use 1/2, 0/1, or Yes/No values."
            )
        df[column] = numeric

    target_values = df[TARGET].astype(str).str.strip().str.upper()
    target_map = {"YES": "YES", "Y": "YES", "1": "YES", "1.0": "YES",
                  "NO": "NO", "N": "NO", "0": "NO", "0.0": "NO"}
    df[TARGET] = target_values.map(target_map)

    if df.isna().any().any():
        bad = df.columns[df.isna().any()].tolist()
        raise ValueError("Missing or invalid values found in: " + ", ".join(bad))

    if set(df[TARGET].unique()) != {"YES", "NO"}:
        raise ValueError("LUNG_CANCER must contain both YES and NO records.")

    counts = df[TARGET].value_counts()
    if len(df) < 20 or int(counts.min()) < 5:
        raise ValueError(
            "Please upload at least 20 records, with at least 5 YES and 5 NO records, for model training."
        )

    df["AGE"] = df["AGE"].astype(float)
    for column in BINARY_FEATURES:
        df[column] = df[column].astype(int)

    return df, original_rows


def train_uploaded_dataset(file_path, artifacts_dir):
    """Train models into a dataset-specific folder; never overwrites default artifacts."""
    df, original_rows = read_and_validate_dataset(file_path)
    os.makedirs(artifacts_dir, exist_ok=True)

    X = df[FEATURES].copy()
    y = (df[TARGET] == "YES").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    min_train_class = int(y_train.value_counts().min())
    cv_splits = min(5, min_train_class)
    if cv_splits < 2:
        raise ValueError("Not enough records in each class for cross-validation.")

    preprocessor = ColumnTransformer(
        transformers=[
            ("gender", OneHotEncoder(handle_unknown="ignore"), ["GENDER"]),
            ("numeric", MinMaxScaler(), ["AGE"] + BINARY_FEATURES),
        ]
    )

    xgb = XGBClassifier(
        n_estimators=120, max_depth=3, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
        random_state=42, n_jobs=1,
    )
    knn_neighbors = min(5, len(X_train))

    algorithms = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, class_weight="balanced", random_state=42, n_jobs=1
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=knn_neighbors),
        "Gaussian Naive Bayes": GaussianNB(),
        "Bernoulli Naive Bayes": BernoulliNB(binarize=0.5),
        "XGBoost": xgb,
    }

    trained_models, model_results, confusion_matrices = {}, {}, {}
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)

    for name, algorithm in algorithms.items():
        pipeline = Pipeline([
            ("preprocessing", preprocessor),
            ("classifier", algorithm),
        ])
        cv_scores = cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        model_results[name] = {
            "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
            "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
            "cv_roc_auc_mean": round(float(cv_scores.mean()), 4),
            "cv_roc_auc_std": round(float(cv_scores.std()), 4),
        }
        confusion_matrices[name] = confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).tolist()
        trained_models[name] = pipeline

    best_model = max(model_results, key=lambda name: model_results[name]["cv_roc_auc_mean"])
    results = {
        "best_model": best_model,
        "results": model_results,
        "confusion_matrices": confusion_matrices,
        "dataset": {
            "original_records": int(original_rows),
            "clean_records": int(len(df)),
            "duplicates_removed": int(original_rows - len(df)),
            "features": int(X.shape[1]),
            "yes_count": int((y == 1).sum()),
            "no_count": int((y == 0).sum()),
            "training_records": int(len(X_train)),
            "testing_records": int(len(X_test)),
        },
    }

    joblib.dump(trained_models, os.path.join(artifacts_dir, "models.joblib"))
    joblib.dump(FEATURES, os.path.join(artifacts_dir, "feature_columns.joblib"))
    with open(os.path.join(artifacts_dir, "results.json"), "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=4)
    return results
