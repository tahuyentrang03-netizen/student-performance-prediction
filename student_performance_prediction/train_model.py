"""Train and evaluate the student performance classification model."""
from pathlib import Path
import json
import os

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "student_performance.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "student_performance_model.joblib"
METRICS_PATH = MODEL_DIR / "training_metrics.json"
FEATURES = ["study_hours", "attendance_percentage", "previous_exam_marks", "assignment_completion"]
TARGET = "performance_category"


def train_model():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)
    required = FEATURES + [TARGET]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

    data = data[required].copy()
    for column in FEATURES:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data[TARGET] = data[TARGET].astype("string").str.strip().str.title()
    data = data.dropna(subset=required)
    data = data[data[TARGET].isin(["Good", "Average", "Poor"])]
    if data.empty or data[TARGET].nunique() < 2:
        raise ValueError("The dataset must contain at least two valid performance categories.")

    X = data[FEATURES]
    y = data[TARGET]
    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    model_type = os.getenv("MODEL_TYPE", "decision_tree").lower()
    if model_type == "knn":
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier(n_neighbors=min(5, len(X_train))))
        ])
    elif model_type == "decision_tree":
        model = DecisionTreeClassifier(max_depth=5, random_state=42, class_weight="balanced")
    else:
        raise ValueError("MODEL_TYPE must be 'decision_tree' or 'knn'.")

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    labels = sorted(y.unique().tolist())
    metrics = {
        "model_type": model_type,
        "rows_used": int(len(data)),
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "labels": labels,
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=labels).tolist(),
        "classification_report": classification_report(y_test, predictions, labels=labels, zero_division=0, output_dict=True),
    }

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "labels": labels}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Model type: {model_type}")
    print(f"Test accuracy: {metrics['accuracy']:.2%}")
    print("Confusion matrix (label order: " + ", ".join(labels) + "):")
    print(metrics["confusion_matrix"])
    return metrics


if __name__ == "__main__":
    train_model()
