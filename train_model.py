"""
Train and evaluate the AgriSmart AI crop classifier.
Run: python train_model.py
"""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "dataset" / "Crop_recommendation.csv"
MODEL_DIR = ROOT / "model"
MODEL_DIR.mkdir(exist_ok=True)

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"

def main():
    data = pd.read_csv(DATA_PATH)
    if data[FEATURES + [TARGET]].isnull().any().any():
        raise ValueError("Dataset contains missing values. Clean them before training.")

    X = data[FEATURES]
    y = data[TARGET].str.strip().str.lower()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Random Forest does not require feature scaling.
    pipeline = Pipeline([
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        ))
    ])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_test, predictions, labels=sorted(y.unique()))

    joblib.dump(pipeline, MODEL_DIR / "crop_pipeline.joblib")
    with open(MODEL_DIR / "evaluation.json", "w", encoding="utf-8") as f:
        json.dump({
            "accuracy": accuracy,
            "classification_report": report,
            "class_labels": sorted(y.unique()),
            "test_samples": int(len(y_test)),
            "train_samples": int(len(y_train))
        }, f, indent=2)
    pd.DataFrame(matrix, index=sorted(y.unique()), columns=sorted(y.unique())).to_csv(
        MODEL_DIR / "confusion_matrix.csv"
    )

    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Training samples: {len(y_train)} | Test samples: {len(y_test)}")
    print("Saved model and evaluation files in model/")

if __name__ == "__main__":
    main()
