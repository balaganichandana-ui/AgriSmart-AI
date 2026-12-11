
"""
AgriSmart AI - Machine Learning Model Comparison
Run: python compare_models.py
"""

from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "dataset" / "Crop_recommendation.csv"
MODEL_DIR = ROOT / "model"
MODEL_DIR.mkdir(exist_ok=True)

FEATURES = [
    "N", "P", "K", "temperature",
    "humidity", "ph", "rainfall"
]

TARGET = "label"


def main():

    print("\nLoading crop dataset...")

    data = pd.read_csv(DATA_PATH)

    if data[FEATURES + [TARGET]].isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    X = data[FEATURES]
    y = data[TARGET].str.strip().str.lower()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Define algorithms

    models = {

        "Decision Tree": Pipeline([
            ("classifier", DecisionTreeClassifier(
                random_state=42
            ))
        ]),

        "Random Forest": Pipeline([
            ("classifier", RandomForestClassifier(
                n_estimators=300,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1
            ))
        ]),

        "Extra Trees": Pipeline([
            ("classifier", ExtraTreesClassifier(
                n_estimators=300,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1
            ))
        ]),

        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier(
                n_neighbors=5
            ))
        ]),

        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                kernel="rbf",
                class_weight="balanced"
            ))
        ]),

        "Gradient Boosting": Pipeline([
            ("classifier", GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                random_state=42
            ))
        ])
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    results = []
    trained_models = {}

    print("\nStarting model comparison...\n")

    for name, model in models.items():

        print(f"Training and evaluating: {name}")

        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "accuracy": "accuracy",
                "f1_weighted": "f1_weighted"
            },
            n_jobs=1
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        result = {
            "Model": name,
            "CV Accuracy": scores["test_accuracy"].mean(),
            "CV F1 Score": scores["test_f1_weighted"].mean(),
            "Test Accuracy": accuracy_score(
                y_test, predictions
            ),
            "Test Precision": precision_score(
                y_test, predictions,
                average="weighted", zero_division=0
            ),
            "Test Recall": recall_score(
                y_test, predictions,
                average="weighted", zero_division=0
            ),
            "Test F1 Score": f1_score(
                y_test, predictions,
                average="weighted", zero_division=0
            )
        }

        results.append(result)
        trained_models[name] = model

        print(
            f"CV F1 Score: {result['CV F1 Score']:.4f}"
        )
        print(
            f"Test Accuracy: {result['Test Accuracy']:.4f}\n"
        )

    # Save comparison results

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="CV F1 Score",
        ascending=False
    )

    results_df.to_csv(
        MODEL_DIR / "model_comparison.csv",
        index=False
    )

    # Select best model using cross-validation F1

    best_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_name]

    print("\n===================================")
    print("BEST MODEL:", best_name)
    print("===================================")

    predictions = best_model.predict(X_test)

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    labels = sorted(y.unique())

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    # Save best comparison model separately

    joblib.dump(
        best_model,
        MODEL_DIR / "best_comparison_model.joblib"
    )

    # Save evaluation results

    evaluation = {
        "best_model": best_name,
        "test_accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "test_precision": float(
            precision_score(
                y_test, predictions,
                average="weighted", zero_division=0
            )
        ),
        "test_recall": float(
            recall_score(
                y_test, predictions,
                average="weighted", zero_division=0
            )
        ),
        "test_f1_score": float(
            f1_score(
                y_test, predictions,
                average="weighted", zero_division=0
            )
        ),
        "classification_report": report,
        "class_labels": labels,
        "train_samples": len(y_train),
        "test_samples": len(y_test)
    }

    with open(
        MODEL_DIR / "best_model_evaluation.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(evaluation, file, indent=2)

    pd.DataFrame(
        matrix,
        index=labels,
        columns=labels
    ).to_csv(
        MODEL_DIR / "best_model_confusion_matrix.csv"
    )

    print("\nMODEL COMPARISON RESULTS")
    print(results_df.to_string(index=False))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    print("\nAll evaluation files saved in model/")

    print("\nOriginal crop_pipeline.joblib was not modified.")


if __name__ == "__main__":
    main()
