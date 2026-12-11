
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
OUTPUT_DIR = ROOT / "results"

OUTPUT_DIR.mkdir(exist_ok=True)

# Load model comparison results
comparison = pd.read_csv(
    MODEL_DIR / "model_comparison.csv"
)

# Graph 1: Model comparison
plt.figure(figsize=(12, 6))

x = range(len(comparison))
width = 0.35

plt.bar(
    [i - width / 2 for i in x],
    comparison["CV F1 Score"] * 100,
    width,
    label="Cross-validation F1"
)

plt.bar(
    [i + width / 2 for i in x],
    comparison["Test Accuracy"] * 100,
    width,
    label="Test Accuracy"
)

plt.xticks(
    list(x),
    comparison["Model"],
    rotation=20
)

plt.ylabel("Score (%)")
plt.title("AgriSmart AI - Model Performance Comparison")
plt.ylim(90, 101)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "model_comparison.png",
    dpi=300
)

plt.close()

# Graph 2: Confusion matrix
matrix = pd.read_csv(
    MODEL_DIR / "best_model_confusion_matrix.csv",
    index_col=0
)

plt.figure(figsize=(14, 12))

plt.imshow(
    matrix.values,
    interpolation="nearest",
    aspect="auto"
)

plt.colorbar(label="Number of predictions")

plt.xticks(
    range(len(matrix.columns)),
    matrix.columns,
    rotation=90
)

plt.yticks(
    range(len(matrix.index)),
    matrix.index
)

plt.xlabel("Predicted Crop")
plt.ylabel("Actual Crop")
plt.title("Random Forest - Confusion Matrix")

# Display cell values
for i in range(len(matrix.index)):
    for j in range(len(matrix.columns)):
        value = matrix.iloc[i, j]

        if value > 0:
            plt.text(
                j, i, str(value),
                ha="center",
                va="center",
                fontsize=7
            )

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close()

print("\nVisual reports generated successfully!")
print("Check the results folder:")
print(OUTPUT_DIR)

