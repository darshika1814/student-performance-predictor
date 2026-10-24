import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from src.dataloader import load_data
from src.preprocess import prepare_data


MODEL_PATHS = {
    "Logistic Regression": (
        "by-logistic-regression/models/student_performance_prediction.pkl"
    ),

    "SVM": "by-SVM/models/spp_by_SVM.pkl",

    "Decision Tree (Gini)": (
        "by-decision-tree/models/spp_by_decisiontree_gini.pkl"
    ),

    "Decision Tree (Entropy)": (
        "by-decision-tree/models/spp_by_decisiontree_entropy.pkl"
    ),

    "KNN": "by-KNN/models/spp_by_KNN.pkl",

    "Random Forest": (
        "by-Random-Forest/models/spp_by_randomforest.pkl"
    ),

    "Naive Bayes": (
        "by-Naive-Bayes/models/spp_by_naivebayes.pkl"
    ),
}

df = load_data()
_, X_test, _, y_test, _ = prepare_data(df)

results = []
confusion_matrices = {}

print("=" * 65)
print("       STUDENT PERFORMANCE MODEL COMPARISON")
print("=" * 65)

print(f"\nTest samples: {len(X_test)}")
print("Evaluating saved models on the same test samples...\n")


for model_name, relative_path in MODEL_PATHS.items():

    model_path = PROJECT_ROOT / relative_path

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found for {model_name}:\n"
            f"{model_path}\n"
            "Please correct the corresponding path in MODEL_PATHS."
        )

    model = joblib.load(model_path)

    y_pred = model.predict(X_test)

    results.append({
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Pass Precision": precision_score(
            y_test, y_pred, pos_label=1, zero_division=0
        ),
        "Pass Recall": recall_score(
            y_test, y_pred, pos_label=1, zero_division=0
        ),
        "Pass F1": f1_score(
            y_test, y_pred, pos_label=1, zero_division=0
        ),
        "Fail Precision": precision_score(
            y_test, y_pred, pos_label=0, zero_division=0
        ),
        "Fail Recall": recall_score(
            y_test, y_pred, pos_label=0, zero_division=0
        ),
        "Fail F1": f1_score(
            y_test, y_pred, pos_label=0, zero_division=0
        ),
    })

    confusion_matrices[model_name] = confusion_matrix(
        y_test, y_pred, labels=[0, 1]
    )


comparison = pd.DataFrame(results)
comparison = comparison.set_index("Model")

print("=" * 65)
print("                    COMPARISON TABLE")
print("=" * 65)

print(comparison.round(4).to_string())

print("\n\nMetrics expressed as percentages:")
print((comparison * 100).round(2).to_string())

print("\n\n" + "=" * 65)
print("                   CONFUSION MATRICES")
print("=" * 65)

print("Rows = Actual | Columns = Predicted")
print("Class order: Fail (0), Pass (1)\n")

for model_name, matrix in confusion_matrices.items():
    print(f"\n{model_name}")
    print(pd.DataFrame(
        matrix,
        index=["Actual Fail", "Actual Pass"],
        columns=["Predicted Fail", "Predicted Pass"],
    ).to_string())


print("\n\n" + "=" * 65)
print("                 BEST MODEL BY METRIC")
print("=" * 65)

for metric in comparison.columns:
    best_model = comparison[metric].idxmax()
    best_score = comparison.loc[best_model, metric]

    print(
        f"{metric}: {best_model} "
        f"({best_score * 100:.2f}%)"
    )


csv_path = RESULTS_DIR / "model_comparison.csv"
comparison.to_csv(csv_path)

print(f"\n\nComparison results saved to:\n{csv_path}")



report_path = RESULTS_DIR / "model_comparison.txt"
with open(report_path, "w", encoding="utf-8") as file:
    file.write("STUDENT PERFORMANCE MODEL COMPARISON\n")
    file.write("=" * 65 + "\n\n")

    file.write(f"Test samples: {len(X_test)}\n\n")

    file.write("COMPARISON TABLE\n")
    file.write("-" * 65 + "\n")
    file.write(comparison.round(4).to_string())
    file.write("\n\n")

    file.write("CONFUSION MATRICES\n")
    file.write("-" * 65 + "\n")
    file.write("Rows = Actual | Columns = Predicted\n")
    file.write("Class order: Fail (0), Pass (1)\n")

    for model_name, matrix in confusion_matrices.items():
        file.write(f"\n\n{model_name}:\n")
        file.write(
            pd.DataFrame(
                matrix,
                index=["Actual Fail", "Actual Pass"],
                columns=["Predicted Fail", "Predicted Pass"],
            ).to_string()
        )
        file.write("\n")

    file.write("\n\nBEST MODEL BY METRIC\n")
    file.write("-" * 65 + "\n")

    for metric in comparison.columns:
        best_model = comparison[metric].idxmax()
        best_score = comparison.loc[best_model, metric]
        file.write(
            f"{metric}: {best_model} ({best_score * 100:.2f}%)\n"
        )

print(f"Text report saved to:\n{report_path}")
