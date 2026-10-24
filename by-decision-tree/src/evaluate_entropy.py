import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from src.dataloader import load_data
from src.preprocess import prepare_data
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

model_path = "by-decision-tree/models/spp_by_decisiontree_entropy.pkl"
df = load_data()
X_train, X_test, Y_train, Y_test, preprocessor = prepare_data(df)

model = joblib.load(model_path)
y_predict = model.predict(X_test)

accuracy = accuracy_score(Y_test, y_predict)
precision = precision_score(Y_test, y_predict)
recall = recall_score(Y_test, y_predict)
f1 = f1_score(Y_test, y_predict)

print("===== Model Evaluation =====")

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")

print()
print("==== Classification Report ====")
print(classification_report(Y_test, y_predict, target_names=["Fail", "Pass"]))

cm = confusion_matrix(Y_test, y_predict)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Fail", "Pass"],
    yticklabels=["Fail", "Pass"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Student Performance Prediction By Decision Tree (Entropy criteria)- Confusion Matrix")

plt.tight_layout()
plt.show()