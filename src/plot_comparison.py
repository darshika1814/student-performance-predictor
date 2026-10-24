from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
CSV_PATH = RESULTS_DIR / "model_comparison.csv"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"Comparison file not found: {CSV_PATH}\n"
        "Run src/compare_models.py first."
    )

df = pd.read_csv(CSV_PATH, index_col="Model")

overall_metrics = ["Accuracy", "Pass F1", "Fail F1",]
recall_metrics = ["Pass Recall", "Fail Recall",]

ax = (
    df[overall_metrics]
    .mul(100)
    .plot(kind="bar", figsize=(12, 6))
)

ax.set_title("Student Performance Models - Overall Metrics")
ax.set_xlabel("Model")
ax.set_ylabel("Score (%)")
ax.set_ylim(0, 100)
ax.legend(title="Metric")
ax.tick_params(axis="x", labelrotation=35)
ax.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

chart_path = RESULTS_DIR / "model_comparison_metrics.png"
plt.savefig(chart_path, dpi=300, bbox_inches="tight")
plt.show()

print(f"Overall metrics chart saved to: {chart_path}")


ax = (
    df[recall_metrics]
    .mul(100)
    .plot(kind="bar", figsize=(12, 6))
)

ax.set_title("Student Performance Models - Class-wise Recall")
ax.set_xlabel("Model")
ax.set_ylabel("Recall (%)")
ax.set_ylim(0, 100)
ax.legend(title="Class")
ax.tick_params(axis="x", labelrotation=35)
ax.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

chart_path = RESULTS_DIR / "model_class_recall.png"
plt.savefig(chart_path, dpi=300, bbox_inches="tight")
plt.show()

print(f"Class-wise recall chart saved to: {chart_path}")
