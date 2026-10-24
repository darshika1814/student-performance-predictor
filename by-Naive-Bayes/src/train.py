import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.dataloader import load_data
from src.preprocess import prepare_data
import joblib
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import GaussianNB
import time

df = load_data()
X_train, X_test, Y_train, Y_test, preprocessor = prepare_data(df)
MODEL_PATH = (PROJECT_ROOT/ "by-Naive-Bayes"/ "models"/ "spp_by_naivebayes.pkl")

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", GaussianNB())
])

start = time.perf_counter()
model.fit(X_train, Y_train)
print(f"Training time: {time.perf_counter() - start:.2f} seconds")

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
start = time.perf_counter()
joblib.dump(model, MODEL_PATH)
print(f"Saving time: {time.perf_counter() - start:.2f} seconds")

print("Naive Bayes model trained successfully!")
print(f"Model saved to: {MODEL_PATH}")