import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

import joblib
from sklearn.linear_model import LogisticRegression
from src.dataloader import load_data
from src.preprocess import prepare_data
from sklearn.pipeline import Pipeline

df=load_data()
X_train, X_test, y_train, y_test, preprocessor = prepare_data(df)

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000, random_state=42))
])
model.fit(X_train, y_train)

MODEL_PATH = "by-logistic-regression/models/student_performance_prediction.pkl"

joblib.dump(model, MODEL_PATH)

print(f"Model trained and saved to: {MODEL_PATH}")