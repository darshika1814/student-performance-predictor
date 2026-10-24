import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.dataloader import load_data
from src.preprocess import prepare_data
import joblib
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

df = load_data()
X_train, X_test, Y_train, Y_test, preprocessor = prepare_data(df)
MODEL_PATH = (PROJECT_ROOT/ "by-Random-Forest"/ "models"/ "spp_by_randomforest.pkl")

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(n_estimators=100, random_state=42))
])
model.fit(X_train, Y_train)

joblib.dump(model, MODEL_PATH)
print(f"Successfully trained the Model and saved to: {MODEL_PATH}")
