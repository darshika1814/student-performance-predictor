import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.dataloader import load_data
from src.preprocess import prepare_data
import joblib
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier

df = load_data()
X_train, X_test, Y_train, Y_test, preprocessor = prepare_data(df)
MODEL_PATH = (PROJECT_ROOT/ "by-KNN"/ "models"/ "spp_by_KNN.pkl")

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", KNeighborsClassifier(n_neighbors=5))
])
model.fit(X_train, Y_train)

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_PATH)

print(f"Model trained and successfully saved to: {MODEL_PATH}")
