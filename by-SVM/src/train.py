import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.dataloader import load_data
from src.preprocess import prepare_data
import joblib
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

model_path = "by-SVM/models/spp_by_SVM.pkl"
df = load_data()
X_train, X_test, Y_train, Y_test, preprocessor = prepare_data(df)
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", SVC(kernel="rbf", C = 1.0, gamma = "scale"))
])
model.fit(X_train, Y_train)

joblib.dump(model, model_path)
print(f"Model trained and saved to: {model_path}")