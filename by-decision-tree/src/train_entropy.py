import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

import joblib
from sklearn.pipeline import Pipeline
from src.dataloader import load_data
from src.preprocess import prepare_data
from sklearn.tree import DecisionTreeClassifier


model_path = "by-decision-tree/models/spp_by_decisiontree_entropy.pkl"

df = load_data()
X_train, X_test, Y_train, Y_test, preprocessor = prepare_data(df)
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(criterion="entropy", random_state=42))
])
model.fit(X_train, Y_train)
joblib.dump(model, model_path)

print(f"Model trained and successhully saved to: {model_path}")