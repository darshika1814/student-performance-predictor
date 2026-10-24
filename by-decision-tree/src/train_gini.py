import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

import joblib
from sklearn.pipeline import Pipeline
from src.dataloader import load_data
from src.preprocess import prepare_data
from sklearn.tree import DecisionTreeClassifier


model_path = "by-decision-tree/models/spp_by_decisiontree_gini.pkl"

df = load_data()
X_train, X_test, Y_train, Y_test, preprocessor = prepare_data(df)
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(random_state=42))  # Default criterion is gini
])
model.fit(X_train, Y_train)
joblib.dump(model, model_path)

print(f"Model trained and successhully saved to: {model_path}")