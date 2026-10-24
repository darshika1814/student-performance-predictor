# Student Performance Prediction using KNN

This sub-project uses **K-Nearest Neighbors (KNN)** to predict whether a student is likely to **Pass or Fail** based on selected academic, social, and demographic information.

## Dataset

The project uses the **UCI Student Performance Dataset** (`student-por.csv`).

The target variable is derived from the final grade `G3`:

- `G3 >= 10` → **Pass**
- `G3 < 10` → **Fail**

`G1` and `G2` are excluded to avoid data leakage.

## ML Pipeline

```text
Raw Dataset
     ↓
Data Loading
     ↓
Train-Test Split
     ↓
Preprocessing
     ↓
K-Nearest Neighbors (K=5)
     ↓
Model Evaluation
     ↓
Saved Model
     ↓
Pass / Fail Prediction
```

## Project Structure

```text
by-KNN/

├── models/
│   └── spp_by_KNN.pkl
│
├── src/
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
└── README.md
```

## Model Configuration

The KNN model was experimented with different values of `K`, including `K=3`, `K=5`, `K=7`, and `K=9`.

The final model uses:

- `K = 5`
- Distance metric: Euclidean distance
- Weighting: Uniform

## Model Performance

| Metric    |  Score |
| --------- | -----: |
| Accuracy  | 83.85% |
| Precision | 86.18% |
| Recall    | 96.36% |
| F1 Score  | 90.99% |


## Running the Sub-Project

### 1. Install Dependencies from parent folder

```bash
pip install -r requirements.txt
```

### 2. Load Data

```bash
python src/dataloader.py
```

### 3. Preprocess Data

```bash
python src/preprocess.py
```

### 4. Train the Model

```bash
python by-KNN/src/train.py
```

### 5. Evaluate the Model 

```bash
python by-KNN/src/evaluate.py
```

### 6. Predict Output

```bash
python by-KNN/src/predict.py
```

## Learning Goals

- Implement KNN for classification.
- Understand how KNN uses neighboring data points for prediction.
- Learn the importance of feature scaling for distance-based models.
- Build an end-to-end ML pipeline.
- Learn preprocessing and feature encoding.
- Evaluate models using classification metrics.
- Save and use trained ML models.
