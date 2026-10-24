# Student Performance Prediction using Random Forest

This sub-project uses **Random Forest** to predict whether a student is likely to **Pass or Fail** based on selected academic, social, and demographic information.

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
Random Forest
     ↓
Model Evaluation
     ↓
Saved Model
     ↓
Pass / Fail Prediction
```

## Project Structure

```text
by-Random-Forest/

├── models/
│   └── spp_by_randomforest.pkl
│
├── src/
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
└── README.md
```

## Model Configuration

The Random Forest model uses:
- n_estimators = 100
- random_state = 42

## Model Performance

| Metric    |  Score |
| --------- | -----: |
| Accuracy  | 81.54% |
| Precision | 86.44% |
| Recall    | 92.73% |
| F1 Score  | 89.47% |


## Running The Sub-Project

### 1. Install the Dependencies from Parent Folder

``` bash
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

### 4. Train Model

```bash
python by-Random-Forest/src/train.py
```

### 5. Evaluate Model 

```bash
python by-Random-Forest/src/evaluate.py
```

### 6. Predict Output

```bash
python by-Random-Forest/src/predict.py
```

## Learning Goals

- Implement Random Forest for classification.
- Understand ensemble learning.
- Build an end-to-end ML pipeline.
- Learn preprocessing and feature encoding.
- Evaluate models using classification metrics.
- Save and use trained ML models.