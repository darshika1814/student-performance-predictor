# Student Performance Prediction using SVM

This sub-project uses **Support Vector Machine (SVM)** to predict whether a student is likely to **Pass or Fail** based on selected academic, social, and demographic information.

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
SVM (RBF Kernel)
     ↓
Model Evaluation
     ↓
Saved Model
     ↓
Pass / Fail Prediction
```

## Project Structure

```text
by-SVM/

├── models/
│   └── spp_by_SVM.pkl
│
├── src/
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
└── README.md
```

## Model Performance 

| Metric    |  Score |
| --------- | -----: |
| Accuracy  | 82.31% |
| Precision | 85.37% |
| Recall    | 95.45% |
| F1 Score  | 90.13% |


## Running The Sub-Project

### 1. Install Dependencies from Parent Folder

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

### 4. Train Model

```bash
python by-SVM/src/train.py
```

### 5. Evaluate Model 

```bash
python by-SVM/src/evaluate.py
```

### 6. Predict Output

```bash
python by-SVM/src/predict.py
```

## Learning Goals

- Implement SVM for classification.
- Understand the RBF kernel.
- Build an end-to-end ML pipeline.
- Learn preprocessing and feature encoding.
- Evaluate models using classification metrics.
- Save and use trained ML models.