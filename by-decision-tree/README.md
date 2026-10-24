# Student Performance Prediction using Decision Tree

This sub-project uses **Decision Tree** to predict whether a student is likely to **Pass or Fail** based on selected academic, social, and demographic information.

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
Decision Tree
     ├── Gini Criterion
     └── Entropy Criterion
     ↓
Model Evaluation
     ↓
Saved Model
     ↓
Pass / Fail Prediction
```

## Project Structure

```text
by-decision-tree/

├── models/
│   ├── spp_by_decisiontree_gini.pkl
│   └── spp_by_decisiontree_entropy.pkl
│
├── src/
│   ├── train_gini.py
│   ├── train_entropy.py
│   ├── evaluate_gini.py
│   ├── evaluate_entropy.py
│   └── predict.py
│
└── README.md
```

## Model Performance

### Gini Creterion

| Metric    |  Score |
| --------- | -----: |
| Accuracy  | 68.46% |
| Precision | 84.16% |
| Recall    | 77.27% |
| F1 Score  | 80.57% |

### Entropy Criterion

| Metric    |  Score |
| --------- | -----: |
| Accuracy  | 71.54% |
| Precision | 85.44% |
| Recall    | 80.00% |
| F1 Score  | 82.63% |


## Running the Sub-Project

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

### 4. Train Gini Model

```bash
python by-decision-tree/src/train_gini.py
```

### 5. Train Entropy Model

```bash
python by-decision-tree/src/train_entropy.py
```

### 6. Evaluate Gini Model 

```bash
python by-decision-tree/src/evaluate_gini.py
```

### 7. Evaluate Entropy Model
```bash
python by-decision-tree/src/evaluate_entropy.py
```

### 8. Predict Output

```bash
python by-decision-tree/src/predict.py
```

## Learning Goals

- Implement Decision Tree for classification.
- Understand Gini impurity and Entropy.
- Compare different Decision Tree splitting criteria.
- Build an end-to-end ML pipeline.
- Learn preprocessing and feature encoding.
- Evaluate models using classification metrics.
- Save and use trained ML models.