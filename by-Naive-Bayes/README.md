# Student Performance Prediction using Naive Bayes

This sub-project uses **Gaussian Naive Bayes** to predict whether a student is likely to **Pass or Fail** based on selected academic, social, and demographic information.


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
Gaussian Naive Bayes
     ↓
Model Evaluation
     ↓
Saved Model
     ↓
Pass / Fail Prediction
```

## Project Structure

```text
by-naive-bayes/
├── models/
│   └── spp_by_naivebayes.pkl
└── src/
    ├── train.py
    ├── evaluate.py
    └── predict.py
```

## Model Configuration

The project uses `GaussianNB()` from `sklearn.naive_bayes`.

Gaussian Naive Bayes assumes that features follow a Gaussian distribution within each class and that features are conditionally independent given the class.

## Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 73.85% |
| Precision | 85.19% |
| Recall | 83.64% |
| F1-score | 84.40% |

The model correctly classified 4 out of 20 Fail students and 92 out of 110 Pass students.

## Running the Project

Run these commands from the project root:

```bash
python by-naive-bayes/src/train.py
python by-naive-bayes/src/evaluate.py
python by-naive-bayes/src/predict.py
```

## Learning Goals

- Understand Bayes' theorem and conditional probability.
- Learn the Naive Bayes independence assumption.
- Implement Gaussian Naive Bayes using scikit-learn.
- Evaluate classification performance using multiple metrics.
- Compare Naive Bayes with other classification algorithms.
