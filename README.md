# Student Performance Predictor

A machine learning project that predicts whether a student is likely to **Pass or Fail** based on selected academic, social, and demographic attributes. This project implements and compares multiple classification algorithms to understand their performance and differences.

## Dataset

The project uses the [Student Performance Dataset](https://archive.ics.uci.edu/dataset/320/student%2Bperformance) from the UCI Machine Learning Repository, specifically `student-por.csv`.

- **Records:** 649 students
- **Target:** Pass (`G3 >= 10`) or Fail (`G3 < 10`)
- **Features:** 12 selected attributes
- **Train-test split:** 80% training and 20% testing
- **Random state:** 42

The final grade `G3` is converted into a binary target. The earlier grades `G1` and `G2` are excluded to avoid target leakage.

## Models Implemented

The project compares the following seven model configurations:

1. Logistic Regression
2. Support Vector Machine (SVM) with RBF kernel
3. Decision Tree using Gini criterion
4. Decision Tree using Entropy criterion
5. K-Nearest Neighbors (KNN) with `K = 5`
6. Random Forest with 100 trees
7. Gaussian Naive Bayes

Each model has its own sub-project containing training, evaluation, prediction scripts, and saved model files.

## Shared ML Pipeline

The common data-loading and preprocessing modules are located in the root `src/` directory.

```text
Dataset
   ↓
Data Loading
   ↓
Feature Selection and Target Creation
   ↓
Train-Test Split
   ↓
Missing Value Handling
   ↓
Feature Scaling and Encoding
   ↓
Model Training
   ↓
Evaluation and Comparison
```

Numerical features are imputed using the median and standardized using `StandardScaler`. Categorical features are imputed using the most frequent value and encoded using `OneHotEncoder`.

The same selected features and train-test split are used across the model implementations to support a consistent comparison.

## Project Structure

```text
Student-performance-predictor/
├── by-logistic-regression/
├── by-SVM/
├── by-decision-tree/
├── by-KNN/
├── by-Random-Forest/
├── by-Naive-Bayes/
├── data/
│   └── student-por.csv
├── src/
│   ├── dataloader.py
│   ├── preprocess.py
│   ├── compare_models.py
│   └── plot_comparison.py
├── results/
│   ├── model_comparison.csv
│   ├── model_comparison.txt
│   ├── model_comparison_metrics.png
│   └── model_class_recall.png
├── requirements.txt
└── README.md
```

Each model sub-project contains its own `src/` directory, saved model files, and README.

## Model Performance

The following results were obtained from the shared test set of 130 samples.

| Model | Accuracy | Pass F1 | Fail F1 |
|---|---:|---:|---:|
| Logistic Regression | 70.77% | 81.55% | 29.63% |
| SVM | 82.31% | 90.13% | 14.81% |
| Decision Tree (Gini) | 68.46% | 80.57% | 16.33% |
| Decision Tree (Entropy) | 71.54% | 82.63% | 21.28% |
| KNN | **83.85%** | **90.99%** | 22.22% |
| Random Forest | 81.54% | 89.47% | 25.00% |
| Naive Bayes | 73.85% | 84.40% | 19.05% |

### Key Observations

- **KNN** achieved the highest accuracy at 83.85% and the highest Pass F1-score.
- **SVM** achieved 82.31% accuracy and a Pass recall of 95.45%.
- **Logistic Regression** achieved the highest Fail recall at 40%, although its overall accuracy was lower.
- **Decision Tree with Entropy** performed better than the Gini version on accuracy and both classes' recall.
- All models struggled to identify Fail students reliably.

The dataset is imbalanced, with more Pass than Fail students. Therefore, accuracy alone is insufficient for evaluating these models. Fail-class precision, recall, F1-score, and confusion matrices provide additional insight.

*These results describe the current implementations and test split; they do not establish which algorithm will perform best on other datasets.*


## Results and Visualizations

### Model Performance Comparison

The chart below compares the accuracy and F1-scores of all seven model configurations.

![Model Comparison Metrics](results/model_comparison_metrics.png)

### Class-wise Recall Comparison

This chart compares how effectively each model identifies Pass and Fail students. The low Fail recall highlights the challenge of predicting the minority class.

![Class-wise Recall Comparison](results/model_class_recall.png)

### Detailed Results

- [Model comparison CSV](results/model_comparison.csv)
- [Model comparison report](results/model_comparison.txt)


## Running the Project

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

Ensure `student-por.csv` is placed in the `data/` directory.

### 2. Train a model

For example, to train Logistic Regression:

```bash
python by-logistic-regression/src/train.py
```

Replace the model directory and script with the corresponding training script for another algorithm. Decision Tree has separate scripts for Gini and Entropy.

### 3. Evaluate a model

```bash
python by-logistic-regression/src/evaluate.py
```

Use the relevant evaluation script for another model.

### 4. Compare all models

After training all models and ensuring their saved model paths are correct, run:

```bash
python src/compare_models.py
```

### 5. Generate comparison charts

```bash
python src/plot_comparison.py
```

The comparison report, CSV, and charts are saved in the `results/` directory.

## Learning Objectives

- Implement different classification algorithms using scikit-learn.
- Understand data preprocessing, feature scaling, and categorical encoding.
- Learn the assumptions and characteristics of different ML algorithms.
- Evaluate models using accuracy, precision, recall, F1-score, and confusion matrices.
- Understand class imbalance and its impact on model evaluation.
- Compare algorithms and interpret their strengths and limitations.


