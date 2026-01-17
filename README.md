# Gradient Boosting – Classification & Regression

## Overview

This repository contains Jupyter Notebooks that demonstrate **Gradient Boosting** techniques for both **classification** and **regression** tasks. Gradient Boosting is an ensemble learning method that builds models sequentially, where each new model attempts to correct the errors made by the previous ones.

---

## Table of Contents

1. Installation  
2. Project Structure  
3. Gradient Boosting Classification  
4. Gradient Boosting Regression  
5. Model Evaluation  

---

## Installation

Install the required Python libraries:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

---

## Project Structure

- `GradientBoost_Classification_Implementation.ipynb` – Gradient Boosting applied to a classification problem  
- `Gradientboost_Regression_Implementation.ipynb` – Gradient Boosting applied to a regression problem  

---

## Gradient Boosting Classification

### `GradientBoost_Classification_Implementation.ipynb`

This notebook demonstrates **Gradient Boosting Classifier**, where models are built sequentially to improve classification performance.

Key points:
- Each new tree focuses on correcting previous errors
- Uses loss functions to guide learning
- Performs well on complex, non-linear datasets

Basic commands used:
```python
from sklearn.ensemble import GradientBoostingClassifier

gb_clf = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1)
gb_clf.fit(X_train, y_train)
y_pred = gb_clf.predict(X_test)
```

---

## Gradient Boosting Regression

### `Gradientboost_Regression_Implementation.ipynb`

This notebook applies **Gradient Boosting Regressor** for predicting continuous target values.

Key points:
- Models residual errors at each stage
- Captures complex non-linear relationships
- Sensitive to hyperparameters like learning rate and number of estimators

Basic commands used:
```python
from sklearn.ensemble import GradientBoostingRegressor

gb_reg = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1)
gb_reg.fit(X_train, y_train)
y_pred = gb_reg.predict(X_test)
```

---

## Model Evaluation

### Classification Metrics
```python
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
```

- Accuracy
- Confusion Matrix
- Precision, Recall, F1-score

### Regression Metrics
```python
from sklearn.metrics import mean_squared_error, r2_score
```

- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

---


## Author

**Manasa Vijayendra Gokak**  
Graduate Student – Data Science  
DePaul University
