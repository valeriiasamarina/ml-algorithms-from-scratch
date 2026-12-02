# ML Algorithms from Scratch

Classical machine learning algorithms implemented from scratch in Python and NumPy, one notebook per algorithm. Each notebook builds the model step by step, explains the math behind it, trains it on a synthetic dataset and evaluates the result. Where it makes sense, the custom model is compared with its scikit-learn counterpart.

The goal of this repository is to understand how these algorithms actually work inside, not to compete with optimized libraries.

## Contents

| Algorithm | Task | Core idea | Data | Result |
|---|---|---|---|---|
| [Linear Regression](linear-regression/linear-regression.ipynb) | Regression | Ordinary Least Squares via the Normal Equation | `make_regression`, 1000 × 6 | R² 0.931 train / 0.919 test, identical to scikit-learn |
| [Logistic Regression](logistic-regression/logistic-regression.ipynb) | Binary classification | Gradient descent on log loss | `make_classification`, 1000 × 2 | Test accuracy 0.97, F1 0.969 |
| [Decision Tree](decision-tree/decision-tree.ipynb) | Binary classification | CART: greedy recursive splits by Gini impurity | `make_classification`, 1000 × 2 | Accuracy 0.975 train / 0.95 test |
| [Random Forest](random-forest/random-forest.ipynb) | Binary classification | Bagging + random feature subsets + majority vote | `make_classification`, 1000 × 2 | Test accuracy 0.955 |
| [Gradient Boosting](gradient-boosting/gradient-boosting.ipynb) | Regression | Shallow trees fitted sequentially to residuals | `make_regression`, 500 × 100 | R² 0.93 on test |

All datasets are synthetic and use an 80/20 train/test split.

## What is implemented

### Linear Regression
- `MyLinearRegression` with `fit`, `predict` and `score` (R²).
- Weights are found with the Normal Equation, β = (XᵀX)⁻¹Xᵀy. The feature matrix is augmented with a column of ones for the intercept, and the Moore-Penrose pseudo-inverse is used for numerical stability.
- The coefficients, intercept and R² match `sklearn.linear_model.LinearRegression`.
- Plots: each feature against the target, actual vs. predicted values, learned coefficients.

### Logistic Regression
- `MyLogisticRegression`: sigmoid hypothesis, binary cross-entropy loss, batch gradient descent from zero initialization. Loss is recorded at every iteration and can be plotted.
- `score_report` computes the confusion matrix, accuracy, precision, recall and F1, and draws the ROC curve with AUC (thresholds swept manually, area by the trapezoidal rule).
- Compared with `sklearn.linear_model.LogisticRegression` (no penalty). Accuracy is very close, while the coefficients differ slightly because the two use different optimizers and stopping criteria.

### Decision Tree
- `Node` and `MyDecisionTree` implement the CART algorithm: at each node every feature and every unique threshold is tried, and the split with the highest information gain is chosen.
- Gini impurity and entropy are both implemented; the tree is built with Gini.
- Splitting stops at `max_depth` (default 10), when a node is pure, or when it has fewer than `min_samples_per_leaf` samples (default 15). Leaves store the majority class and the probability of class 1.
- Provides `predict`, `predict_proba` and `accuracy`.
- The small gap between train (0.975) and test (0.95) accuracy shows that the stopping rules keep the tree from overfitting.

### Random Forest
- Built on the same tree, extended with `max_features`: a random subset of features is considered at every split.
- `MyRandomForest` trains `n_estimators` trees (default 10), each on a bootstrap sample of the training data, and predicts by majority vote.
- Evaluation: classification report, confusion matrix, and decision boundaries on train and test data drawn with a `meshgrid`.
- Note: with only 2 features the default `max_features=10` is capped at 2, so every split sees all features and only the bagging part has an effect in this demo. Feature subsampling matters on datasets with more features.
- Trees and bootstrap samples are not seeded, so exact numbers vary slightly between runs.

### Gradient Boosting
- `MyDecisionTreeRegressor` is a regression tree that splits by variance reduction.
- `MyGradientBoosting` starts from the mean of the target, then for each of `n_estimators` (default 50) fits a tree of depth 3 to the current residuals and adds its predictions scaled by `learning_rate` (default 0.1). This corresponds to gradient boosting with squared error loss.
- Evaluation: R² on the test set, an actual vs. predicted plot and a residual plot. Predictions slightly under-shoot at the extremes of the target range, which is expected because tree leaves output local averages and shrinkage leaves a small remaining bias. More estimators would reduce it.

## Repository structure

```
ml-algorithms-from-scratch/
├── linear-regression/
│   └── linear-regression.ipynb
├── logistic-regression/
│   └── logistic-regression.ipynb
├── decision-tree/
│   └── decision-tree.ipynb
├── random-forest/
│   └── random-forest.ipynb
└── gradient-boosting/
    └── gradient-boosting.ipynb
```

## Getting started

```bash
git clone https://github.com/valeriiasamarina/ml-algorithms-from-scratch.git
cd ml-algorithms-from-scratch
pip install numpy scipy scikit-learn matplotlib seaborn jupyter
jupyter notebook
```

Every notebook is self-contained, so they can be opened and run in any order. The tree-based notebooks build on each other conceptually (decision tree → random forest → gradient boosting), so reading them in that order is recommended.

## Limitations

- The implementations favor clarity over speed. Tree splits are found by exhaustive search in plain Python loops, so they are slow on large datasets.
- Only synthetic data is used, with a single train/test split and no cross-validation or hyperparameter tuning.
- The classification trees and the forest handle binary targets only.
- Comparison with scikit-learn is included for linear and logistic regression only.

## Tech stack

Python, NumPy, SciPy, scikit-learn (data generation, splitting, metrics and reference models), Matplotlib, Seaborn.
