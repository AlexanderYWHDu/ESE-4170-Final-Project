# ESE-4170-Final-Project

Classification of red wine quality (UCI Wine Quality data set, Cortez et al., 2009)
using scikit-learn.

## Contents

- `wine_quality_classification.ipynb`: the full analysis (data cleaning, exploratory
  analysis, model tuning, evaluation), saved with its outputs.
- `data/winequality-red.csv`: the data set as provided for the course.
- `data/winequality_description.txt`: description of the data set.
- `figures/`: figures and the results table written by the notebook.

## How to run

```
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace wine_quality_classification.ipynb
```

or open the notebook in Jupyter and choose "Run All". The notebook must be run from
the repository root so that the `data/` and `figures/` paths resolve. A full run takes
about two minutes on a 4-core machine.

Tested with Python 3.13, scikit-learn 1.9.1, pandas 3.0.5, NumPy 2.5.3 and
matplotlib 3.11.2.

## Method

- Exact duplicate rows (240 of 1599) are removed so that the same wine cannot be in
  both the training set and the test set.
- The quality score (3 to 8) is predicted as a 6-class label.
- Stratified 80/20 train/test split with a fixed random seed.
- Five classifiers: logistic regression, k-nearest neighbors, support vector machine
  (RBF kernel), random forest and a neural network (MLP).
- Features are standardized inside a pipeline for all models except random forest.
- Hyper-parameters are tuned by grid search with stratified 5-fold cross-validation
  on the training set only.
- The test set is used once, for the final comparison (accuracy, macro F1,
  weighted F1 and confusion matrices).
