# ESE 4170 Final Project
Predict the original red wine quality scores (3 through 8) using 11 physicochemical features. Run from this directory:

    python -m pip install -r requirements.txt
    python wine_project.py

The script reproduces the final weighted neural network, weighted random forest and Gaussian naive Bayes models. It uses their previously selected hyperparameters from the six-class-analysis experiment. It evaluates those fixed configurations on the same five stratified training folds and the same 272 held-out wines. The reported CV macro-F1 values are tuning scores. Training uses 1,087 wines after removing exact duplicates and making an 80/20 stratified split with seed 42. The test set contains two examples of score 3 and three of score 8.

See results/model_comparison.csv for the model comparison, results/per_class_metrics.csv for precision and recall by score, and figures/confusion_matrices.png for the three test confusion matrices. The eda figures summarize the deduplicated dataset.

Dataset: Cortez et al. (2009), Modeling wine preferences by data mining from physicochemical properties, Decision Support Systems 47(4), 547-553. DOI 10.1016/j.dss.2009.05.016.
