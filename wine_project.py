"""Reproduce the final six-class wine experiment with three selected configurations."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             balanced_accuracy_score, classification_report, f1_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
FEATURES = ["fixed acidity", "volatile acidity", "citric acid", "residual sugar",
            "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
            "pH", "sulphates", "alcohol"]
LABELS = list(range(3, 9))
SEED = 42


class BalancedMLP(MLPClassifier):
    """Weight samples by inverse class frequency within each fit."""
    def fit(self, X, y):
        return super().fit(X, y, sample_weight=compute_sample_weight("balanced", y))


def main():
    df = pd.read_csv(ROOT / "winequality-red-2.csv", sep=";", skiprows=1,
                     names=FEATURES + ["quality"]).drop_duplicates().reset_index(drop=True)
    train, test = train_test_split(df, stratify=df.quality, test_size=0.2, random_state=SEED)
    models = {
        "ANN (balanced)": make_pipeline(StandardScaler(), BalancedMLP(
            hidden_layer_sizes=(32,), alpha=0.1, learning_rate_init=0.001,
            n_iter_no_change=30, max_iter=2000, random_state=SEED)),
        "Random Forest (balanced)": RandomForestClassifier(
            n_estimators=500, max_depth=10, min_samples_leaf=4, max_features="sqrt",
            class_weight="balanced", random_state=SEED),
        "Gaussian NB": make_pipeline(StandardScaler(), GaussianNB(var_smoothing=1e-11)),
    }
    output = ROOT / "results"
    figures = ROOT / "figures"
    output.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    counts = pd.concat([train.quality.value_counts(), test.quality.value_counts()], axis=1)
    counts.columns = ["train", "test"]
    counts.sort_index().to_csv(output / "class_counts.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    metrics, reports = [], []
    predictions = pd.DataFrame({"row_id": test.index, "quality": test.quality.to_numpy()})
    for ax, (name, model) in zip(axes, models.items()):
        scores = cross_val_score(model, train[FEATURES], train.quality, scoring="f1_macro", cv=cv)
        model.fit(train[FEATURES], train.quality)
        predicted = model.predict(test[FEATURES])
        predictions[name] = predicted
        metrics.append({"Model": name, "CV macro-F1": np.mean(scores), "CV std": np.std(scores),
                        "Test accuracy": accuracy_score(test.quality, predicted),
                        "Test balanced accuracy": balanced_accuracy_score(test.quality, predicted),
                        "Test macro-F1": f1_score(test.quality, predicted, average="macro")})
        report = classification_report(test.quality, predicted, labels=LABELS,
                                       output_dict=True, zero_division=0)
        reports.extend({"model": name, "quality": label, **report[str(label)]} for label in LABELS)
        ConfusionMatrixDisplay.from_predictions(test.quality, predicted, labels=LABELS,
                                                ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name)
    fig.savefig(figures / "confusion_matrices.png", dpi=200)
    plt.close(fig)
    pd.DataFrame(reports).to_csv(output / "per_class_metrics.csv", index=False)
    predictions.to_csv(output / "test_predictions.csv", index=False)
    summary = pd.DataFrame(metrics)
    summary.to_csv(output / "model_comparison.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
