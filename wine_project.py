"""Compare three classifiers for red wine scores 3 through 8."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
FEATURES = ["fixed acidity", "volatile acidity", "citric acid", "residual sugar",
            "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
            "pH", "sulphates", "alcohol"]
LABELS = list(range(3, 9))
SEED = 42


class BalancedMLP(MLPClassifier):
    """Recompute inverse-frequency weights from the labels in each fit."""
    def fit(self, X, y):
        return super().fit(X, y, sample_weight=compute_sample_weight("balanced", y))


def classifiers(weighted):
    weight = "balanced" if weighted else None
    network = BalancedMLP if weighted else MLPClassifier
    return {
        "ANN": make_pipeline(StandardScaler(), network(
            hidden_layer_sizes=(32,), alpha=0.1, learning_rate_init=0.001,
            n_iter_no_change=30, max_iter=2000, random_state=SEED)),
        "RBF-SVM": make_pipeline(StandardScaler(), SVC(
            kernel="rbf", C=100, gamma=0.01, class_weight=weight)),
        "Random Forest": RandomForestClassifier(
            criterion="entropy", n_estimators=500, max_depth=10, min_samples_leaf=4,
            max_features="sqrt", class_weight=weight, random_state=SEED),
    }


def main():
    df = pd.read_csv(ROOT / "winequality-red-2.csv", sep=";", skiprows=1,
                     names=FEATURES + ["quality"]).drop_duplicates().reset_index(drop=True)
    train, test = train_test_split(df, stratify=df.quality, test_size=0.2, random_state=SEED)
    output = ROOT / "results"
    figures = ROOT / "figures"
    materials = ROOT / "report_materials"
    for directory in (output, figures, materials):
        directory.mkdir(exist_ok=True)
    counts = pd.DataFrame({"train": train.quality.value_counts(),
                           "test": test.quality.value_counts()}).sort_index()
    counts.to_csv(output / "class_counts.csv")

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    comparisons = []
    for weighted in (False, True):
        for name, model in classifiers(weighted).items():
            scores = cross_validate(model, train[FEATURES], train.quality, cv=cv,
                                    scoring=["f1_macro", "accuracy"], error_score="raise")
            comparisons.append({"Model": name, "Weighted": weighted,
                                "CV macro-F1": scores["test_f1_macro"].mean(),
                                "CV std": scores["test_f1_macro"].std(),
                                "CV accuracy": scores["test_accuracy"].mean()})
    comparisons = pd.DataFrame(comparisons)
    comparisons.to_csv(output / "weighting_comparison.csv", index=False)
    summary = comparisons.loc[comparisons.Weighted].set_index("Model").copy()
    summary = summary[["CV macro-F1", "CV std"]]
    predictions = pd.DataFrame({"row_id": test.index, "quality": test.quality.to_numpy()})
    reports = []
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.5), layout="constrained")
    recall_fig, recall_ax = plt.subplots(figsize=(7.6, 3.0), layout="constrained")
    styles = [("o", "#225c72"), ("s", "#a74525"), ("^", "#636185")]
    for i, (name, model) in enumerate(classifiers(True).items()):
        model.fit(train[FEATURES], train.quality)
        predicted = model.predict(test[FEATURES])
        predictions[name] = predicted
        summary.loc[name, "Test accuracy"] = accuracy_score(test.quality, predicted)
        summary.loc[name, "Test balanced accuracy"] = balanced_accuracy_score(test.quality, predicted)
        summary.loc[name, "Test macro-F1"] = f1_score(test.quality, predicted, average="macro")
        report = classification_report(test.quality, predicted, labels=LABELS,
                                       output_dict=True, zero_division=0)
        for label in LABELS:
            reports.append({"model": name, "quality": label, **report[str(label)]})
        ConfusionMatrixDisplay.from_predictions(test.quality, predicted, labels=LABELS,
                                                ax=axes[i], colorbar=False, cmap="Blues")
        axes[i].set_title(name)
        marker, color = styles[i]
        recall_ax.scatter(np.array(LABELS) + (i-1)*0.15,
                          [100*report[str(k)]["recall"] for k in LABELS],
                          label=name, marker=marker, color=color, zorder=3)
    recall_ax.set_xticks(LABELS, [f"{k}\n(n={counts.loc[k, 'test']})" for k in LABELS])
    recall_ax.set(xlabel="Expert score (test count)", ylabel="Recall (%)", ylim=(-4, 100))
    recall_ax.grid(axis="y", alpha=0.2)
    recall_ax.legend(loc="upper center", ncol=3, frameon=False)
    recall_fig.savefig(materials / "figure_2_class_recall.png", dpi=300)
    fig.savefig(figures / "confusion_matrices.png", dpi=240)
    plt.close(recall_fig)
    plt.close(fig)
    pd.DataFrame(reports).to_csv(output / "per_class_metrics.csv", index=False)
    predictions.to_csv(output / "test_predictions.csv", index=False)
    summary.to_csv(output / "model_comparison.csv")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
