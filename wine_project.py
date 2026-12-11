"""Compare three classifiers for red wine scores 3 through 8."""
import platform
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import binomtest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import (GridSearchCV, ParameterGrid, StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
import threadpoolctl
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
FEATURES = ["fixed acidity", "volatile acidity", "citric acid", "residual sugar",
            "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
            "pH", "sulphates", "alcohol"]
LABELS = list(range(3, 9))
SEED = 42
# Candidate settings, searched only within training folds.
GRIDS = {
    "ANN": {"model__hidden_layer_sizes": [(16,), (32,), (64,)],
            "model__alpha": [0.01, 0.1, 1.0, 10.0],
            "model__learning_rate_init": [0.001, 0.01]},
    "RBF-SVM": {"model__C": [0.1, 1, 10, 100, 1000],
                "model__gamma": [0.001, 0.01, 0.1, 1, "scale"]},
    "Random Forest": {"model__max_depth": [5, 10, None],
                      "model__min_samples_leaf": [1, 4, 8, 16]},
}


class BalancedMLP(MLPClassifier):
    """Recompute inverse-frequency weights from the labels in each fit."""
    def fit(self, X, y):
        return super().fit(X, y, sample_weight=compute_sample_weight("balanced", y))


def classifiers(weighted):
    weight = "balanced" if weighted else None
    network = BalancedMLP if weighted else MLPClassifier
    return {
        "ANN": Pipeline([("scale", StandardScaler()), ("model", network(
            n_iter_no_change=30, max_iter=2000, random_state=SEED))]),
        "RBF-SVM": Pipeline([("scale", StandardScaler()), ("model", SVC(
            kernel="rbf", class_weight=weight))]),
        "Random Forest": Pipeline([("model", RandomForestClassifier(
            criterion="entropy", n_estimators=500, max_features="sqrt",
            class_weight=weight, random_state=SEED))]),
    }


def tuned(model, name):
    inner = StratifiedKFold(5, shuffle=True, random_state=SEED)
    return GridSearchCV(model, GRIDS[name], scoring="f1_macro", cv=inner, n_jobs=-1,
                        error_score="raise")


def params_text(params):
    return "; ".join(f"{k.removeprefix('model__')}={v}" for k, v in params.items())


def main():
    df = pd.read_csv(ROOT / "winequality-red-2.csv", sep=";", skiprows=1,
                     names=FEATURES + ["quality"]).drop_duplicates().reset_index(drop=True)
    train, test = train_test_split(df, stratify=df.quality, test_size=0.2, random_state=SEED)
    X, y = train[FEATURES], train.quality
    output = ROOT / "results"
    figures = ROOT / "figures"
    materials = ROOT / "report_materials"
    for directory in (output, figures, materials):
        directory.mkdir(exist_ok=True)
    counts = pd.DataFrame({"train": train.quality.value_counts(),
                           "test": test.quality.value_counts()}).sort_index()
    counts.to_csv(output / "class_counts.csv")

    # Nested CV: each outer training fold runs its own grid search, so the outer
    # validation fold never influences the settings used to predict it.
    outer = StratifiedKFold(5, shuffle=True, random_state=SEED)
    comparisons = []
    for weighted in (False, True):
        for name, model in classifiers(weighted).items():
            scores = cross_validate(tuned(model, name), X, y, cv=outer,
                                    scoring=["f1_macro", "accuracy"], return_estimator=True)
            comparisons.append({
                "Model": name, "Weighted": weighted,
                "CV macro-F1": scores["test_f1_macro"].mean(),
                "CV std": scores["test_f1_macro"].std(),
                "CV accuracy": scores["test_accuracy"].mean(),
                "Fold macro-F1": " | ".join(f"{v:.4f}" for v in scores["test_f1_macro"]),
                "Fold accuracy": " | ".join(f"{v:.4f}" for v in scores["test_accuracy"]),
                "Fold settings": " | ".join(params_text(s.best_params_)
                                            for s in scores["estimator"])})
    baseline = cross_validate(DummyClassifier(strategy="most_frequent"), X, y, cv=outer,
                              scoring=["f1_macro", "accuracy"])
    comparisons.append({"Model": "Baseline (always 5)", "Weighted": False,
                        "CV macro-F1": baseline["test_f1_macro"].mean(),
                        "CV std": baseline["test_f1_macro"].std(),
                        "CV accuracy": baseline["test_accuracy"].mean(),
                        "Fold macro-F1": " | ".join(f"{v:.4f}" for v in baseline["test_f1_macro"]),
                        "Fold accuracy": " | ".join(f"{v:.4f}" for v in baseline["test_accuracy"]),
                        "Fold settings": ""})
    comparisons = pd.DataFrame(comparisons)
    comparisons.to_csv(output / "weighting_comparison.csv", index=False)

    # For each model keep the weighting with the higher nested-CV macro-F1, then
    # rerun the grid search on the full training set and refit once.
    chosen = (comparisons[comparisons.Model.isin(GRIDS)]
              .sort_values("CV macro-F1", ascending=False).drop_duplicates("Model")
              .set_index("Model").loc[list(GRIDS)])
    final = {"Baseline (always 5)": DummyClassifier(strategy="most_frequent")}
    tuning = []
    for name, row in chosen.iterrows():
        search = tuned(classifiers(row.Weighted)[name], name).fit(X, y)
        final[name] = search.best_estimator_
        tuning.append({"Model": name, "Weighted": row.Weighted,
                       "Selected settings": params_text(search.best_params_),
                       "Inner CV macro-F1": search.best_score_})
    pd.DataFrame(tuning).to_csv(output / "selected_settings.csv", index=False)

    # Epochs used by every ANN candidate when fitted on all training wines, to show
    # which settings reach the 2,000-epoch limit with and without class weights.
    def epochs(weighted, params):
        model = classifiers(weighted)["ANN"].set_params(**params).fit(X, y)
        return {"Weighted": weighted, **{k.removeprefix("model__"): v for k, v in params.items()},
                "Epochs": model[-1].n_iter_, "Hit limit": model[-1].n_iter_ >= model[-1].max_iter}
    ann_epochs = joblib.Parallel(n_jobs=-1)(
        joblib.delayed(epochs)(weighted, params)
        for weighted in (False, True) for params in ParameterGrid(GRIDS["ANN"]))
    pd.DataFrame(ann_epochs).to_csv(output / "ann_epochs.csv", index=False)

    summary = comparisons.drop_duplicates("Model", keep="last").set_index("Model")
    summary = summary.loc[list(final), ["CV macro-F1", "CV std"]]
    summary.loc[list(GRIDS)] = chosen[["CV macro-F1", "CV std"]].to_numpy()
    predictions = pd.DataFrame({"row_id": test.index, "quality": test.quality.to_numpy()})
    reports = []
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.5), layout="constrained")
    recall_fig, recall_ax = plt.subplots(figsize=(7.6, 3.0), layout="constrained")
    styles = [("o", "#225c72"), ("s", "#a74525"), ("^", "#636185")]
    for name, model in final.items():
        if name == "Baseline (always 5)":
            model.fit(X, y)
        predicted = model.predict(test[FEATURES])
        predictions[name] = predicted
        summary.loc[name, "Test accuracy"] = accuracy_score(test.quality, predicted)
        summary.loc[name, "Test balanced accuracy"] = balanced_accuracy_score(test.quality, predicted)
        summary.loc[name, "Test macro-F1"] = f1_score(test.quality, predicted, average="macro",
                                                      zero_division=0)
        if name not in GRIDS:
            continue
        i = list(GRIDS).index(name)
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

    # Exact McNemar test on the test wines that exactly one model of each pair got right:
    # the three model pairs, then each model against the baseline.
    tests = []
    names = list(GRIDS)
    pairs = [(names[i], names[j]) for i in range(3) for j in range(i + 1, 3)]
    for a, b in pairs + [(name, "Baseline (always 5)") for name in names]:
        right_a = predictions[a] == predictions.quality
        right_b = predictions[b] == predictions.quality
        only_a, only_b = int((right_a & ~right_b).sum()), int((~right_a & right_b).sum())
        tests.append({"Model A": a, "Model B": b, "Both right": int((right_a & right_b).sum()),
                      "Only A right": only_a, "Only B right": only_b,
                      "Exact p-value": binomtest(only_a, only_a + only_b, 0.5).pvalue})
    tests = pd.DataFrame(tests)

    pd.DataFrame(reports).to_csv(output / "per_class_metrics.csv", index=False)
    predictions.to_csv(output / "test_predictions.csv", index=False)
    summary.to_csv(output / "model_comparison.csv")
    tests.to_csv(output / "mcnemar_tests.csv", index=False)
    environment = (f"Python {platform.python_version()}, numpy {np.__version__}, "
                   f"pandas {pd.__version__}, scipy {scipy.__version__}, "
                   f"matplotlib {matplotlib.__version__}, scikit-learn {sklearn.__version__}, "
                   f"joblib {joblib.__version__}, threadpoolctl {threadpoolctl.__version__}, "
                   f"{platform.system()} {platform.machine()}")
    (output / "environment.txt").write_text(environment + "\n")
    print(environment)
    print(pd.DataFrame(tuning).to_string(index=False))
    print(summary.round(4).to_string())
    print(tests.round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
