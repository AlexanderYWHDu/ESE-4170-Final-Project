# ESE 4170 Final Project

Predict the six original red wine scores (3 through 8) from 11 physicochemical measurements. Run from this directory:

    python -m pip install -r requirements.txt
    python wine_eda.py
    python wine_project.py

After removing exact duplicates, the script uses a stratified split of 1,087 training and 272 test wines (seed 42). In the final run the test wines play no part in choosing settings. An earlier version of the analysis inspected results on the same split, and Figure 1 and the EDA plots use all records, so the test results are a check on the final models rather than a fully independent confirmation.

Settings are chosen with nested cross-validation on the training wines. Each of five outer folds runs its own five-fold grid search (scored by macro-F1) for the ANN, RBF-SVM, and entropy random forest, with and without inverse-frequency class weights; the searched values are in `GRIDS` in `wine_project.py`. For each model, the weighting with the higher nested macro-F1 is kept, the grid search is repeated on all training wines, and the refitted model is evaluated on the test wines. A majority-class baseline (always predicting 5) is reported alongside. An exact McNemar test compares each pair of models, and each model against the baseline, on the test wines. Unweighted ANN fits can reach the limit of 2,000 epochs. A full run takes about 5–9 minutes on a ten-core Apple silicon Mac and uses all CPU cores.

Outputs in `results/`:

- `weighting_comparison.csv`: nested-CV scores, per-fold macro-F1 and accuracy, and the settings each outer fold selected
- `selected_settings.csv`: settings chosen on the full training set
- `ann_epochs.csv`: epochs used by each ANN candidate, with and without class weights, when fitted on all training wines
- `model_comparison.csv`: nested-CV and test metrics, including the baseline
- `per_class_metrics.csv`, `test_predictions.csv`: class-level metrics and row-level predictions (`row_id` is the row index after duplicate removal, not the line in the original CSV)
- `mcnemar_tests.csv`: paired exact-accuracy comparisons of the three models with each other and with the baseline on the test wines
- `environment.txt`: Python version, installed version of every package in requirements.txt, and platform used for the run. Random forest results can differ slightly between platforms, probably because of floating-point tie-breaking between nearly equal splits (not confirmed).

Run `wine_eda.py` to regenerate Figure 1 from the deduplicated records. The model script regenerates the confusion matrices in `figures/` and the recall plot in `report_materials/`. The supplementary correlation heatmap is supplied in `figures/eda_correlation_heatmap.png`. Compile `report.tex` from the repository root (for example `tectonic report.tex`). Then rebuild the source archive from every tracked file except the PDF and the archive itself:

    zip -X report_source.zip $(git ls-files | grep -v -x -e report.pdf -e report_source.zip)
