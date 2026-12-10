# ESE 4170 Final Project

Predict the six original red wine scores (3 through 8) from 11 physicochemical measurements. Run from this directory:

    python -m pip install -r requirements.txt
    python wine_project.py

After removing exact duplicates, the script uses a stratified split of 1,087 training and 272 test wines (seed 42). On five stratified training folds it compares fixed ANN, RBF-SVM, and entropy random forest configurations with and without inverse-frequency class weights. It refits the weighted versions and evaluates them on the same test wines. The unweighted ANN can reach the specified limit of 2,000 epochs.

The training comparison is in results/weighting_comparison.csv. The weighted models' test metrics, per-class metrics, and row-level predictions are in results/. Running the script regenerates the confusion matrices in figures/ and the class recall plot in report_materials/. Compile report.tex from the repository root to include the supplied EDA figure, the model figures, and the Python listing.
