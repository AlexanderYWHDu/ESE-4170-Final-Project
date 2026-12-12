"""Rebuild the score distribution, boxplots and feature correlations in Figure 1."""
from wine_project import ROOT, FEATURES, LABELS
import matplotlib.pyplot as plt
import pandas as pd


def main():
    data = pd.read_csv(ROOT / "winequality-red-2.csv", sep=";", skiprows=1,
                       names=FEATURES + ["quality"]).drop_duplicates()
    counts = data.quality.value_counts().sort_index()
    corr = data[FEATURES].corrwith(data.quality).sort_values()
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlesize": 10})
    fig = plt.figure(figsize=(7.6, 3.65), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.15])
    freq = fig.add_subplot(grid[0, 0])
    box = fig.add_subplot(grid[1, 0])
    bars = fig.add_subplot(grid[:, 1])
    freq.bar_label(freq.bar(LABELS, counts, color="#285d72"), padding=1)
    freq.set(xticks=LABELS, ylim=(0, 710), yticks=[0, 300, 600], ylabel="Wines")
    freq.set_title("A   Wines by expert score", loc="left")
    box.boxplot([data.loc[data.quality == k, "alcohol"] for k in LABELS],
                positions=LABELS, patch_artist=True, boxprops={"facecolor": "#b9d9df"},
                medianprops={"color": "#943b20", "linewidth": 1.6},
                flierprops={"markersize": 2})
    box.set(xlabel="Expert score", ylabel="Alcohol (%)", yticks=[9, 11, 13, 15])
    box.set_title("B   Alcohol by score", loc="left")
    colors = ["#ac502f" if v < 0 else "#285d72" for v in corr]
    bars.barh(corr.index, corr, height=0.58, color=colors)
    bars.axvline(0, color="#47535a", lw=0.7)
    for i, value in enumerate(corr):
        offset = 0.022 if value >= 0 else -0.022
        bars.text(value + offset, i, f"{value:.2f}", va="center",
                  ha="left" if value >= 0 else "right", fontsize=8.5)
    bars.set(xlim=(-0.66, 0.73), xticks=[-0.5, 0, 0.5], xlabel="Pearson correlation")
    bars.set_title("C   Correlation with score", loc="left")
    bars.spines["left"].set_visible(False)
    bars.tick_params(axis="y", length=0)
    output = ROOT / "report_materials"
    output.mkdir(exist_ok=True)
    fig.savefig(output / "figure_1_wine_profiles.png", dpi=320)
    plt.close(fig)


if __name__ == "__main__":
    main()
