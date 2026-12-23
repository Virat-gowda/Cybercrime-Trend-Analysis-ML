"""Visualization module generating EDA figures in 04_Visualizations/."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from data_preprocessing import (
    PROJECT_ROOT,
    CLEANED_DATASET_PATH,
    get_motive_columns,
    run_preprocessing,
)

VIZ_DIR = PROJECT_ROOT / "04_Visualizations"


def generate_eda_visualizations(structured_df: pd.DataFrame | None = None) -> None:
    """Generate and save histograms, boxplots, scatterplots, heatmap, and trend charts."""
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")
    plt.rcParams["figure.dpi"] = 120

    if structured_df is None:
        if CLEANED_DATASET_PATH.exists():
            structured_df = pd.read_csv(CLEANED_DATASET_PATH)
        else:
            structured_df = run_preprocessing()

    motive_cols = get_motive_columns(structured_df)
    agg_df = structured_df[structured_df["Is_Aggregate"]].copy()
    city_df = structured_df[structured_df["Entity_Type"] == "City"].copy()
    state_ut_df = structured_df[structured_df["Entity_Type"].isin(["State", "UT"])].copy()
    all_india = agg_df[agg_df["City"].str.lower().str.contains("all india")].copy()

    # 1. histograms.png
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    sns.histplot(state_ut_df["Total"], bins=25, kde=True, ax=axes[0], color="#3b7a57")
    axes[0].set_title("State/UT Total Cybercrimes (Raw)", fontweight="bold")
    axes[0].set_xlabel("Total Cases")

    sns.histplot(np.log1p(state_ut_df["Total"]), bins=20, kde=True, ax=axes[1], color="#6c5ce7")
    axes[1].set_title("log(1 + Total) Distribution", fontweight="bold")
    axes[1].set_xlabel("log(1 + Total Cases)")

    sns.histplot(np.log1p(state_ut_df["Fraud"]), bins=20, kde=True, ax=axes[2], color="#e67e22")
    axes[2].set_title("log(1 + Fraud) Distribution", fontweight="bold")
    axes[2].set_xlabel("log(1 + Fraud Cases)")

    plt.tight_layout()
    plt.savefig(VIZ_DIR / "histograms.png", bbox_inches="tight")
    plt.close(fig)

    # 2. boxplots.png
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.boxplot(data=state_ut_df, x="Segment", y="Total", hue="Segment", legend=False, ax=axes[0], palette="Set2")
    axes[0].set_yscale("symlog", linthresh=10)
    axes[0].set_title("State/UT Total Cybercrimes by Period (SymLog)", fontweight="bold")
    axes[0].set_xlabel("Reporting Period")
    axes[0].set_ylabel("Total Cases (SymLog)")

    top5_motives = ["Fraud", "Others", "Sexual Exploitation", "Extortion", "Causing Disrepute"]
    melted = state_ut_df[top5_motives].melt(var_name="Motive", value_name="Cases")
    sns.boxplot(data=melted, x="Motive", y="Cases", hue="Motive", legend=False, ax=axes[1], palette="pastel")
    axes[1].set_yscale("symlog", linthresh=10)
    axes[1].set_title("Distribution of Top 5 Motives (SymLog)", fontweight="bold")
    axes[1].tick_params(axis="x", rotation=18)

    plt.tight_layout()
    plt.savefig(VIZ_DIR / "boxplots.png", bbox_inches="tight")
    plt.close(fig)

    # 3. scatterplots.png
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.scatterplot(data=state_ut_df, x="Fraud", y="Total", hue="Segment", ax=axes[0], s=65, alpha=0.85)
    axes[0].set_title("Scatter: Fraud vs Total Cybercrimes", fontweight="bold")

    sns.scatterplot(
        data=state_ut_df, x="Extortion", y="Sexual Exploitation",
        hue="Entity_Type", ax=axes[1], s=65, alpha=0.85
    )
    axes[1].set_title("Scatter: Extortion vs Sexual Exploitation", fontweight="bold")

    plt.tight_layout()
    plt.savefig(VIZ_DIR / "scatterplots.png", bbox_inches="tight")
    plt.close(fig)

    # 4. correlation_heatmap.png
    corr_cols = [
        "Fraud", "Extortion", "Sexual Exploitation", "Causing Disrepute",
        "Personal Revenge", "Anger", "Prank", "Others", "Total",
    ]
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        state_ut_df[corr_cols].corr(), annot=True, fmt=".2f",
        cmap="coolwarm", center=0, ax=ax, cbar_kws={"shrink": 0.85}
    )
    ax.set_title("Correlation Heatmap of Key Cybercrime Motives", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(VIZ_DIR / "correlation_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    # 5. national_trend_and_motives.png
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    periods = all_india["Segment"].tolist()
    x = np.arange(len(periods))
    width = 0.36
    b1 = axes[0].bar(x - width / 2, all_india["Total"], width, label="Total Cybercrimes", color="#1f4e78")
    b2 = axes[0].bar(x + width / 2, all_india["Fraud"], width, label="Fraud Cases", color="#e67e22")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(periods)
    axes[0].set_title("All-India Cybercrime & Fraud Growth Across Periods", fontweight="bold")
    axes[0].set_ylabel("Reported Cases")
    axes[0].legend()
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].annotate(f"{int(h):,}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=8.5)

    motive_totals = all_india[motive_cols].sum().sort_values(ascending=True).tail(10)
    axes[1].barh(motive_totals.index, motive_totals.values, color="#2e86ab")
    axes[1].set_title("Top 10 Cybercrime Motives (Cumulative All-India)", fontweight="bold")
    axes[1].set_xlabel("Cumulative Reported Cases")
    for idx, val in enumerate(motive_totals.values):
        axes[1].text(val + 500, idx, f"{int(val):,}", va="center", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(VIZ_DIR / "national_trend_and_motives.png", bbox_inches="tight")
    plt.close(fig)

    # 6. top_states_and_cities.png
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    top_states_p4 = state_ut_df[state_ut_df["Period"] == 4].nlargest(10, "Total").sort_values("Total")
    axes[0].barh(top_states_p4["Entity_Clean"], top_states_p4["Total"], color="#c0392b")
    axes[0].set_title("Top 10 States/UTs by Cybercrimes (Period 4)", fontweight="bold")
    axes[0].set_xlabel("Total Cases")
    for idx, val in enumerate(top_states_p4["Total"]):
        axes[0].text(val + 150, idx, f"{int(val):,}", va="center", fontsize=8.5)

    top_cities = city_df.nlargest(10, "Total").sort_values("Total")
    axes[1].barh(top_cities["Entity_Clean"], top_cities["Total"], color="#16a085")
    axes[1].set_title("Top 10 Metropolitan Cities by Cybercrimes", fontweight="bold")
    axes[1].set_xlabel("Total Cases")
    for idx, val in enumerate(top_cities["Total"]):
        axes[1].text(val + 5, idx, f"{int(val):,}", va="center", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(VIZ_DIR / "top_states_and_cities.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved all EDA visualizations -> {VIZ_DIR}")


if __name__ == "__main__":
    generate_eda_visualizations()
