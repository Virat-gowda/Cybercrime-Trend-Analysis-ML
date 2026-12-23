"""Data loading, cleaning, structural parsing, and feature engineering utilities."""

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATASET_PATH = PROJECT_ROOT / "01_Dataset" / "raw_dataset.csv"
CLEANED_DATASET_PATH = PROJECT_ROOT / "01_Dataset" / "cleaned_dataset.csv"

UT_NAMES = {
    "A & N Islands",
    "Chandigarh",
    "D & N Haveli",
    "Daman & Diu",
    "D & N Haveli and Daman & Diu",
    "Delhi",
    "Lakshadweep",
    "Puducherry",
    "Ladakh",
}


def get_motive_columns(df: pd.DataFrame) -> list[str]:
    """Return the 15 cybercrime motive column names."""
    excluded = {
        "City", "Total", "Period", "Segment", "Is_Aggregate",
        "Entity_Clean", "Entity_Type", "Motive_Sum", "Unlisted_Motive_Gap",
    }
    return [col for col in df.columns if col not in excluded]


def load_raw_dataset(path: Path = RAW_DATASET_PATH) -> pd.DataFrame:
    """Load the unmodified raw dataset from 01_Dataset/raw_dataset.csv."""
    return pd.read_csv(path)


def clean_and_structure_dataset(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Drop blank rows, tag reporting segments, standardize entity names, and validate totals."""
    df_non_blank = raw_df.dropna(how="all").reset_index(drop=True)
    motive_cols = [c for c in df_non_blank.columns if c not in ["City", "Total"]]

    records = []
    period = 0
    in_city_block = True

    for _, row in df_non_blank.iterrows():
        name = str(row["City"]).strip()
        low = name.lower()
        if in_city_block:
            if name == "Andhra Pradesh":
                in_city_block = False
                period = 1
            else:
                rec = row.to_dict()
                rec["Period"] = 0
                rec["Segment"] = "City"
                rec["Is_Aggregate"] = False
                records.append(rec)
                continue

        is_agg = "total" in low
        rec = row.to_dict()
        rec["Period"] = period
        rec["Segment"] = f"Period {period}"
        rec["Is_Aggregate"] = is_agg
        records.append(rec)
        if "total all india" in low:
            period += 1

    structured = pd.DataFrame(records)
    num_cols = motive_cols + ["Total"]
    structured[num_cols] = structured[num_cols].astype("int64")

    structured["Entity_Clean"] = (
        structured["City"]
        .astype(str)
        .str.strip()
        .replace({"A&N Islands": "A & N Islands", "D&N Haveli": "D & N Haveli"})
    )

    def _classify_entity(row: pd.Series) -> str:
        if row["Is_Aggregate"]:
            return "Aggregate"
        if row["Period"] == 0:
            return "City"
        if row["Entity_Clean"] in UT_NAMES or (
            row["Entity_Clean"] == "Jammu & Kashmir" and row["Period"] == 4
        ):
            return "UT"
        return "State"

    structured["Entity_Type"] = structured.apply(_classify_entity, axis=1)
    structured["Motive_Sum"] = structured[motive_cols].sum(axis=1)
    structured["Unlisted_Motive_Gap"] = structured["Total"] - structured["Motive_Sum"]
    return structured


def engineer_features(state_ut_df: pd.DataFrame, motive_cols: list[str]) -> pd.DataFrame:
    """Create domain-specific ratios, composite counts, diversity, and log-volume features."""
    fe = state_ut_df.copy()
    harassment_cols = [
        "Personal Revenge", "Anger", "Causing Disrepute", "Prank",
        "Sexual Exploitation", "Psycho or Pervert", "Abetment to Suicide",
    ]
    fe["Fraud_Share"] = np.where(fe["Total"] > 0, fe["Fraud"] / fe["Total"], 0.0)
    fe["Harassment_Exploitation_Count"] = fe[harassment_cols].sum(axis=1)
    fe["Harassment_Share"] = np.where(
        fe["Total"] > 0, fe["Harassment_Exploitation_Count"] / fe["Total"], 0.0
    )
    fe["Others_Share"] = np.where(fe["Total"] > 0, fe["Others"] / fe["Total"], 0.0)
    fe["Financial_Crime_Count"] = (
        fe["Fraud"] + fe["Extortion"] + fe["Developing own business"]
    )
    fe["Motive_Diversity"] = (fe[motive_cols] > 0).sum(axis=1)
    fe["Dominant_Motive"] = fe[motive_cols].idxmax(axis=1)
    fe["Log_Total"] = np.log1p(fe["Total"])
    return fe


def build_longitudinal_panel(fe_df: pd.DataFrame, motive_cols: list[str]) -> pd.DataFrame:
    """Link Period t features to Period t+1 targets to prevent same-row target leakage."""
    panel_rows = []
    for entity, grp in fe_df.groupby("Entity_Clean"):
        grp = grp.sort_values("Period")
        for idx in range(len(grp) - 1):
            curr = grp.iloc[idx]
            nxt = grp.iloc[idx + 1]
            if nxt["Period"] != curr["Period"] + 1:
                continue
            row = {f"curr_{col}": curr[col] for col in motive_cols}
            row.update({
                "Entity": entity,
                "Entity_Type": curr["Entity_Type"],
                "Period_t": int(curr["Period"]),
                "curr_Total": int(curr["Total"]),
                "curr_Fraud_Share": float(curr["Fraud_Share"]),
                "curr_Financial_Crime_Count": int(curr["Financial_Crime_Count"]),
                "curr_Harassment_Exploitation_Count": int(curr["Harassment_Exploitation_Count"]),
                "curr_Motive_Diversity": int(curr["Motive_Diversity"]),
                "next_Total": int(nxt["Total"]),
                "next_High_Risk": int(nxt["Total"] >= 200),
            })
            panel_rows.append(row)
    return pd.DataFrame(panel_rows)


def run_preprocessing() -> pd.DataFrame:
    """Execute full preprocessing pipeline and persist 01_Dataset/cleaned_dataset.csv."""
    raw_df = load_raw_dataset()
    structured = clean_and_structure_dataset(raw_df)
    structured.to_csv(CLEANED_DATASET_PATH, index=False)
    print(f"Saved cleaned dataset ({structured.shape[0]} rows x {structured.shape[1]} cols) -> {CLEANED_DATASET_PATH}")
    return structured


if __name__ == "__main__":
    run_preprocessing()
