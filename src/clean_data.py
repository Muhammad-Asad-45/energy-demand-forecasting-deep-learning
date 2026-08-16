import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "energydata_complete.csv"
OUT_PATH = ROOT / "data" / "processed" / "energy_clean.csv"


def main():
    df = pd.read_csv(RAW_PATH, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    gaps = df["date"].diff().dt.total_seconds().div(60).dropna()
    print(f"Time step: {gaps.mode()[0]:.0f} min (mode); {len(gaps[gaps != gaps.mode()[0]])} irregular gaps out of {len(gaps)}")

    df["hour"] = df["date"].dt.hour
    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"Saved {len(df)} rows x {len(df.columns)} columns -> {OUT_PATH}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Appliances (Wh): mean={df['Appliances'].mean():.1f}, median={df['Appliances'].median():.1f}, max={df['Appliances'].max()}")


if __name__ == "__main__":
    main()
