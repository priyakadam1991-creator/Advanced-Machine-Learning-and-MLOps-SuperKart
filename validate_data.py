"""Validate the raw SuperKart sales dataset before model preparation."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEARCH_DIRS = [ROOT / "data" / "raw", ROOT / "data", ROOT]
SUPPORTED = {".csv"}
EXCLUDED_PARTS = {"processed", "artifacts", ".git"}

def find_dataset():
    candidates = []
    for folder in SEARCH_DIRS:
        if folder.exists():
            for path in folder.rglob("*"):
                if path.is_file() and path.suffix.lower() in SUPPORTED:
                    if not any(part in EXCLUDED_PARTS for part in path.parts):
                        candidates.append(path)
            if candidates:
                break
    if not candidates:
        raise FileNotFoundError(
            "No CSV dataset found. Place the SuperKart dataset in data/raw/."
        )
    # Prefer a file whose name includes 'superkart'; otherwise use first CSV.
    candidates.sort(key=lambda p: ("superkart" not in p.name.lower(), p.name.lower()))
    return candidates[0]

def main():
    path = find_dataset()
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Dataset is empty: {path}")
    if len(df.columns) < 2:
        raise ValueError("Dataset must contain at least two columns.")
    if df.columns.duplicated().any():
        raise ValueError("Dataset contains duplicate column names.")
    target = next((c for c in df.columns if c.strip().lower() in
                   {"sales", "item_outlet_sales", "target"}), None)
    if target is None:
        raise ValueError(
            "Target column not found. Expected 'Sales' or 'Item_Outlet_Sales'. "
            f"Available columns: {list(df.columns)}"
        )
    if pd.to_numeric(df[target], errors="coerce").notna().sum() == 0:
        raise ValueError(f"Target column '{target}' has no numeric values.")
    print(f"Dataset validated: {path}")
    print(f"Rows: {len(df):,} | Columns: {len(df.columns)} | Target: {target}")
    print("Missing values by column:")
    print(df.isna().sum().to_string())

if __name__ == "__main__":
    main()
