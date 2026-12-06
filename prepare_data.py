"""Clean the SuperKart dataset and create reproducible train/test CSV splits."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "artifacts"
TARGET_NAMES = {"sales", "item_outlet_sales", "target"}

def locate_csv():
    paths = list(RAW_DIR.rglob("*.csv")) if RAW_DIR.exists() else []
    if not paths:
        paths = [p for p in ROOT.glob("*.csv") if p.is_file()]
    if not paths:
        raise FileNotFoundError("Place the source CSV in data/raw/ and rerun.")
    paths.sort(key=lambda p: ("superkart" not in p.name.lower(), p.name.lower()))
    return paths[0]

def main():
    path = locate_csv()
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    target = next((c for c in df.columns if c.lower() in TARGET_NAMES), None)
    if target is None:
        raise ValueError(f"Target column not found. Columns: {list(df.columns)}")
    df[target] = pd.to_numeric(df[target], errors="coerce")
    df = df.dropna(subset=[target]).drop_duplicates()
    if len(df) < 5:
        raise ValueError("At least five valid rows are required for a train/test split.")
    train, test = train_test_split(df, test_size=0.2, random_state=42)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUTPUT_DIR / "train.csv", index=False)
    test.to_csv(OUTPUT_DIR / "test.csv", index=False)
    print(f"Source: {path}")
    print(f"Prepared {len(df)} rows: train={len(train)}, test={len(test)}")
    print(f"Saved splits to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
