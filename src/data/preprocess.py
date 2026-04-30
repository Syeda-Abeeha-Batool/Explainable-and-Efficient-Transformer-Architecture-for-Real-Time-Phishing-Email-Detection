from pathlib import Path
import csv

import pandas as pd
from sklearn.model_selection import train_test_split

def load_raw_datasets(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the two expected raw CSV files."""
    file_a = raw_dir / "email_text.csv"
    file_b = raw_dir / "Phishing_Email.csv"

    if not file_a.exists() or not file_b.exists():
        raise FileNotFoundError(
            "Expected files not found in data/raw: email_text.csv and Phishing_Email.csv"
        )

    return pd.read_csv(file_a), pd.read_csv(file_b)


def normalize_schema(df_email_text: pd.DataFrame, df_phishing_email: pd.DataFrame) -> pd.DataFrame:
    """Normalize both datasets to a shared schema: text, label."""
    # Dataset 1: expected columns like label,text
    c1 = {c.lower().strip(): c for c in df_email_text.columns}
    if "text" not in c1 or "label" not in c1:
        raise ValueError("email_text.csv must contain columns: text and label")

    a = df_email_text.rename(
        columns={
            c1["text"]: "text",
            c1["label"]: "label",
        }
    )[["text", "label"]].copy()

    a["label"] = pd.to_numeric(a["label"], errors="coerce")
    a = a[a["label"].isin([0, 1])]

    # Dataset 2: expected columns like Email Text, Email Type
    c2 = {c.lower().strip(): c for c in df_phishing_email.columns}
    if "email text" not in c2 or "email type" not in c2:
        raise ValueError("Phishing_Email.csv must contain columns: Email Text and Email Type")

    b = df_phishing_email.rename(
        columns={
            c2["email text"]: "text",
            c2["email type"]: "label",
        }
    )[["text", "label"]].copy()

    label_map = {
        "safe email": 0,
        "legitimate email": 0,
        "ham": 0,
        "non-phishing": 0,
        "non phishing": 0,
        "phishing email": 1,
        "phishing": 1,
        "spam": 1,
    }

    b["label"] = b["label"].astype(str).str.strip().str.lower().map(label_map)
    b = b[b["label"].isin([0, 1])]

    merged = pd.concat([a, b], ignore_index=True)
    return merged


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Clean text/label values and remove invalid or duplicate rows."""
    df = df.copy()
    df = df.dropna(subset=["text", "label"])

    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"])
    df = df[df["label"].isin([0, 1])]
    df["label"] = df["label"].astype(int)

    # Normalize all newline-like separators and repeated whitespace to a single space.
    df["text"] = (
        df["text"]
        .astype(str)
        .str.replace(r"[\r\n\u2028\u2029]+", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    df = df[df["text"].str.len() > 0]

    bad_text_values = {"nan", "none", "null"}
    df = df[~df["text"].str.lower().isin(bad_text_values)]

    df = df.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)
    return df


def enforce_binary_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Final safety pass to keep only valid binary labels with non-empty text."""
    out = df.copy()
    out = out.dropna(subset=["text", "label"])
    out["label"] = pd.to_numeric(out["label"], errors="coerce")
    out = out.dropna(subset=["label"])
    out = out[out["label"].isin([0, 1])]
    out["label"] = out["label"].astype(int)
    out["text"] = out["text"].astype(str).str.strip()
    out = out[out["text"].str.len() > 0]
    return out.reset_index(drop=True)


def split_dataset(df: pd.DataFrame, random_state: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset into train/val/test = 64/16/20 with label stratification."""
    train_val, test = train_test_split(df, test_size=0.20, random_state=random_state, stratify=df["label"])
    train, val = train_test_split(train_val, test_size=0.20, random_state=random_state, stratify=train_val["label"])
    return train, val, test


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    raw_dir = project_root / "data" / "raw"
    interim_dir = project_root / "data" / "interim"
    interim_dir.mkdir(parents=True, exist_ok=True)

    df1, df2 = load_raw_datasets(raw_dir)
    merged = normalize_schema(df1, df2)
    cleaned = enforce_binary_labels(clean_dataset(merged))

    train_df, val_df, test_df = split_dataset(cleaned, random_state=42)
    train_df = enforce_binary_labels(train_df)
    val_df = enforce_binary_labels(val_df)
    test_df = enforce_binary_labels(test_df)

    for split_name, split_df in {
        "cleaned": cleaned,
        "train": train_df,
        "val": val_df,
        "test": test_df,
    }.items():
        if split_df["label"].isna().any() or (~split_df["label"].isin([0, 1])).any():
            raise ValueError(f"{split_name}.csv has invalid labels after preprocessing.")

    # Quote all fields so CSV viewers/editors do not misread long/comma-rich text rows.
    cleaned.to_csv(interim_dir / "cleaned.csv", index=False, encoding="utf-8", quoting=csv.QUOTE_ALL)
    train_df.to_csv(interim_dir / "train.csv", index=False, encoding="utf-8", quoting=csv.QUOTE_ALL)
    val_df.to_csv(interim_dir / "val.csv", index=False, encoding="utf-8", quoting=csv.QUOTE_ALL)
    test_df.to_csv(interim_dir / "test.csv", index=False, encoding="utf-8", quoting=csv.QUOTE_ALL)

    print("Preprocessing complete.")
    print(f"cleaned rows: {len(cleaned)}")
    print(f"label counts: {cleaned['label'].value_counts().sort_index().to_dict()}")
    print(f"train rows: {len(train_df)}")
    print(f"val rows: {len(val_df)}")
    print(f"test rows: {len(test_df)}")


if __name__ == "__main__":
    main()
