import argparse
import re
from pathlib import Path

import pandas as pd


EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)?\d{3,4}[\s.-]?\d{3,4}(?!\w)"
)
CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
ID_RE = re.compile(r"\b(?:[A-Z]{2,5}-?\d{4,12}|\d{6,12}[A-Z]?)\b")


def mask_sensitive_text(text: str) -> str:
    masked = EMAIL_RE.sub("<EMAIL>", text)
    masked = PHONE_RE.sub("<PHONE>", masked)
    masked = CARD_RE.sub("<NUM_SENSITIVE>", masked)
    masked = ID_RE.sub("<ID>", masked)
    masked = re.sub(r"\s+", " ", masked).strip()
    return masked


def mask_dataframe(df: pd.DataFrame, text_column: str = "text") -> pd.DataFrame:
    if text_column not in df.columns:
        raise ValueError(f"Input dataframe must contain '{text_column}' column.")
    if "label" not in df.columns:
        raise ValueError("Input dataframe must contain 'label' column.")

    out = df.copy()
    out[text_column] = out[text_column].astype(str).fillna("")
    out["original_text"] = out[text_column]
    out["masked_text"] = out["original_text"].map(mask_sensitive_text)
    out["text"] = out["masked_text"]

    out = out.dropna(subset=["label"])
    out["label"] = pd.to_numeric(out["label"], errors="coerce")
    out = out.dropna(subset=["label"])
    out = out[out["label"].isin([0, 1])].copy()
    out["label"] = out["label"].astype(int)
    out = out[out["text"].str.len() > 0].reset_index(drop=True)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply privacy-preserving masking to email text splits.")
    parser.add_argument("--interim-dir", type=str, default=None, help="Path to data/interim directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[2]
    interim_dir = Path(args.interim_dir) if args.interim_dir else (project_root / "data" / "interim")
    interim_dir.mkdir(parents=True, exist_ok=True)

    io_pairs = [
        ("cleaned.csv", "masked_cleaned.csv"),
        ("train.csv", "masked_train.csv"),
        ("balanced_train.csv", "masked_balanced_train.csv"),
        ("val.csv", "masked_val.csv"),
        ("test.csv", "masked_test.csv"),
    ]

    processed = 0
    for in_name, out_name in io_pairs:
        in_path = interim_dir / in_name
        out_path = interim_dir / out_name
        if not in_path.exists():
            continue

        df = pd.read_csv(in_path)
        masked_df = mask_dataframe(df, text_column="text")
        masked_df.to_csv(out_path, index=False, encoding="utf-8")
        processed += 1
        print(f"Saved: {out_path} (rows={len(masked_df)})")

    if processed == 0:
        raise FileNotFoundError(
            f"No supported input files found in {interim_dir}. Expected any of: "
            "cleaned.csv, train.csv, balanced_train.csv, val.csv, test.csv"
        )

    print("Privacy masking complete.")


if __name__ == "__main__":
    main()
