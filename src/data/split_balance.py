from __future__ import annotations

import random
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

import nltk
from nltk.corpus import wordnet as wn


RANDOM_SEED = 42
REPLACEMENT_RATIO = 0.2


def ensure_wordnet() -> None:
    """Ensure WordNet resources are available."""
    try:
        wn.synsets("test")
    except LookupError:
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)


def get_synonym(word: str) -> str | None:
    """Return a synonym different from the original word, if available."""
    synonyms: set[str] = set()
    for syn in wn.synsets(word):
        for lemma in syn.lemmas():
            candidate = lemma.name().replace("_", " ").lower().strip()
            if (
                candidate
                and candidate != word
                and candidate.isalpha()
                and len(candidate) > 2
            ):
                synonyms.add(candidate)
    if not synonyms:
        return None
    return random.choice(sorted(synonyms))


def augment_text(text: str, replacement_ratio: float = REPLACEMENT_RATIO) -> str:
    """Replace around 20% eligible words in text with WordNet synonyms."""
    tokens = text.split()
    if not tokens:
        return text

    eligible_idx: list[int] = []
    for i, tok in enumerate(tokens):
        clean = re.sub(r"[^A-Za-z]", "", tok).lower()
        if clean and clean not in ENGLISH_STOP_WORDS and len(clean) > 2:
            eligible_idx.append(i)

    if not eligible_idx:
        return text

    n_replace = max(1, int(len(eligible_idx) * replacement_ratio))
    chosen_idx = random.sample(eligible_idx, k=min(n_replace, len(eligible_idx)))

    new_tokens = tokens[:]
    for idx in chosen_idx:
        original = re.sub(r"[^A-Za-z]", "", tokens[idx]).lower()
        if not original:
            continue
        synonym = get_synonym(original)
        if synonym:
            new_tokens[idx] = synonym

    return " ".join(new_tokens)


def build_balanced_train(train_df: pd.DataFrame) -> pd.DataFrame:
    """Oversample minority class via synonym replacement to match majority size."""
    if "text" not in train_df.columns or "label" not in train_df.columns:
        raise ValueError("train.csv must contain 'text' and 'label' columns.")

    df = train_df.copy()
    df = df.dropna(subset=["text", "label"])
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"])
    df = df[df["label"].isin([0, 1])].copy()
    df["label"] = df["label"].astype(int)
    df["text"] = df["text"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    df = df[df["text"].str.len() > 0].reset_index(drop=True)

    counts = df["label"].value_counts().to_dict()
    if 0 not in counts or 1 not in counts:
        raise ValueError("train.csv must contain both classes (0 and 1).")

    majority_label = 0 if counts[0] >= counts[1] else 1
    minority_label = 1 - majority_label
    target_size = counts[majority_label]
    deficit = target_size - counts[minority_label]

    if deficit <= 0:
        return df.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)

    minority_df = df[df["label"] == minority_label].reset_index(drop=True)
    generated_rows: list[dict[str, object]] = []

    i = 0
    while len(generated_rows) < deficit:
        row = minority_df.iloc[i % len(minority_df)]
        augmented = augment_text(str(row["text"]), replacement_ratio=REPLACEMENT_RATIO)
        generated_rows.append({"text": augmented, "label": int(minority_label)})
        i += 1

    aug_df = pd.DataFrame(generated_rows)
    balanced = pd.concat([df, aug_df], ignore_index=True)
    balanced = balanced.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    return balanced


def main() -> None:
    random.seed(RANDOM_SEED)
    ensure_wordnet()

    project_root = Path(__file__).resolve().parents[2]
    interim_dir = project_root / "data" / "interim"
    train_path = interim_dir / "train.csv"
    out_path = interim_dir / "balanced_train.csv"

    if not train_path.exists():
        raise FileNotFoundError(f"Missing input file: {train_path}")

    train_df = pd.read_csv(train_path)
    balanced_df = build_balanced_train(train_df)
    balanced_df.to_csv(out_path, index=False, encoding="utf-8")

    print("Balanced training set created.")
    print(f"saved_to: {out_path}")
    print(f"rows: {len(balanced_df)}")
    print(f"label_counts: {balanced_df['label'].value_counts().sort_index().to_dict()}")
    print(f"seed: {RANDOM_SEED}, replacement_ratio: {REPLACEMENT_RATIO}")


if __name__ == "__main__":
    main()
