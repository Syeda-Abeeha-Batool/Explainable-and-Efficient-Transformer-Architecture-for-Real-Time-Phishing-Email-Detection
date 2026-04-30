from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BaselineConfig
from src.explainability.lime_explainer import explain_with_lime
from src.explainability.lita import build_lita_hybrid
from src.explainability.transformer_interpret import explain_with_transformers_interpret
from src.models.baseline_roberta import build_model, build_tokenizer
from src.train.train_baseline import read_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run baseline explainability (LIME + TI + LITA).")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint path (best baseline).")
    parser.add_argument("--test-path", type=str, default=None, help="Test CSV path.")
    parser.add_argument("--num-samples", type=int, default=2, help="Number of test samples to explain.")
    parser.add_argument(
        "--sample-label",
        type=int,
        choices=[0, 1],
        default=1,
        help="Pick samples from this true label (default: phishing=1).",
    )
    parser.add_argument("--alpha", type=float, default=0.5, help="LITA alpha weight.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sample selection.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = BaselineConfig()

    checkpoint = Path(args.checkpoint) if args.checkpoint else (cfg.checkpoint_dir / "best")
    test_path = Path(args.test_path) if args.test_path else cfg.test_path

    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    df = read_split(test_path)
    df = df[df["label"] == args.sample_label].reset_index(drop=True)
    if len(df) == 0:
        raise ValueError(f"No rows found for sample-label={args.sample_label}")

    random.seed(args.seed)
    num_samples = min(args.num_samples, len(df))
    sample_idxs = random.sample(range(len(df)), k=num_samples)

    tokenizer = build_tokenizer(str(checkpoint))
    model = build_model(str(checkpoint), num_labels=cfg.num_labels)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    output_dir = cfg.project_root / "outputs" / "explainability"
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = output_dir / f"baseline_explanations_{stamp}.json"

    results = []
    for idx in sample_idxs:
        row = df.iloc[idx]
        text = str(row["text"])
        true_label = int(row["label"])

        lime_result = explain_with_lime(
            text=text,
            model=model,
            tokenizer=tokenizer,
            device=device,
            max_length=cfg.max_length,
            class_names=["legitimate", "phishing"],
            num_features=15,
        )
        ti_result = explain_with_transformers_interpret(
            text=text,
            model=model,
            tokenizer=tokenizer,
            class_names=["legitimate", "phishing"],
            num_features=15,
        )
        lita_result = build_lita_hybrid(
            lime_word_scores=lime_result["word_scores"],
            transformer_token_scores=ti_result["token_scores"],
            alpha=args.alpha,
            top_k=15,
        )

        results.append(
            {
                "sample_index_in_filtered_set": int(idx),
                "true_label": true_label,
                "text_preview": text[:300],
                "lime": lime_result,
                "transformers_interpret": ti_result,
                "lita": lita_result,
            }
        )

    payload = {
        "checkpoint": str(checkpoint),
        "test_path": str(test_path),
        "device": str(device),
        "num_samples": len(results),
        "sample_label": args.sample_label,
        "alpha": args.alpha,
        "results": results,
    }

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("Explainability run complete.")
    print(f"Saved: {out_file}")


if __name__ == "__main__":
    main()
