import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ImprovedConfig
from src.data.metadata_features import add_metadata_features, feature_names
from src.explainability.attention_explainer import explain_top_metadata, explain_with_attention
from src.models.fusion_classifier import FusionTransformerClassifier
from src.models.lightweight_transformer import build_tokenizer
from src.train.train_improved_fusion import read_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark improved fusion model deployment metrics (C5).")
    parser.add_argument("--test-path", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to best_fusion.pt")
    parser.add_argument("--model-name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-samples", type=int, default=300)
    parser.add_argument("--warmup-runs", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ImprovedConfig()
    test_path = Path(args.test_path) if args.test_path else cfg.test_path
    ckpt_path = Path(args.checkpoint) if args.checkpoint else (cfg.checkpoint_dir / "best_fusion.pt")

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Fusion checkpoint not found: {ckpt_path}")

    test_df = read_split(test_path, use_privacy_masking=cfg.use_privacy_masking, masked_col=cfg.masked_text_column)
    if args.max_samples > 0:
        test_df = test_df.head(args.max_samples).copy()
    test_df = add_metadata_features(test_df, text_column="text")

    tokenizer = build_tokenizer(args.model_name)
    texts = test_df["text"].astype(str).tolist()
    metadata = torch.tensor(test_df[feature_names()].astype("float32").to_numpy())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FusionTransformerClassifier(
        model_name=args.model_name,
        metadata_dim=len(feature_names()),
        num_labels=cfg.num_labels,
    ).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    proc = psutil.Process()
    peak_mem_mb = proc.memory_info().rss / (1024 * 1024)
    latency_ms = []
    explain_ms = []

    for idx in range(0, len(texts), args.batch_size):
        batch_texts = texts[idx : idx + args.batch_size]
        batch_meta = metadata[idx : idx + args.batch_size].to(device)
        enc = tokenizer(
            batch_texts,
            truncation=True,
            padding=True,
            max_length=cfg.max_length,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)

        with torch.no_grad():
            for _ in range(args.warmup_runs if idx == 0 else 0):
                _ = model(input_ids=input_ids, attention_mask=attention_mask, metadata_feats=batch_meta)

            t0 = time.perf_counter()
            out = model(input_ids=input_ids, attention_mask=attention_mask, metadata_feats=batch_meta)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            e0 = time.perf_counter()
            _ = explain_with_attention(out, input_ids, tokenizer=tokenizer, top_k=8)
            _ = explain_top_metadata(batch_meta, feature_names(), top_k=3)
            if device.type == "cuda":
                torch.cuda.synchronize()
            e1 = time.perf_counter()

        batch_latency = (t1 - t0) * 1000.0 / max(1, len(batch_texts))
        batch_explain = (e1 - e0) * 1000.0 / max(1, len(batch_texts))
        latency_ms.extend([batch_latency] * len(batch_texts))
        explain_ms.extend([batch_explain] * len(batch_texts))

        current_mb = proc.memory_info().rss / (1024 * 1024)
        peak_mem_mb = max(peak_mem_mb, current_mb)

    avg_latency = float(sum(latency_ms) / max(1, len(latency_ms)))
    avg_explain_overhead = float(sum(explain_ms) / max(1, len(explain_ms)))
    throughput = float(1000.0 / avg_latency) if avg_latency > 0 else 0.0

    results = {
        "samples": len(texts),
        "avg_inference_latency_ms_per_email": avg_latency,
        "throughput_emails_per_sec": throughput,
        "peak_memory_mb": float(peak_mem_mb),
        "avg_explanation_overhead_ms_per_email": avg_explain_overhead,
        "device": device.type,
        "model_name": args.model_name,
    }

    out_dir = cfg.project_root / "outputs" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"improved_deployment_metrics_{stamp}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Deployment benchmark complete.")
    print(json.dumps(results, indent=2))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
