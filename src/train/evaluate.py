import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BaselineConfig
from src.models.baseline_roberta import build_model, build_tokenizer
from src.train.train_baseline import EmailDataset, read_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate baseline RoBERTa checkpoint.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Checkpoint directory path. Defaults to outputs/checkpoints/baseline_roberta/best",
    )
    parser.add_argument("--test-path", type=str, default=None, help="Path to test CSV.")
    parser.add_argument("--eval-batch-size", type=int, default=None, help="Evaluation batch size.")
    return parser.parse_args()


def evaluate_with_probs(model, dataloader, device) -> dict:
    model.eval()
    losses = []
    labels = []
    preds = []
    probs = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            y = batch["labels"].to(device)

            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=y)
            losses.append(out.loss.item())

            logits = out.logits
            batch_probs = torch.softmax(logits, dim=1)[:, 1]
            batch_preds = torch.argmax(logits, dim=1)

            labels.extend(y.cpu().numpy().tolist())
            preds.extend(batch_preds.cpu().numpy().tolist())
            probs.extend(batch_probs.cpu().numpy().tolist())

    labels_np = np.array(labels)
    preds_np = np.array(preds)
    probs_np = np.array(probs)

    fpr, tpr, _ = roc_curve(labels_np, probs_np)
    roc_auc = auc(fpr, tpr)
    cm = confusion_matrix(labels_np, preds_np)

    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "accuracy": float(accuracy_score(labels_np, preds_np)),
        "precision": float(precision_score(labels_np, preds_np, zero_division=0)),
        "recall": float(recall_score(labels_np, preds_np, zero_division=0)),
        "f1": float(f1_score(labels_np, preds_np, zero_division=0)),
        "roc_auc": float(roc_auc),
        "confusion_matrix": cm.tolist(),
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
    }


def plot_confusion_matrix(cm: np.ndarray, out_path: Path) -> None:
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Legitimate (0)", "Phishing (1)"],
        yticklabels=["Legitimate (0)", "Phishing (1)"],
    )
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title("Baseline RoBERTa - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_roc_curve(fpr: np.ndarray, tpr: np.ndarray, roc_auc: float, out_path: Path) -> None:
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"ROC (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Baseline RoBERTa - ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def find_latest_history(log_dir: Path) -> Path | None:
    files = sorted(log_dir.glob("baseline_train_history_*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0] if files else None


def plot_training_curves(history_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history_df["epoch"], history_df["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(history_df["epoch"], history_df["val_loss"], marker="o", label="Val Loss")
    axes[0].set_title("Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(history_df["epoch"], history_df["val_accuracy"], marker="o", label="Val Accuracy")
    axes[1].plot(history_df["epoch"], history_df["val_f1"], marker="o", label="Val F1")
    axes[1].set_title("Validation Metrics Curves")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def write_report_md(metrics: dict, report_path: Path, cm_path: Path, roc_path: Path, curves_path: Path | None) -> None:
    lines = [
        "# Baseline RoBERTa Evaluation Report",
        "",
        "## Test Metrics",
        f"- Loss: {metrics['loss']:.4f}",
        f"- Accuracy: {metrics['accuracy']:.4f}",
        f"- Precision: {metrics['precision']:.4f}",
        f"- Recall: {metrics['recall']:.4f}",
        f"- F1-score: {metrics['f1']:.4f}",
        f"- ROC-AUC: {metrics['roc_auc']:.4f}",
        "",
        "## Confusion Matrix",
        f"- Figure: `{cm_path}`",
        "",
        "## ROC Curve",
        f"- Figure: `{roc_path}`",
    ]
    if curves_path is not None:
        lines.extend(
            [
                "",
                "## Training/Validation Curves",
                f"- Figure: `{curves_path}`",
            ]
        )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    cfg = BaselineConfig()

    checkpoint_path = Path(args.checkpoint) if args.checkpoint else (cfg.checkpoint_dir / "best")
    test_path = Path(args.test_path) if args.test_path else cfg.test_path
    eval_batch_size = args.eval_batch_size if args.eval_batch_size else cfg.eval_batch_size

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    cfg.log_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = cfg.project_root / "outputs" / "figures"
    reports_dir = cfg.project_root / "outputs" / "reports"
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    test_df = read_split(test_path)
    tokenizer = build_tokenizer(str(checkpoint_path))
    test_ds = EmailDataset(test_df, tokenizer, cfg.max_length)
    test_loader = DataLoader(test_ds, batch_size=eval_batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"Using GPU for evaluation: {torch.cuda.get_device_name(0)}")
    else:
        print("CUDA unavailable, running evaluation on CPU.")

    model = build_model(str(checkpoint_path), num_labels=cfg.num_labels).to(device)
    metrics = evaluate_with_probs(model, test_loader, device)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cm_path = figures_dir / f"baseline_confusion_matrix_{stamp}.png"
    roc_path = figures_dir / f"baseline_roc_curve_{stamp}.png"
    curves_path = figures_dir / f"baseline_training_curves_{stamp}.png"
    metrics_path = cfg.log_dir / f"baseline_eval_metrics_{stamp}.json"
    report_path = reports_dir / "baseline_results.md"

    cm_np = np.array(metrics["confusion_matrix"])
    plot_confusion_matrix(cm_np, cm_path)
    plot_roc_curve(np.array(metrics["fpr"]), np.array(metrics["tpr"]), metrics["roc_auc"], roc_path)

    latest_history = find_latest_history(cfg.log_dir)
    if latest_history is not None:
        history_df = pd.read_csv(latest_history)
        plot_training_curves(history_df, curves_path)
    else:
        curves_path = None

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    write_report_md(metrics, report_path, cm_path, roc_path, curves_path)

    print("Evaluation complete.")
    print(f"Metrics JSON: {metrics_path}")
    print(f"Confusion matrix plot: {cm_path}")
    print(f"ROC curve plot: {roc_path}")
    if curves_path is not None:
        print(f"Training curves plot: {curves_path}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
