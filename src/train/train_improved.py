import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ImprovedConfig
from src.models.lightweight_transformer import build_model, build_tokenizer
from src.utils.seed import set_seed


class EmailDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_length: int) -> None:
        self.texts = df["text"].astype(str).tolist()
        self.labels = df["label"].astype(int).tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        text = self.texts[idx]
        label = self.labels[idx]
        enc = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
        }


def read_split(path: Path, use_privacy_masking: bool = True, masked_col: str = "masked_text") -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset file: {path}")

    df = pd.read_csv(path)
    if "label" not in df.columns:
        raise ValueError(f"{path} must contain 'label' column.")

    text_col = masked_col if (use_privacy_masking and masked_col in df.columns) else "text"
    if text_col not in df.columns:
        raise ValueError(f"{path} must contain '{text_col}' column when privacy masking is enabled.")

    df = df.dropna(subset=[text_col, "label"]).copy()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"])
    df = df[df["label"].isin([0, 1])]
    df["label"] = df["label"].astype(int)
    df["text"] = df[text_col].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    return df


def evaluate(model, dataloader, device) -> dict:
    model.eval()
    losses = []
    preds = []
    labels = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            y = batch["labels"].to(device)

            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=y)
            losses.append(out.loss.item())
            batch_preds = torch.argmax(out.logits, dim=1)

            preds.extend(batch_preds.cpu().numpy().tolist())
            labels.extend(y.cpu().numpy().tolist())

    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
    }


def train_one_epoch(model, dataloader, optimizer, device) -> float:
    model.train()
    losses = []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        y = batch["labels"].to(device)

        optimizer.zero_grad()
        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=y)
        loss = out.loss
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

    return float(np.mean(losses)) if losses else 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train lightweight transformer phishing classifier (C1).")
    parser.add_argument("--model-name", type=str, default=None, help="HF model id, e.g. distilbert-base-uncased")
    parser.add_argument("--train-path", type=str, default=None, help="Path to training CSV")
    parser.add_argument("--val-path", type=str, default=None, help="Path to validation CSV")
    parser.add_argument("--test-path", type=str, default=None, help="Path to test CSV")
    parser.add_argument("--epochs", type=int, default=None, help="Training epochs")
    parser.add_argument("--train-batch-size", type=int, default=None, help="Train batch size")
    parser.add_argument("--eval-batch-size", type=int, default=None, help="Eval batch size")
    parser.add_argument("--learning-rate", type=float, default=None, help="Learning rate")
    parser.add_argument(
        "--disable-privacy-masking",
        action="store_true",
        help="If set, read raw 'text' column instead of masked_text.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ImprovedConfig()

    if args.model_name:
        cfg.model_name = args.model_name
    if args.train_path:
        cfg.train_path = Path(args.train_path)
    if args.val_path:
        cfg.val_path = Path(args.val_path)
    if args.test_path:
        cfg.test_path = Path(args.test_path)
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.train_batch_size is not None:
        cfg.train_batch_size = args.train_batch_size
    if args.eval_batch_size is not None:
        cfg.eval_batch_size = args.eval_batch_size
    if args.learning_rate is not None:
        cfg.learning_rate = args.learning_rate

    set_seed(cfg.random_seed)

    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    cfg.log_dir.mkdir(parents=True, exist_ok=True)

    use_masking = cfg.use_privacy_masking and (not args.disable_privacy_masking)
    train_df = read_split(cfg.train_path, use_privacy_masking=use_masking, masked_col=cfg.masked_text_column)
    val_df = read_split(cfg.val_path, use_privacy_masking=use_masking, masked_col=cfg.masked_text_column)
    test_df = read_split(cfg.test_path, use_privacy_masking=use_masking, masked_col=cfg.masked_text_column)

    tokenizer = build_tokenizer(cfg.model_name)
    train_ds = EmailDataset(train_df, tokenizer, cfg.max_length)
    val_ds = EmailDataset(val_df, tokenizer, cfg.max_length)
    test_ds = EmailDataset(test_df, tokenizer, cfg.max_length)

    train_loader = DataLoader(train_ds, batch_size=cfg.train_batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.eval_batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.eval_batch_size, shuffle=False)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("CUDA not available. Falling back to CPU.")

    model = build_model(cfg.model_name, num_labels=cfg.num_labels).to(device)
    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    print(f"Device: {device}")
    print(f"Model: {cfg.model_name}")
    print(f"Privacy masking enabled: {use_masking}")
    print(f"Train rows: {len(train_df)}, Val rows: {len(val_df)}, Test rows: {len(test_df)}")
    print(f"Hyperparameters: epochs={cfg.epochs}, lr={cfg.learning_rate}, train_bs={cfg.train_batch_size}, eval_bs={cfg.eval_batch_size}")

    history = []
    best_val_f1 = -1.0
    best_ckpt_dir = cfg.checkpoint_dir / "best"

    for epoch in range(1, cfg.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_metrics = evaluate(model, val_loader, device)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "val_f1": val_metrics["f1"],
            }
        )

        print(
            f"Epoch {epoch}/{cfg.epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"val_f1={val_metrics['f1']:.4f}"
        )

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            model.save_pretrained(best_ckpt_dir)
            tokenizer.save_pretrained(best_ckpt_dir)

    best_model = build_model(str(best_ckpt_dir), num_labels=cfg.num_labels).to(device)
    test_metrics = evaluate(best_model, test_loader, device)

    print(
        "Test metrics (best checkpoint) | "
        f"loss={test_metrics['loss']:.4f}, acc={test_metrics['accuracy']:.4f}, "
        f"precision={test_metrics['precision']:.4f}, recall={test_metrics['recall']:.4f}, f1={test_metrics['f1']:.4f}"
    )

    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    history_path = cfg.log_dir / f"improved_train_history_{run_stamp}.csv"
    metrics_path = cfg.log_dir / f"improved_metrics_{run_stamp}.json"
    config_path = cfg.log_dir / f"improved_config_{run_stamp}.json"

    pd.DataFrame(history).to_csv(history_path, index=False)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({"test": test_metrics, "best_val_f1": best_val_f1}, f, indent=2)
    with open(config_path, "w", encoding="utf-8") as f:
        serializable_cfg = {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()}
        json.dump(serializable_cfg, f, indent=2)

    print(f"Saved best checkpoint to: {best_ckpt_dir}")
    print(f"Saved training history to: {history_path}")
    print(f"Saved metrics to: {metrics_path}")


if __name__ == "__main__":
    main()
