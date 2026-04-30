import argparse
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, auc, confusion_matrix, f1_score, roc_curve
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BaselineConfig, ImprovedConfig
from src.data.metadata_features import add_metadata_features, feature_names
from src.explainability.attention_explainer import explain_top_metadata, explain_with_attention
from src.explainability.lime_explainer import explain_with_lime
from src.explainability.lita import build_lita_hybrid
from src.explainability.transformer_interpret import explain_with_transformers_interpret
from src.models.baseline_roberta import build_model as build_baseline_model
from src.models.baseline_roberta import build_tokenizer as build_baseline_tokenizer
from src.models.fusion_classifier import FusionTransformerClassifier
from src.models.lightweight_transformer import build_model as build_light_model
from src.models.lightweight_transformer import build_tokenizer as build_light_tokenizer


@dataclass
class ExperimentSpec:
    name: str
    train_cmd: list[str]
    model_type: str
    model_name: str
    test_path: Path
    checkpoint_path: Path
    checkpoint_source_path: Path | None = None
    use_masked_text: bool = False
    use_metadata_fusion: bool = False
    intrinsic_explainability: bool = False


class EvalDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_length: int, use_metadata: bool = False) -> None:
        self.texts = df["text"].astype(str).tolist()
        self.labels = df["label"].astype(int).tolist()
        self.use_metadata = use_metadata
        self.metadata = None
        if self.use_metadata:
            self.metadata = df[feature_names()].astype(np.float32).to_numpy()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        row = {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }
        if self.use_metadata:
            row["metadata_feats"] = torch.tensor(self.metadata[idx], dtype=torch.float32)
        return row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run all 6 README ablation experiments and generate final comparisons.")
    parser.add_argument("--run-training", action="store_true", help="Run training commands before evaluation.")
    parser.add_argument("--skip-if-checkpoint-exists", action="store_true", help="Skip training if checkpoint exists.")
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--max-benchmark-samples", type=int, default=300)
    parser.add_argument("--warmup-runs", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=5)
    return parser.parse_args()


def read_eval_split(path: Path, use_masked_text: bool) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}")
    df = pd.read_csv(path)
    text_col = "masked_text" if (use_masked_text and "masked_text" in df.columns) else "text"
    if text_col not in df.columns or "label" not in df.columns:
        raise ValueError(f"{path} must contain '{text_col}' and 'label'.")
    df = df.dropna(subset=[text_col, "label"]).copy()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"])
    df = df[df["label"].isin([0, 1])]
    df["label"] = df["label"].astype(int)
    df["text"] = df[text_col].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    return df


def run_command(cmd: list[str]) -> None:
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)


def build_experiments(epochs: int) -> list[ExperimentSpec]:
    bcfg = BaselineConfig()
    icfg = ImprovedConfig()
    return [
        ExperimentSpec(
            name="1_baseline_roberta_imbalanced",
            train_cmd=[
                "python",
                "src/train/train_baseline.py",
                "--train-path",
                "data/interim/train.csv",
                "--val-path",
                "data/interim/val.csv",
                "--test-path",
                "data/interim/test.csv",
                "--epochs",
                str(epochs),
            ],
            model_type="baseline",
            model_name=bcfg.model_name,
            test_path=bcfg.test_path,
            checkpoint_path=bcfg.project_root / "outputs" / "checkpoints" / "ablation" / "baseline_roberta_imbalanced" / "best",
            checkpoint_source_path=bcfg.checkpoint_dir / "best",
        ),
        ExperimentSpec(
            name="2_baseline_roberta_balanced",
            train_cmd=[
                "python",
                "src/train/train_baseline.py",
                "--train-path",
                "data/interim/balanced_train.csv",
                "--val-path",
                "data/interim/val.csv",
                "--test-path",
                "data/interim/test.csv",
                "--epochs",
                str(epochs),
            ],
            model_type="baseline",
            model_name=bcfg.model_name,
            test_path=bcfg.test_path,
            checkpoint_path=bcfg.project_root / "outputs" / "checkpoints" / "ablation" / "baseline_roberta_balanced" / "best",
            checkpoint_source_path=bcfg.checkpoint_dir / "best",
        ),
        ExperimentSpec(
            name="3_lightweight_text_only",
            train_cmd=[
                "python",
                "src/train/train_improved.py",
                "--model-name",
                icfg.model_name,
                "--train-path",
                "data/interim/balanced_train.csv",
                "--val-path",
                "data/interim/val.csv",
                "--test-path",
                "data/interim/test.csv",
                "--disable-privacy-masking",
                "--epochs",
                str(epochs),
            ],
            model_type="lightweight",
            model_name=icfg.model_name,
            test_path=icfg.project_root / "data" / "interim" / "test.csv",
            checkpoint_path=icfg.project_root / "outputs" / "checkpoints" / "ablation" / "lightweight_text_only" / "best",
            checkpoint_source_path=icfg.checkpoint_dir / "best",
        ),
        ExperimentSpec(
            name="4_lightweight_plus_privacy_masking",
            train_cmd=[
                "python",
                "src/data/privacy_masking.py",
            ],
            model_type="lightweight",
            model_name=icfg.model_name,
            test_path=icfg.test_path,
            checkpoint_path=icfg.project_root / "outputs" / "checkpoints" / "ablation" / "lightweight_plus_privacy_masking" / "best",
            checkpoint_source_path=icfg.checkpoint_dir / "best",
            use_masked_text=True,
        ),
        ExperimentSpec(
            name="5_lightweight_plus_metadata_fusion",
            train_cmd=[
                "python",
                "src/train/train_improved_fusion.py",
                "--model-name",
                icfg.model_name,
                "--epochs",
                str(epochs),
            ],
            model_type="fusion",
            model_name=icfg.model_name,
            test_path=icfg.test_path,
            checkpoint_path=icfg.project_root / "outputs" / "checkpoints" / "ablation" / "lightweight_plus_metadata_fusion" / "best_fusion.pt",
            checkpoint_source_path=icfg.checkpoint_dir / "best_fusion.pt",
            use_masked_text=True,
            use_metadata_fusion=True,
        ),
        ExperimentSpec(
            name="6_final_improved_with_intrinsic_explainability",
            train_cmd=[],
            model_type="fusion",
            model_name=icfg.model_name,
            test_path=icfg.test_path,
            checkpoint_path=icfg.project_root / "outputs" / "checkpoints" / "ablation" / "final_improved_with_intrinsic_explainability" / "best_fusion.pt",
            checkpoint_source_path=icfg.project_root / "outputs" / "checkpoints" / "ablation" / "lightweight_plus_metadata_fusion" / "best_fusion.pt",
            use_masked_text=True,
            use_metadata_fusion=True,
            intrinsic_explainability=True,
        ),
    ]


def maybe_prepare_checkpoints(spec: ExperimentSpec) -> None:
    # Keep each experiment checkpoint isolated by copying to dedicated ablation paths.
    src = spec.checkpoint_source_path
    dst = spec.checkpoint_path
    if src is not None and src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["powershell", "-Command", f"Copy-Item -Recurse -Force '{src}' '{dst}'"], check=True)
    if spec.name == "4_lightweight_plus_privacy_masking":
        # Run the masked training after masking.
        run_command(
            [
                "python",
                "src/train/train_improved.py",
                "--model-name",
                spec.model_name,
                "--train-path",
                "data/interim/masked_balanced_train.csv",
                "--val-path",
                "data/interim/masked_val.csv",
                "--test-path",
                "data/interim/masked_test.csv",
            ]
        )
        src = PROJECT_ROOT / "outputs" / "checkpoints" / "improved_lightweight" / "best"
        dst.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["powershell", "-Command", f"Copy-Item -Recurse -Force '{src}' '{dst}'"], check=True)
    if spec.name == "5_lightweight_plus_metadata_fusion":
        src = PROJECT_ROOT / "outputs" / "checkpoints" / "improved_lightweight" / "best_fusion.pt"
        dst.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["powershell", "-Command", f"Copy-Item -Recurse -Force '{src}' '{dst}'"], check=True)
    if spec.name == "6_final_improved_with_intrinsic_explainability":
        src = spec.checkpoint_source_path
        if src is not None and src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["powershell", "-Command", f"Copy-Item -Recurse -Force '{src}' '{dst}'"], check=True)


def _measure_lita_overhead_ms(model, tokenizer, texts: list[str], device, max_length: int) -> float:
    if not texts:
        return 0.0
    durations = []
    for text in texts:
        t0 = time.perf_counter()
        lime_result = explain_with_lime(
            text=text,
            model=model,
            tokenizer=tokenizer,
            device=device,
            max_length=max_length,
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
        _ = build_lita_hybrid(
            lime_word_scores=lime_result["word_scores"],
            transformer_token_scores=ti_result["token_scores"],
            alpha=0.5,
            top_k=15,
        )
        t1 = time.perf_counter()
        durations.append((t1 - t0) * 1000.0)
    return float(np.mean(durations))


def evaluate_model(spec: ExperimentSpec, batch_size: int, max_benchmark_samples: int, warmup_runs: int) -> dict:
    icfg = ImprovedConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = psutil.Process()

    df = read_eval_split(spec.test_path, use_masked_text=spec.use_masked_text)
    if spec.use_metadata_fusion:
        df = add_metadata_features(df, text_column="text")
    bench_df = df.head(max_benchmark_samples).copy() if max_benchmark_samples > 0 else df

    if spec.model_type == "baseline":
        tokenizer = build_baseline_tokenizer(str(spec.checkpoint_path))
        model = build_baseline_model(str(spec.checkpoint_path), num_labels=2).to(device)
    elif spec.model_type == "lightweight":
        tokenizer = build_light_tokenizer(str(spec.checkpoint_path))
        model = build_light_model(str(spec.checkpoint_path), num_labels=2).to(device)
    else:
        tokenizer = build_light_tokenizer(spec.model_name)
        model = FusionTransformerClassifier(
            model_name=spec.model_name,
            metadata_dim=len(feature_names()),
            num_labels=2,
        ).to(device)
        model.load_state_dict(torch.load(spec.checkpoint_path, map_location=device))

    model.eval()
    ds = EvalDataset(df, tokenizer, icfg.max_length, use_metadata=spec.use_metadata_fusion)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False)

    y_true = []
    y_pred = []
    y_prob = []

    with torch.no_grad():
        for batch in dl:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            if spec.use_metadata_fusion:
                metadata = batch["metadata_feats"].to(device)
                out = model(input_ids=input_ids, attention_mask=attention_mask, metadata_feats=metadata)
                logits = out["logits"]
            else:
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = out.logits
            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = torch.argmax(logits, dim=1)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())
            y_prob.extend(probs.cpu().tolist())

    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    fpr, tpr, _ = roc_curve(np.array(y_true), np.array(y_prob))
    roc_auc = float(auc(fpr, tpr))
    cm = confusion_matrix(y_true, y_pred)

    # Deployment metrics benchmark
    latencies = []
    explain_overheads = []
    peak_mem = proc.memory_info().rss / (1024 * 1024)
    bench_ds = EvalDataset(bench_df, tokenizer, icfg.max_length, use_metadata=spec.use_metadata_fusion)
    bench_dl = DataLoader(bench_ds, batch_size=batch_size, shuffle=False)

    with torch.no_grad():
        for i, batch in enumerate(bench_dl):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            metadata = batch.get("metadata_feats")
            if metadata is not None:
                metadata = metadata.to(device)

            for _ in range(warmup_runs if i == 0 else 0):
                if spec.use_metadata_fusion:
                    _ = model(input_ids=input_ids, attention_mask=attention_mask, metadata_feats=metadata)
                else:
                    _ = model(input_ids=input_ids, attention_mask=attention_mask)

            t0 = time.perf_counter()
            if spec.use_metadata_fusion:
                model_out = model(input_ids=input_ids, attention_mask=attention_mask, metadata_feats=metadata)
            else:
                model_out = model(input_ids=input_ids, attention_mask=attention_mask)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            lat_per_email = (t1 - t0) * 1000.0 / max(1, input_ids.shape[0])
            latencies.extend([lat_per_email] * input_ids.shape[0])

            e0 = time.perf_counter()
            if spec.intrinsic_explainability and spec.use_metadata_fusion:
                explain_with_attention(model_out, input_ids=input_ids, tokenizer=tokenizer, top_k=8)
                explain_top_metadata(metadata, feature_names(), top_k=3)
            if device.type == "cuda":
                torch.cuda.synchronize()
            e1 = time.perf_counter()
            overhead_per_email = (e1 - e0) * 1000.0 / max(1, input_ids.shape[0])
            explain_overheads.extend([overhead_per_email] * input_ids.shape[0])

            peak_mem = max(peak_mem, proc.memory_info().rss / (1024 * 1024))

    avg_latency = float(np.mean(latencies)) if latencies else math.nan
    avg_explain = float(np.mean(explain_overheads)) if explain_overheads else 0.0
    throughput = float(1000.0 / avg_latency) if avg_latency > 0 else 0.0

    # For baseline experiments, measure real LITA overhead on a small subset for fair comparison.
    if spec.model_type == "baseline":
        lita_sample_texts = bench_df["text"].head(min(8, len(bench_df))).astype(str).tolist()
        avg_explain = _measure_lita_overhead_ms(
            model=model,
            tokenizer=tokenizer,
            texts=lita_sample_texts,
            device=device,
            max_length=icfg.max_length,
        )

    return {
        "experiment": spec.name,
        "accuracy": acc,
        "f1": f1,
        "auc": roc_auc,
        "latency_ms": avg_latency,
        "throughput_emails_sec": throughput,
        "memory_mb": float(peak_mem),
        "explainability_overhead_ms": avg_explain,
        "confusion_matrix": cm.tolist(),
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
    }


def plot_comparison_table(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(16, 0.8 + 0.55 * len(df)))
    ax.axis("off")
    show = df.copy()
    for col in show.columns:
        if show[col].dtype.kind in "f":
            show[col] = show[col].map(lambda x: f"{x:.4f}")
    tbl = ax.table(cellText=show.values, colLabels=show.columns, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def plot_confusion_matrices(results: list[dict], out_path: Path) -> None:
    baseline = next(r for r in results if r["experiment"] == "2_baseline_roberta_balanced")
    improved = next(r for r in results if r["experiment"] == "6_final_improved_with_intrinsic_explainability")
    cms = [np.array(baseline["confusion_matrix"]), np.array(improved["confusion_matrix"])]
    titles = ["Baseline RoBERTa + LITA path", "Final Improved Fusion + Intrinsic Explainability"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for i, ax in enumerate(axes):
        sns.heatmap(cms[i], annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False)
        ax.set_title(titles[i])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def plot_roc_curves(results: list[dict], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    for r in results:
        ax.plot(r["fpr"], r["tpr"], label=f"{r['experiment']} (AUC={r['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves Across 6 Ablation Experiments")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def plot_baseline_vs_improved_bar(results: list[dict], out_path: Path) -> None:
    baseline = next(r for r in results if r["experiment"] == "2_baseline_roberta_balanced")
    improved = next(r for r in results if r["experiment"] == "6_final_improved_with_intrinsic_explainability")

    metrics = ["accuracy", "f1", "auc", "throughput_emails_sec"]
    x = np.arange(len(metrics))
    width = 0.36
    bvals = [baseline[m] for m in metrics]
    ivals = [improved[m] for m in metrics]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, bvals, width=width, label="Baseline")
    ax.bar(x + width / 2, ivals, width=width, label="Improved")
    ax.set_xticks(x)
    ax.set_xticklabels(["Accuracy", "F1", "AUC", "Throughput"])
    ax.set_title("Baseline vs Improved System Comparison")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def _df_to_markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                vals.append(f"{v:.4f}")
            else:
                vals.append(str(v))
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep, *rows])


def write_markdown_report(results_df: pd.DataFrame, out_path: Path, assets: dict[str, Path]) -> None:
    lines = [
        "# Final Experiment Comparison Report",
        "",
        "Experiments included:",
        "1) Baseline RoBERTa (imbalanced)",
        "2) Baseline RoBERTa (balanced)",
        "3) Lightweight transformer (text only)",
        "4) Lightweight transformer + privacy masking",
        "5) Lightweight transformer + metadata fusion",
        "6) Final improved model + intrinsic explanation + deployment metrics",
        "",
        "## Comparison artifacts",
        f"- Comparison table image: `{assets['table_png']}`",
        f"- Confusion matrices image: `{assets['cm_png']}`",
        f"- ROC curves image: `{assets['roc_png']}`",
        f"- Baseline vs improved bar chart: `{assets['bar_png']}`",
        f"- Raw CSV: `{assets['csv']}`",
        "",
        "## Numeric snapshot",
        _df_to_markdown_table(results_df),
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_reports = PROJECT_ROOT / "outputs" / "reports"
    output_figures = PROJECT_ROOT / "outputs" / "figures"
    output_reports.mkdir(parents=True, exist_ok=True)
    output_figures.mkdir(parents=True, exist_ok=True)

    experiments = build_experiments(epochs=args.epochs)

    if args.run_training:
        for spec in experiments:
            should_skip = args.skip_if_checkpoint_exists and spec.checkpoint_path.exists()
            if should_skip:
                print(f"Skipping training for {spec.name}, checkpoint exists.")
                continue
            if spec.train_cmd:
                run_command(spec.train_cmd)
            maybe_prepare_checkpoints(spec)
            if not spec.checkpoint_path.exists():
                print(f"Warning: expected checkpoint not found after training: {spec.checkpoint_path}")

    all_results = []
    for spec in experiments:
        if not spec.checkpoint_path.exists() and spec.checkpoint_source_path is not None and spec.checkpoint_source_path.exists():
            maybe_prepare_checkpoints(spec)
        if not spec.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint missing for {spec.name}: {spec.checkpoint_path}. "
                "Run with --run-training or train this experiment first."
            )
        metrics = evaluate_model(
            spec=spec,
            batch_size=args.eval_batch_size,
            max_benchmark_samples=args.max_benchmark_samples,
            warmup_runs=args.warmup_runs,
        )
        all_results.append(metrics)
        print(f"Evaluated: {spec.name} | acc={metrics['accuracy']:.4f}, f1={metrics['f1']:.4f}, auc={metrics['auc']:.4f}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_json = output_reports / f"all_experiments_metrics_{stamp}.json"
    results_csv = output_reports / f"all_experiments_metrics_{stamp}.csv"
    table_png = output_figures / f"final_comparison_table_{stamp}.png"
    cm_png = output_figures / f"baseline_vs_improved_confusion_{stamp}.png"
    roc_png = output_figures / f"all_experiments_roc_{stamp}.png"
    bar_png = output_figures / f"baseline_vs_improved_bar_{stamp}.png"
    report_md = output_reports / "improved_results.md"

    with open(results_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    df = pd.DataFrame(
        [
            {
                "experiment": r["experiment"],
                "accuracy": r["accuracy"],
                "f1": r["f1"],
                "auc": r["auc"],
                "latency_ms": r["latency_ms"],
                "throughput_emails_sec": r["throughput_emails_sec"],
                "memory_mb": r["memory_mb"],
                "explainability_overhead_ms": r["explainability_overhead_ms"],
            }
            for r in all_results
        ]
    )
    df.to_csv(results_csv, index=False)

    plot_comparison_table(df, table_png)
    plot_confusion_matrices(all_results, cm_png)
    plot_roc_curves(all_results, roc_png)
    plot_baseline_vs_improved_bar(all_results, bar_png)
    write_markdown_report(
        df,
        report_md,
        {
            "table_png": table_png,
            "cm_png": cm_png,
            "roc_png": roc_png,
            "bar_png": bar_png,
            "csv": results_csv,
        },
    )

    print("All experiment evaluations complete.")
    print(f"Saved report: {report_md}")
    print(f"Saved metrics JSON: {results_json}")
    print(f"Saved metrics CSV: {results_csv}")
    print(f"Saved figures: {table_png}, {cm_png}, {roc_png}, {bar_png}")


if __name__ == "__main__":
    main()
