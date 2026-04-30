from dataclasses import dataclass
from pathlib import Path


@dataclass
class BaselineConfig:
    # Paths
    project_root: Path = Path(__file__).resolve().parents[1]
    train_path: Path = project_root / "data" / "interim" / "balanced_train.csv"
    val_path: Path = project_root / "data" / "interim" / "val.csv"
    test_path: Path = project_root / "data" / "interim" / "test.csv"
    checkpoint_dir: Path = project_root / "outputs" / "checkpoints" / "baseline_roberta"
    log_dir: Path = project_root / "outputs" / "logs"

    # Model
    model_name: str = "roberta-base"
    max_length: int = 512
    num_labels: int = 2

    # Hyperparameters (baseline paper aligned)
    train_batch_size: int = 32
    eval_batch_size: int = 64
    learning_rate: float = 2e-5
    epochs: int = 5
    weight_decay: float = 0.01
    random_seed: int = 42


@dataclass
class ImprovedConfig:
    # Paths
    project_root: Path = Path(__file__).resolve().parents[1]
    train_path: Path = project_root / "data" / "interim" / "masked_balanced_train.csv"
    val_path: Path = project_root / "data" / "interim" / "masked_val.csv"
    test_path: Path = project_root / "data" / "interim" / "masked_test.csv"
    checkpoint_dir: Path = project_root / "outputs" / "checkpoints" / "improved_lightweight"
    log_dir: Path = project_root / "outputs" / "logs"

    # Model (C1)
    model_name: str = "distilbert-base-uncased"
    max_length: int = 512
    num_labels: int = 2

    # Hyperparameters (kept comparable to baseline)
    train_batch_size: int = 32
    eval_batch_size: int = 64
    learning_rate: float = 2e-5
    epochs: int = 5
    weight_decay: float = 0.01
    random_seed: int = 42

    # Privacy masking (C2)
    use_privacy_masking: bool = True
    original_text_column: str = "original_text"
    masked_text_column: str = "masked_text"
