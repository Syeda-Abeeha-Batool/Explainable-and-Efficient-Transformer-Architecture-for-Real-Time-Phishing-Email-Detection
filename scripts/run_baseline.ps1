param(
  [string]$TrainPath = "data/interim/balanced_train.csv",
  [string]$ValPath = "data/interim/val.csv",
  [string]$TestPath = "data/interim/test.csv",
  [int]$Epochs = 5
)

if (Test-Path ".venv\Scripts\python.exe") {
  & ".venv\Scripts\python.exe" "src/train/train_baseline.py" `
    --train-path $TrainPath `
    --val-path $ValPath `
    --test-path $TestPath `
    --epochs $Epochs
} elseif (Test-Path "venv\Scripts\python.exe") {
  & "venv\Scripts\python.exe" "src/train/train_baseline.py" `
    --train-path $TrainPath `
    --val-path $ValPath `
    --test-path $TestPath `
    --epochs $Epochs
} else {
  Write-Host "No virtual environment found (.venv or venv)."
  Write-Host "Run: python -m venv .venv"
  exit 1
}
