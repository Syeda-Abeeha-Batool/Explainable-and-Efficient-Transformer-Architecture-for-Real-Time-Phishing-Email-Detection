param(
  [string]$Checkpoint = "outputs/checkpoints/baseline_roberta/best",
  [string]$TestPath = "data/interim/test.csv",
  [int]$EvalBatchSize = 64
)

if (Test-Path ".venv\Scripts\python.exe") {
  & ".venv\Scripts\python.exe" "src/train/evaluate.py" `
    --checkpoint $Checkpoint `
    --test-path $TestPath `
    --eval-batch-size $EvalBatchSize
} elseif (Test-Path "venv\Scripts\python.exe") {
  & "venv\Scripts\python.exe" "src/train/evaluate.py" `
    --checkpoint $Checkpoint `
    --test-path $TestPath `
    --eval-batch-size $EvalBatchSize
} else {
  Write-Host "No virtual environment found (.venv or venv)."
  exit 1
}
