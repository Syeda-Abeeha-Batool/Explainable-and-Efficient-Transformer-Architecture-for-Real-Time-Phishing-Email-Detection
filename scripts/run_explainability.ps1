param(
  [string]$Checkpoint = "outputs/checkpoints/baseline_roberta/best",
  [string]$TestPath = "data/interim/test.csv",
  [int]$NumSamples = 2,
  [int]$SampleLabel = 1,
  [double]$Alpha = 0.5
)

if (Test-Path ".venv\Scripts\python.exe") {
  & ".venv\Scripts\python.exe" "src/explainability/run_explainability.py" `
    --checkpoint $Checkpoint `
    --test-path $TestPath `
    --num-samples $NumSamples `
    --sample-label $SampleLabel `
    --alpha $Alpha
} elseif (Test-Path "venv\Scripts\python.exe") {
  & "venv\Scripts\python.exe" "src/explainability/run_explainability.py" `
    --checkpoint $Checkpoint `
    --test-path $TestPath `
    --num-samples $NumSamples `
    --sample-label $SampleLabel `
    --alpha $Alpha
} else {
  Write-Host "No virtual environment found (.venv or venv)."
  exit 1
}
