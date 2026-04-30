param(
    [string]$PythonExe = ".\venv\Scripts\python.exe",
    [string]$ModelName = "distilbert-base-uncased",
    [switch]$SkipMasking
)

if (-not (Test-Path $PythonExe)) {
    Write-Error "Python executable not found at: $PythonExe"
    exit 1
}

$scriptPath = "src/train/train_improved.py"
 $maskScriptPath = "src/data/privacy_masking.py"
if (-not (Test-Path $scriptPath)) {
    Write-Error "Training script not found at: $scriptPath"
    exit 1
}
if (-not (Test-Path $maskScriptPath)) {
    Write-Error "Masking script not found at: $maskScriptPath"
    exit 1
}

if (-not $SkipMasking) {
    Write-Host "Applying privacy masking (C2) before training..."
    & $PythonExe $maskScriptPath
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Privacy masking failed."
        exit $LASTEXITCODE
    }
}

Write-Host "Starting C1 training with model: $ModelName"
& $PythonExe $scriptPath --model-name $ModelName
if ($LASTEXITCODE -ne 0) {
    Write-Error "Training failed."
    exit $LASTEXITCODE
}

Write-Host "C1 training finished successfully."
