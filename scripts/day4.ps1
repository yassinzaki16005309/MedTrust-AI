# One-command Day 4 check. From the repo root run:
#   powershell -ExecutionPolicy Bypass -File scripts\day4.ps1
# Output is also saved to docs\day4_output.txt
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force docs | Out-Null
Start-Transcript -Path docs\day4_output.txt -Force | Out-Null

function Step($name, [scriptblock]$cmd) {
    Write-Host "`n=== $name ===" -ForegroundColor Cyan
    & $cmd
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAILED at: $name (exit code $LASTEXITCODE)" -ForegroundColor Red
        Stop-Transcript | Out-Null
        exit 1
    }
}

& .\.venv\Scripts\Activate.ps1
Step "Install PyTorch (CPU build)" { pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu }
Step "Install other requirements"  { pip install -r requirements.txt }
Step "Create patient-level splits"  { python scripts\make_splits.py }
Step "Unit tests"                   { python -m pytest -q }
Step "Overfit smoke test (a few minutes)" { python scripts\smoke_overfit.py }

Write-Host "`nALL STEPS PASSED. Send me docs\day4_output.txt" -ForegroundColor Green
Stop-Transcript | Out-Null
