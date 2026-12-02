# Second batch of review experiments (after run_review_experiments.ps1 has finished): ablation of the preprocessing
# fix and the two-phase training for EfficientNetB0, then the unknown-input test of the main models.
$ErrorActionPreference = "Continue"
Set-Location E:\FYP
$env:TF_CPP_MIN_LOG_LEVEL = "2"
$env:PYTHONUNBUFFERED = "1"
$py = "E:\FYP\.venv\Scripts\python.exe"
$status = "logs\review_experiments_status.txt"
# wait for the first batch to finish (never run two trainings at once: 16 GB RAM)
while (-not (Select-String -Path $status -Pattern "ALL DONE" -Quiet)) { Start-Sleep -Seconds 20 }
$ts = Get-Date -Format "yyyyMMdd_HHmmss"
"batch 2 started $ts" | Add-Content $status
foreach ($cfg in "abl_bug2", "abl_fix1", "abl_bug1") {
    "$(Get-Date -Format HH:mm:ss) START EfficientNetB0_$cfg" | Add-Content $status
    & $py experiments\review_experiments.py EfficientNetB0 $cfg *> "logs\review_EfficientNetB0_$cfg`_$ts.log"
    "$(Get-Date -Format HH:mm:ss) END   EfficientNetB0_$cfg exit=$LASTEXITCODE" | Add-Content $status
}
"$(Get-Date -Format HH:mm:ss) START ood_main_models" | Add-Content $status
& $py experiments\ood_main_models.py *> "logs\review_ood_$ts.log"
"$(Get-Date -Format HH:mm:ss) END   ood_main_models exit=$LASTEXITCODE" | Add-Content $status
"BATCH 2 DONE $(Get-Date -Format HH:mm:ss)" | Add-Content $status
