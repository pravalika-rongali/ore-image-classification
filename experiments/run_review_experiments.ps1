# Review experiments, one fresh process per configuration, one after another (16 GB RAM: never in parallel).
# Start detached:
#   Start-Process powershell -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File E:\FYP\experiments\run_review_experiments.ps1" -WindowStyle Hidden
$ErrorActionPreference = "Continue"
Set-Location E:\FYP
$env:TF_CPP_MIN_LOG_LEVEL = "2"
$env:PYTHONUNBUFFERED = "1"
$py = "E:\FYP\.venv\Scripts\python.exe"
$ts = Get-Date -Format "yyyyMMdd_HHmmss"
$status = "logs\review_experiments_status.txt"
"started $ts" | Set-Content $status
foreach ($run in @(@("EfficientNetB0", "cw"), @("MobileNetV2", "base"), @("MobileNetV2", "cw"), @("AlexNet", "long"))) {
    $tag = "$($run[0])_$($run[1])"
    "$(Get-Date -Format HH:mm:ss) START $tag" | Add-Content $status
    & $py experiments\review_experiments.py $run[0] $run[1] *> "logs\review_$tag`_$ts.log"
    "$(Get-Date -Format HH:mm:ss) END   $tag exit=$LASTEXITCODE" | Add-Content $status
}
"ALL DONE $(Get-Date -Format HH:mm:ss)" | Add-Content $status
