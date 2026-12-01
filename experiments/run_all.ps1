# Run every pipeline script in the project, in a safe order, with a full log.
#   1. Back up all result folders (retraining overwrites them).
#   2. Non-destructive checks and evaluations on existing checkpoints.
#   3. Retraining: thesis pipeline (5 models, 70/15/15) and MobileNetV3 attention study, then TFLite export.
# Usage:  powershell -ExecutionPolicy Bypass -File experiments\run_all.ps1
$ErrorActionPreference = "Continue"
Set-Location E:\FYP
$env:TF_CPP_MIN_LOG_LEVEL = "2"
$env:PYTHONUNBUFFERED = "1"
$py = "E:\FYP\.venv\Scripts\python.exe"
$ts = Get-Date -Format "yyyyMMdd_HHmmss"
New-Item -ItemType Directory -Force logs | Out-Null
$log = "logs\run_all_$ts.log"
$summary = @()

function Run-Step($name, [string[]]$cmdArgs) {
    $t0 = Get-Date
    "`n========== [$((Get-Date).ToString('HH:mm:ss'))] $name : python $($cmdArgs -join ' ')" | Tee-Object -FilePath $log -Append
    & $py @cmdArgs 2>&1 | Where-Object { $_ -notmatch 'oneDNN custom operations|cpu_feature_guard|rebuild TensorFlow' } |
        ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append | Out-Null
    $code = $LASTEXITCODE
    $secs = [int]((Get-Date) - $t0).TotalSeconds
    "---------- $name finished: exit=$code, ${secs}s" | Tee-Object -FilePath $log -Append
    $script:summary += [pscustomobject]@{ Step = $name; ExitCode = $code; Seconds = $secs }
}

# ---- 1. backup
$bk = "backups\pre_rerun_$ts"
foreach ($d in "ore_classification_results", "results", "saved_models", "reports", "outputs") {
    if (Test-Path $d) { robocopy $d "$bk\$d" /E /NFL /NDL /NJH /NJS /NP | Out-Null }
}
"Backup written to $bk" | Tee-Object -FilePath $log -Append

# ---- 2. non-destructive
Run-Step "Dataset integrity tests" @("tests\test_dataset.py", "-v")
Run-Step "Project integrity smoke test" @("verify_project_integrity.py")
Run-Step "Split preparation check (no recreate)" @("data_utils.py")
Run-Step "Grad-CAM module self-test" @("gradcam.py")
foreach ($v in "baseline", "se", "eca", "cbam") { Run-Step "Evaluate MobileNetV3 $v (existing checkpoint)" @("evaluate.py", "--model", $v) }
Run-Step "Uncertainty / OOD evaluation" @("evaluate_uncertainty.py")
Run-Step "Attention comparison table" @("compare_models.py")
Run-Step "Batch prediction on test folder" @("batch_predict.py")

# ---- 3. retraining
Run-Step "RETRAIN thesis pipeline: 5 models on 70/15/15" @("run_full_comparison_experiments.py")
Run-Step "RETRAIN MobileNetV3 attention study (4 variants)" @("train.py", "--attention", "all")
Run-Step "TFLite export and quantisation benchmark" @("tflite_export.py")
Run-Step "Attention comparison table (after retrain)" @("compare_models.py")

$summary | Format-Table -AutoSize | Out-String | Tee-Object -FilePath $log -Append
$summary | Export-Csv "logs\run_all_${ts}_summary.csv" -NoTypeInformation
"LOG: $log"
