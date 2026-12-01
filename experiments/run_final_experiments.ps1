# Long experiments for the thesis, run one after another (never in parallel: the laptop runs out of RAM).
# Start detached so it survives the editor/agent session:
#   Start-Process powershell -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File E:\FYP\experiments\run_final_experiments.ps1" -WindowStyle Hidden
$ErrorActionPreference = "Continue"
Set-Location E:\FYP
$env:TF_CPP_MIN_LOG_LEVEL = "2"
$env:PYTHONUNBUFFERED = "1"
$py = "E:\FYP\.venv\Scripts\python.exe"
$ts = Get-Date -Format "yyyyMMdd_HHmmss"
$status = "logs\final_experiments_status.txt"
"started $ts" | Set-Content $status

function Run-Step($name, $log, [string[]]$cmdArgs) {
    "$(Get-Date -Format HH:mm:ss) START $name" | Add-Content $status
    & $py @cmdArgs *> $log
    "$(Get-Date -Format HH:mm:ss) END   $name exit=$LASTEXITCODE" | Add-Content $status
}

# 1. Calibration + robustness with the new JPEG / resolution conditions (19 conditions, 5 models)
Run-Step "calibration_robustness" "logs\final_1_calib_robust_$ts.log" @("experiments\run_calibration_robustness.py")

# 2. Ore-focusing experiment + MobileNetV3 attention study on the same split (detailed notebook, real settings)
Run-Step "focus_notebook_full" "logs\final_2_focus_notebook_$ts.log" @("experiments\smoke_test_notebook.py", "colab\Ore_Classification_Detailed_Colab.ipynb", "--full")

# 3. Reproducibility: retrain the five thesis models (results folder is backed up in backups\pre_rerun_20261201_153425)
Run-Step "retrain_thesis_models" "logs\final_3_retrain_$ts.log" @("run_full_comparison_experiments.py")

"ALL DONE $(Get-Date -Format HH:mm:ss)" | Add-Content $status
