param(
    [string]$InstallRoot = 'E:\medicine_vla',
    [ValidateRange(1, 100000)]
    [int]$Steps = 400
)

$ErrorActionPreference = 'Stop'
$round = Join-Path $InstallRoot 'grasp_controller_VLA\v0.5'
$training = Join-Path $InstallRoot 'training'
$python = Join-Path $InstallRoot '.venv\Scripts\python.exe'
$env:HF_HOME = Join-Path $InstallRoot 'hf-cache'
$env:HF_HUB_OFFLINE = '1'
$env:TEMP = Join-Path $InstallRoot 'tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force $training | Out-Null
$run = Join-Path $training ('v0.5_' + (Get-Date -Format yyyyMMdd_HHmmss))
Push-Location $round
try {
    [IO.File]::WriteAllLines((Join-Path $round 'model_paths.txt'), @(
        (Join-Path $InstallRoot 'models\latest\smolvla-medarm'),
        (Join-Path $InstallRoot 'models\smolvlm2-4cde9d2')
    ))
    Write-Output "RUN=$run"
    & $python -B -X utf8 -u train_smolvla_staged.py $run --steps $Steps --max-seconds 3600 2>&1 |
        Tee-Object -FilePath "$run.log"
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
