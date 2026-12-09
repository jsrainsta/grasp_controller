param(
    [string]$InstallRoot = 'E:\medicine_vla',
    [string]$ModelPath,
    [ValidateRange(1, 18)]
    [int]$Limit = 18
)

$ErrorActionPreference = 'Stop'
if (-not $ModelPath) {
    $ModelPath = Join-Path $InstallRoot 'models\latest\smolvla-medarm'
}
$env:HF_HOME = Join-Path $InstallRoot 'hf-cache'
$env:HF_HUB_OFFLINE = '1'
$env:TEMP = Join-Path $InstallRoot 'tmp'
$env:TMP = $env:TEMP
$python = Join-Path $InstallRoot '.venv\Scripts\python.exe'
$backbone = Join-Path $InstallRoot 'models\smolvlm2-4cde9d2'
$replay = Join-Path $PSScriptRoot 'replay_smolvla_local.py'
& $python -B -X utf8 $replay $ModelPath --backbone $backbone --limit $Limit
exit $LASTEXITCODE
