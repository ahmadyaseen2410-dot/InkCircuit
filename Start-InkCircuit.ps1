param([int]$Port = 8787)
$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
$Python = Join-Path $Root '.venv\Scripts\python.exe'
$DiagnosisRoot = Join-Path $Root 'diagnosis_module'
$DiagnosisPython = Join-Path $Root 'diagnosis_module\.venv\Scripts\python.exe'
$Ngspice = Join-Path $Root 'diagnosis_module\runtime\ngspice-47\Spice64\bin\ngspice_con.exe'
foreach ($Path in @($Python, $DiagnosisPython, $Ngspice)) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { throw "Required bundled runtime file missing: $Path. Run Install-Dependencies.ps1." }
}
if (Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue) {
    throw "Port $Port is already in use."
}
$Cache = Join-Path $Root '.cache'
$Temp = Join-Path $Root 'temp'
$Logs = Join-Path $Root 'logs'
New-Item -ItemType Directory -Force -Path $Cache, $Temp, $Logs, (Join-Path $DiagnosisRoot '.runtime') | Out-Null
$env:INKCIRCUIT_DIAGNOSIS_ROOT = $DiagnosisRoot
$env:INKCIRCUIT_DIAGNOSIS_PYTHON = $DiagnosisPython
$env:INKCIRCUIT_DIAGNOSIS_RUNTIME = Join-Path $DiagnosisRoot '.runtime'
$env:NGSPICE_EXE = $Ngspice
$env:TORCH_HOME = Join-Path $Cache 'torch'
$env:XDG_CACHE_HOME = $Cache
$env:YOLO_CONFIG_DIR = Join-Path $Cache 'ultralytics'
$env:TEMP = $Temp
$env:TMP = $Temp
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PATH = (Split-Path -Parent $Ngspice) + ';' + $env:PATH
Set-Location -LiteralPath $Root
& $Python (Join-Path $Root 'inkcircuit_web\launch_isolated.py') --host 127.0.0.1 --port $Port --root $Root
exit $LASTEXITCODE
