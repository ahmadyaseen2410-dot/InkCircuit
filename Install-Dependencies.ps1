param([switch]$VerifyOnly)
$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
$PythonHome = Join-Path $Root 'runtime\python39'
$AppPython = Join-Path $Root '.venv\Scripts\python.exe'
$DiagnosisHome = Join-Path $Root 'diagnosis_module\runtime\cpython-3.12-windows-x86_64-none'
$DiagnosisPython = Join-Path $Root 'diagnosis_module\.venv\Scripts\python.exe'
$Ngspice = Join-Path $Root 'diagnosis_module\runtime\ngspice-47\Spice64\bin\ngspice_con.exe'
$Required = @($AppPython, (Join-Path $DiagnosisHome 'python.exe'), $Ngspice,
    (Join-Path $Root 'modela\weights\yolo\finetuned.pt'),
    (Join-Path $Root 'modela\weights\parseq\best_parseq.pt'),
    (Join-Path $Root 'third_party\parseq-main\hubconf.py'))
foreach ($Path in $Required) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { throw "Missing bundled dependency: $Path" }
}
if (-not $VerifyOnly) {
    @('Lib', '.', '..\..\.venv\Lib\site-packages', '..\..\third_party\parseq-main', '..\..', 'import site') |
        Set-Content -LiteralPath (Join-Path $PythonHome 'python39._pth') -Encoding ASCII
    @("home = $PythonHome", 'include-system-site-packages = false', 'version = 3.9.13') |
        Set-Content -LiteralPath (Join-Path $Root '.venv\pyvenv.cfg') -Encoding ASCII
    $DiagnosisConfig = Join-Path $Root 'diagnosis_module\.venv\pyvenv.cfg'
    if (-not (Test-Path -LiteralPath $DiagnosisConfig) -or
        -not ((Get-Content -LiteralPath $DiagnosisConfig -Raw).Contains("home = $DiagnosisHome"))) {
        $DiagnosisEnv = Join-Path $Root 'diagnosis_module\.venv'
        if (Test-Path -LiteralPath $DiagnosisEnv) {
            $Resolved = (Resolve-Path -LiteralPath $DiagnosisEnv).Path
            if (-not $Resolved.StartsWith($Root + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
                throw "Unsafe diagnosis environment path: $Resolved"
            }
            Remove-Item -LiteralPath $DiagnosisEnv -Recurse -Force
        }
        & (Join-Path $DiagnosisHome 'python.exe') -m venv --without-pip $DiagnosisEnv
        if ($LASTEXITCODE -ne 0) { throw 'Could not create the project-local diagnosis environment.' }
    }
    @("home = $DiagnosisHome", 'include-system-site-packages = false', 'version = 3.12.16',
      "executable = $(Join-Path $DiagnosisHome 'python.exe')",
      "command = $(Join-Path $DiagnosisHome 'python.exe') -m venv --without-pip $(Join-Path $Root 'diagnosis_module\.venv')") |
        Set-Content -LiteralPath $DiagnosisConfig -Encoding ASCII
    (Join-Path $Root 'diagnosis_module\src') |
        Set-Content -LiteralPath (Join-Path $Root 'diagnosis_module\.venv\Lib\site-packages\inkcircuit-diagnosis-src.pth') -Encoding ASCII
    $OldEditable = Join-Path $Root '.venv\Lib\site-packages\__editable__.strhub-1.2.0.pth'
    if (Test-Path -LiteralPath $OldEditable) { Remove-Item -LiteralPath $OldEditable }
    $OldPath = Join-Path $Root '.venv\Lib\site-packages\v1-readonly-packages.pth'
    if (Test-Path -LiteralPath $OldPath) { Remove-Item -LiteralPath $OldPath }
    $UltralyticsSettings = Join-Path $Root 'Ultralytics\settings.json'
    if (Test-Path -LiteralPath $UltralyticsSettings) {
        $Settings = Get-Content -LiteralPath $UltralyticsSettings -Raw | ConvertFrom-Json
        $Settings.datasets_dir = Join-Path $Root 'datasets'
        $Settings.weights_dir = Join-Path $Root 'weights'
        $Settings.runs_dir = Join-Path $Root 'runs'
        $Settings | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $UltralyticsSettings -Encoding UTF8
    }
}
$env:PYTHONDONTWRITEBYTECODE = '1'
& $AppPython -c "import sys, torch, cv2, timm, ultralytics, PIL, numpy; print('App Python:', sys.version.split()[0]); print('Torch:', torch.__version__, 'OpenCV:', cv2.__version__, 'Ultralytics:', ultralytics.__version__); print('Package paths:', [p for p in sys.path if 'InkCircuit' in p or 'Inkcircuit' in p])"
if ($LASTEXITCODE -ne 0) { throw 'Application Python dependency verification failed.' }
& $DiagnosisPython -c "import inkcircuit_diagnosis; print('Diagnosis Python:', __import__('sys').version.split()[0], inkcircuit_diagnosis.__file__)"
if ($LASTEXITCODE -ne 0) { throw 'Diagnosis Python dependency verification failed.' }
& $Ngspice --version
if ($LASTEXITCODE -ne 0) { throw 'Ngspice verification failed.' }
Write-Output 'Bundled dependencies are ready.'
