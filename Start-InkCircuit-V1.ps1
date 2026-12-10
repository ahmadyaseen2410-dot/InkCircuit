param([int]$Port = 8001)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$packages = Join-Path $root '.venv\Lib\site-packages'
$python = Join-Path $root '.venv\Scripts\python.exe'

# The checked-in V1 venv launcher points at a relocated Python 3.9 install.
# Use that same installed Python with V1's existing packages for this process only.
try {
    & $python --version *> $null
    if ($LASTEXITCODE -ne 0) { throw 'V1 virtualenv launcher is not usable.' }
} catch {
    $python = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python39\python.exe'
    if (-not (Test-Path -LiteralPath $python)) { throw "Python 3.9 was not found: $python" }
    if (-not (Test-Path -LiteralPath $packages)) { throw "V1 packages were not found: $packages" }
    $env:PYTHONPATH = $packages + [IO.Path]::PathSeparator + $env:PYTHONPATH
}

Set-Location -LiteralPath $root
& $python -m inkcircuit_web.server --host 127.0.0.1 --port $Port --root $root
exit $LASTEXITCODE
