param([switch]$Install, [switch]$Neural)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
function Run-Step {
    param([string]$Executable, [string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed: $Executable $Arguments" }
}
if (-not (Test-Path '.venv\Scripts\python.exe')) {
    Run-Step 'py' @('-3.12', '-m', 'venv', '.venv')
    $Install = $true
}
$Python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if ($Install) {
    Run-Step $Python @('-m', 'pip', 'install', 'torch==2.7.1', '--index-url', 'https://download.pytorch.org/whl/cu118')
    Run-Step $Python @('-m', 'pip', 'install', '-r', 'requirements.txt')
}
if ($Neural) { Run-Step $Python @('-m', 'pip', 'install', '-r', 'requirements-neural.txt') }
Run-Step $Python @('-m', 'pip', 'check')
Run-Step $Python @('check_gpu.py')
Run-Step $Python @('-m', 'pytest', '-q')
