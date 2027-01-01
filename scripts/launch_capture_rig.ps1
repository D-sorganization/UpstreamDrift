<#
.SYNOPSIS
    Turnkey Capture Rig launcher for bay sessions (#16847).
.DESCRIPTION
    Finds a working Python (one that imports PyQt6) from the candidates in
    src/config/capture_rig_launcher.json, then runs
    "python -m src.motion_capture.rig launch", which runs the doctor preflight
    and opens the Capture Rig only when the preflight passes. Its exit code is
    passed through: 2 means the preflight failed and the rig was not started.
.PARAMETER Out
    Absolute capture output folder (not OneDrive-synced).
.PARAMETER Plan
    Optional rig plan file.
#>
param(
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$Plan = ""
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$settingsPath = Join-Path $repoRoot "src\config\capture_rig_launcher.json"
$settings = Get-Content -Raw -Path $settingsPath | ConvertFrom-Json
$failExit = ($settings.block_on_exit_codes | Measure-Object -Maximum).Maximum

$python = $null
foreach ($candidate in $settings.python_candidates) {
    $exe = $candidate[0]
    $exeArgs = @($candidate | Select-Object -Skip 1)
    if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { continue }
    & $exe @exeArgs -c "import PyQt6" 2>$null
    if ($LASTEXITCODE -eq 0) { $python = $candidate; break }
}
if ($null -eq $python) {
    Write-Host "Capture rig NOT started: no Python with PyQt6 found."
    Write-Host "-> Install Python with PyQt6, or add a working one to python_candidates in $settingsPath"
    exit $failExit
}

$exe = $python[0]
$launchArgs = @($python | Select-Object -Skip 1) + @("-m", "src.motion_capture.rig", "launch", "--out", $Out)
if ($Plan) { $launchArgs += @("--plan", $Plan) }
Push-Location $repoRoot
try {
    & $exe @launchArgs
}
finally {
    Pop-Location
}
exit $LASTEXITCODE
