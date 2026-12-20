# MedVision-Quant 2027 (Genesis Local Edition) — Single-Command Launcher
param(
    [int]$BackendPort = 8000,
    [int]$FrontendPort = 3000,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment missing. Run .\scripts\setup.ps1 first."
}

$FrontendDir = Join-Path $RepoRoot "frontend"
if (-not (Test-Path (Join-Path $FrontendDir "package.json"))) {
    throw "Frontend app missing at $FrontendDir."
}

Write-Host "Starting MedVision-Quant 2027 (100% OFFLINE LOCAL WORKSTATION)..." -ForegroundColor Cyan

$BackendProc = Start-Process -FilePath $VenvPython `
    -ArgumentList "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "$BackendPort" `
    -WorkingDirectory $RepoRoot `
    -PassThru -NoNewWindow

$FrontendProc = Start-Process -FilePath "npm.cmd" `
    -ArgumentList "run", "dev", "--", "-p", "$FrontendPort" `
    -WorkingDirectory $FrontendDir `
    -PassThru -NoNewWindow

try {
    $HealthUrl = "http://127.0.0.1:$BackendPort/api/health"
    $Ready = $false
    for ($i = 0; $i -lt 90; $i++) {
        try {
            $resp = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 2
            if ($resp.status -eq "ok") {
                $Ready = $true
                break
            }
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }

    if ($Ready) {
        Write-Host "[OK] FastAPI Backend listening on http://127.0.0.1:$BackendPort" -ForegroundColor Green
    } else {
        Write-Warning "Backend took longer than 15s to respond; check logs."
    }

    $AppUrl = "http://127.0.0.1:$FrontendPort"
    Write-Host "[OK] Clinical Workstation UI starting on $AppUrl" -ForegroundColor Green

    if (-not $NoBrowser) {
        Start-Sleep -Seconds 2
        Start-Process $AppUrl
    }

    Write-Host "Press Ctrl+C to shut down both backend and frontend cleanly." -ForegroundColor Yellow
    while (-not $BackendProc.HasExited -and -not $FrontendProc.HasExited) {
        Start-Sleep -Seconds 1
    }
} finally {
    Write-Host "Shutting down MedVision-Quant 2027 processes..." -ForegroundColor DarkYellow
    if ($BackendProc -and -not $BackendProc.HasExited) {
        Stop-Process -Id $BackendProc.Id -Force -ErrorAction SilentlyContinue
    }
    if ($FrontendProc -and -not $FrontendProc.HasExited) {
        Stop-Process -Id $FrontendProc.Id -Force -ErrorAction SilentlyContinue
    }
}
