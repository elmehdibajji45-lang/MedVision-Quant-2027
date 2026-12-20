# MedVision-Quant 2027 (Genesis Local Edition) — Idempotent Windows 11 Setup
param(
    [switch]$SkipNpm
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  MedVision-Quant 2027 (Genesis Local Edition) - Setup" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# 1. Locate Python 3.11+
$PythonCmd = $null
foreach ($candidate in @(
    (Get-Command python -ErrorAction SilentlyContinue | Where-Object { $_.Source -notlike "*WindowsApps*" } | Select-Object -First 1 -ExpandProperty Source),
    "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe",
    "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
    "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe"
)) {
    if ($candidate -and (Test-Path $candidate)) {
        $PythonCmd = $candidate
        break
    }
}

if (-not $PythonCmd) {
    throw "Python 3.11+ was not found. Please install Python 3.11+ and add it to PATH."
}
Write-Host "[1/5] Python detected: $PythonCmd" -ForegroundColor Green
& $PythonCmd --version

# 2. Check Node 20+ & NVIDIA GPU
$NodeVer = node --version
Write-Host "[2/5] Node detected: $NodeVer" -ForegroundColor Green
try {
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
} catch {
    Write-Warning "nvidia-smi not accessible; CUDA check will rely on PyTorch."
}

# 3. Create .venv cleanly (reuse system CUDA torch if already installed to avoid 2.5 GB re-download)
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$HasSysCudaTorch = $false
try {
    $cudaOut = & $PythonCmd -c "import torch; print('1' if torch.cuda.is_available() else '0')" 2>$null
    if ($cudaOut -eq "1") { $HasSysCudaTorch = $true }
} catch {
    $HasSysCudaTorch = $false
}

if (-not (Test-Path $VenvPython)) {
    Write-Host "[3/5] Creating virtual environment (.venv)..." -ForegroundColor Yellow
    if ($HasSysCudaTorch) {
        & $PythonCmd -m venv --system-site-packages .venv
    } else {
        & $PythonCmd -m venv .venv
    }
} else {
    Write-Host "[3/5] Existing .venv found." -ForegroundColor Green
}

# Install PyTorch CUDA only if missing
$VenvCudaCheck = & $VenvPython -c "import importlib.util; print('1' if importlib.util.find_spec('torch') else '0')"
if ($VenvCudaCheck -ne "1") {
    Write-Host "Installing PyTorch with CUDA 12.6 support..." -ForegroundColor Yellow
    & $VenvPython -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
}

Write-Host "[4/5] Installing Python backend requirements..." -ForegroundColor Yellow
& $VenvPython -m pip install -r (Join-Path $RepoRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "pip install requirements.txt failed with exit code $LASTEXITCODE" }

# 4. Install frontend dependencies if frontend/package.json exists
$FrontendDir = Join-Path $RepoRoot "frontend"
if (-not $SkipNpm -and (Test-Path (Join-Path $FrontendDir "package.json"))) {
    Write-Host "[5/5] Installing Next.js frontend packages..." -ForegroundColor Yellow
    Push-Location $FrontendDir
    try {
        npm install
        if ($LASTEXITCODE -ne 0) { throw "npm install failed with exit code $LASTEXITCODE" }
    } finally {
        Pop-Location
    }
} else {
    Write-Host "[5/5] Frontend package.json not present yet or -SkipNpm passed; skipping npm install." -ForegroundColor DarkGray
}

# 5. Generate multi-modal medical phantoms
Write-Host "Generating realistic multi-modal synthetic phantoms..." -ForegroundColor Yellow
& $VenvPython (Join-Path $RepoRoot "scripts\generate_phantoms.py")
if ($LASTEXITCODE -ne 0) { throw "generate_phantoms.py failed with exit code $LASTEXITCODE" }

# 6. Verify CUDA & core imports
& $VenvPython -c "import torch, fastapi, monai, SimpleITK, nibabel, pydicom, trimesh, onnxruntime, reportlab, psutil; print('[READY] PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
if ($LASTEXITCODE -ne 0) { throw "Verification import check failed with exit code $LASTEXITCODE" }
Write-Host "Setup complete!" -ForegroundColor Cyan
