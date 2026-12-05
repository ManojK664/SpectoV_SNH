# Unified local development launcher for CausalTwin (Backend + Frontend)
$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$backendDir = Join-Path $repoRoot "backend"
$frontendDir = Join-Path $repoRoot "frontend"

Write-Host "Starting CausalTwin FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$backendProc = Start-Process -FilePath "uv" -ArgumentList "run", "uvicorn", "causaltwin.api:app", "--reload", "--port", "8000" -WorkingDirectory $backendDir -PassThru

Write-Host "Starting CausalTwin React dashboard on http://localhost:5173 ..." -ForegroundColor Cyan
$frontendProc = Start-Process -FilePath "npm.cmd" -ArgumentList "run", "dev" -WorkingDirectory $frontendDir -PassThru

Write-Host "CausalTwin is running! Press Ctrl+C to stop both servers." -ForegroundColor Green
try {
    Wait-Process -Id $backendProc.Id, $frontendProc.Id
} finally {
    if (!$backendProc.HasExited) { Stop-Process -Id $backendProc.Id -Force }
    if (!$frontendProc.HasExited) { Stop-Process -Id $frontendProc.Id -Force }
}
