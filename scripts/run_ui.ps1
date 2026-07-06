<#
.SYNOPSIS
  One-command launcher for the Medical Insights Agents web app (backend + UI).

.DESCRIPTION
  Starts the FastAPI backend and, in dev mode, the Vite dev server; then opens the
  browser. Handles the common Windows papercuts: finds Node even when it isn't on PATH,
  sets PYTHONPATH, and frees the ports if a previous run left a server behind.

.PARAMETER Mode
  dev   (default) — backend on :8000 + Vite hot-reload dev server on :5173. Best while
                    editing the frontend. Requires Node.
  prod            — `npm run build` then serve the built UI + API from one process on
                    :8000. No Node needed at runtime after the build.

.EXAMPLE
  ./scripts/run_ui.ps1            # dev mode
  ./scripts/run_ui.ps1 -Mode prod
  ./scripts/run_ui.ps1 -Stop     # stop servers this script started
#>
[CmdletBinding()]
param(
  [ValidateSet("dev", "prod")]
  [string]$Mode = "dev",
  [switch]$Stop
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot          # .../medical_insights_agents
$pidFile = Join-Path $root ".mia_ui_pids"

function Stop-Servers {
  if (Test-Path $pidFile) {
    Get-Content $pidFile | ForEach-Object {
      if ($_ -match '^\d+$') {
        Stop-Process -Id ([int]$_) -Force -ErrorAction SilentlyContinue
        Write-Host "stopped PID $_"
      }
    }
    Remove-Item $pidFile -ErrorAction SilentlyContinue
  } else {
    Write-Host "no tracked servers to stop"
  }
}

function Free-Port([int]$Port) {
  $owners = (Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue).OwningProcess |
            Select-Object -Unique
  foreach ($owner in $owners) {
    if ($owner -and (Get-Process -Id $owner -ErrorAction SilentlyContinue)) {
      Stop-Process -Id $owner -Force -ErrorAction SilentlyContinue
      Write-Host "freed port $Port (killed PID $owner)"
    }
  }
}

if ($Stop) { Stop-Servers; return }

# --- locate Node (add to PATH for this process if needed) --------------------
$nodeDir = "C:\Program Files\nodejs"
if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
  if (Test-Path (Join-Path $nodeDir "node.exe")) {
    $env:Path = "$nodeDir;$env:Path"
  } elseif ($Mode -eq "dev") {
    Write-Error "Node.js not found. Install it (winget install OpenJS.NodeJS.LTS) or use -Mode prod after a build."
    return
  }
}

$env:PYTHONPATH = Join-Path $root "src"
$npm = if (Test-Path (Join-Path $nodeDir "npm.cmd")) { Join-Path $nodeDir "npm.cmd" } else { "npm.cmd" }
$pids = @()

# --- prod: build the SPA so the backend can serve it at / --------------------
if ($Mode -eq "prod") {
  Write-Host "building frontend (npm run build)…"
  Push-Location (Join-Path $root "webui")
  & $npm run build
  Pop-Location
}

# --- backend (uvicorn :8000) -------------------------------------------------
Free-Port 8000
$reload = if ($Mode -eq "dev") { @("--reload") } else { @() }
$api = Start-Process -FilePath "python" `
  -ArgumentList (@("-m", "uvicorn", "mia.webapi.server:app", "--port", "8000", "--log-level", "info") + $reload) `
  -WorkingDirectory $root -PassThru -WindowStyle Hidden
$pids += $api.Id
Write-Host "backend  → http://localhost:8000  (PID $($api.Id))"

# --- frontend (Vite :5173) in dev mode --------------------------------------
if ($Mode -eq "dev") {
  Free-Port 5173
  $web = Start-Process -FilePath (Join-Path $nodeDir "node.exe") `
    -ArgumentList "node_modules\vite\bin\vite.js" `
    -WorkingDirectory (Join-Path $root "webui") -PassThru -WindowStyle Hidden
  $pids += $web.Id
  Write-Host "frontend → http://localhost:5173  (PID $($web.Id))"
}

$pids | Set-Content $pidFile
$url = if ($Mode -eq "dev") { "http://localhost:5173" } else { "http://localhost:8000" }

# wait for the entry URL to answer, then open the browser
Write-Host "waiting for $url …"
$ready = $false
foreach ($i in 1..30) {
  Start-Sleep -Milliseconds 700
  try { Invoke-WebRequest $url -UseBasicParsing -TimeoutSec 2 | Out-Null; $ready = $true; break } catch {}
}
if ($ready) {
  Start-Process $url
  Write-Host "`n✅ App is up at $url  (opened in your browser)"
} else {
  Write-Host "`n⚠️  Servers started but $url did not answer in time. Check the windows/logs."
}
Write-Host "Stop them with:  ./scripts/run_ui.ps1 -Stop"
