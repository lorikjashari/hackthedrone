<#
dev-start.ps1

Launch backend and frontend dev servers in separate PowerShell windows.

Usage (from repository root):
  powershell -ExecutionPolicy Bypass -File .\dev-start.ps1

This script assumes Node.js and npm are installed. Backend will run
`node server.js` in the `backend` folder and frontend will run
`npm run start:https` in the `frontend` folder.
#>

Set-StrictMode -Version Latest

$root = Split-Path -Parent $MyInvocation.MyCommand.Definition

function Ensure-CommandExists($cmd) {
  $found = Get-Command $cmd -ErrorAction SilentlyContinue
  if (-not $found) {
    Write-Error "Required command '$cmd' not found in PATH. Install Node/npm and try again."
    exit 1
  }
}

# Ensure node and npm exist
Ensure-CommandExists -cmd node
Ensure-CommandExists -cmd npm

Write-Host "Starting backend and frontend from: $root" -ForegroundColor Cyan

# Start backend in new PowerShell window
Start-Process -FilePath "powershell.exe" -ArgumentList @(
  '-NoExit',
  '-Command',
  "Set-Location -Path '$root\\backend'; if (Test-Path package.json) { Write-Host 'Running npm start (backend)'; npm install --silent; npm start } else { Write-Host 'Running node server.js (backend)'; node server.js }"
) -WorkingDirectory "$root\backend"

Start-Sleep -Milliseconds 500

# Start frontend in new PowerShell window
Start-Process -FilePath "powershell.exe" -ArgumentList @(
  '-NoExit',
  '-Command',
  "Set-Location -Path '$root\\frontend'; Write-Host 'Running npm run start:https (frontend)'; npm install --silent; npm run start:https"
) -WorkingDirectory "$root\frontend"

Write-Host "Launched backend and frontend. Check the new terminal windows for logs." -ForegroundColor Green
