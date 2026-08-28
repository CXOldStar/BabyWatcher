# BabyWatcher Windows 环境。CPU 默认；-Gpu 只打印 CUDA torch 说明。
param([switch]$Gpu)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
if (-not $Root) { $Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path }
Set-Location $Root
$Venv = Join-Path $Root ".venv"
if (-not (Test-Path $Venv)) { python -m venv $Venv }
. (Join-Path $Venv "Scripts\Activate.ps1")
python -m pip install --upgrade pip
python -m pip install -r (Join-Path $Root "requirements-cpu.txt")
if (Test-Path (Join-Path $Root "pyproject.toml")) { python -m pip install -e $Root }
if ($Gpu) { Write-Host "[BabyWatcher] 请先按 pytorch.org 安装 CUDA 版 torch，再 pip install -r requirements-gpu.txt" }
Write-Host "设置 `$env:BABYWATCHER_DATA = `$env:USERPROFILE\data\babywatcher"
