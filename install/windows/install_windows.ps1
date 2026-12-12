# Установщик cv+ для Windows (без прав администратора, в профиль пользователя)
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$TargetDir = Join-Path $env:LOCALAPPDATA "Programs\cvplus"
$StartMenuDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"
$BuiltExe = Join-Path $RepoRoot "dist\cvplus.exe"

Write-Host "=== Установка cv+ в $TargetDir ===" -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null

if (Test-Path $BuiltExe) {
    Copy-Item -Force $BuiltExe (Join-Path $TargetDir "cvplus.exe")
    $LaunchTarget = Join-Path $TargetDir "cvplus.exe"
    $LaunchArgs = ""
    Write-Host "Установлен автономный бинарник cvplus.exe" -ForegroundColor Green
} else {
    Write-Host "dist\cvplus.exe не найден — устанавливаю запуск из исходников Python..." -ForegroundColor Yellow
    Copy-Item -Force (Join-Path $RepoRoot "*.py") $TargetDir
    if (Test-Path (Join-Path $RepoRoot "road.jpg")) {
        Copy-Item -Force (Join-Path $RepoRoot "road.jpg") $TargetDir
    }
    $ExtraDst = Join-Path $TargetDir "extra"
    New-Item -ItemType Directory -Force -Path $ExtraDst | Out-Null
    Copy-Item -Force (Join-Path $RepoRoot "extra\*.py") $ExtraDst

    python -m pip install --user opencv-python pillow numpy
    $Pythonw = (Get-Command pythonw.exe -ErrorAction SilentlyContinue).Source
    if (-not $Pythonw) { $Pythonw = (Get-Command python.exe).Source }

    $CmdWrap = Join-Path $TargetDir "cvplus.cmd"
    "@echo off`r`nstart `"`" `"$Pythonw`" `"$TargetDir\main.py`" %*" | Set-Content -Encoding ASCII $CmdWrap
    $LaunchTarget = $Pythonw
    $LaunchArgs = "`"$TargetDir\main.py`""
}

# Добавление в пользовательский PATH
$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
if ($UserPath -notlike "*$TargetDir*") {
    [Environment]::SetEnvironmentVariable("Path", "$UserPath;$TargetDir", "User")
    Write-Host "Добавлено в пользовательский PATH: $TargetDir"
}

# Ярлык в меню Пуск
$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut((Join-Path $StartMenuDir "cv+.lnk"))
$Shortcut.TargetPath = $LaunchTarget
if ($LaunchArgs) { $Shortcut.Arguments = $LaunchArgs }
$Shortcut.WorkingDirectory = $TargetDir
$Shortcut.Description = "cv+ — 29 интерактивных подборщиков параметров OpenCV, звука и ML"
$Shortcut.Save()

Write-Host "Готово! Запускайте 'cv+' из меню Пуск или командой 'cvplus' в новом терминале." -ForegroundColor Green
