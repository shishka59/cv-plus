# Удаление cv+ из профиля пользователя Windows
$ErrorActionPreference = "SilentlyContinue"

$TargetDir = Join-Path $env:LOCALAPPDATA "Programs\cvplus"
$Shortcut = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\cv+.lnk"

if (Test-Path $Shortcut) { Remove-Item -Force $Shortcut }
if (Test-Path $TargetDir) { Remove-Item -Recurse -Force $TargetDir }

$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
if ($UserPath) {
    $Clean = ($UserPath -split ";" | Where-Object { $_ -and ($_ -ne $TargetDir) }) -join ";"
    [Environment]::SetEnvironmentVariable("Path", $Clean, "User")
}

Write-Host "cv+ полностью удалён из профиля пользователя." -ForegroundColor Green
