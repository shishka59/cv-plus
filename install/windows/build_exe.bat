@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion

echo ========================================================
echo   cv+ Windows Builder — сборка автономного cvplus.exe
echo ========================================================

cd /d "%~dp0..\.."

where python >nul 2>nul
if errorlevel 1 (
    echo [ОШИБКА] Python не найден в PATH. Установите Python 3.10+ с галочкой tcl/tk.
    exit /b 1
)

if not exist ".build-venv" (
    echo [1/3] Создание сборочного окружения .build-venv...
    python -m venv .build-venv
)

call .build-venv\Scripts\activate.bat

echo [2/3] Установка зависимостей сборки (opencv-python, pillow, numpy, pyinstaller)...
python -m pip install --upgrade pip >nul
python -m pip install opencv-python pillow numpy pyinstaller

echo [3/3] Сборка dist\cvplus.exe по спецификации install\windows\cvplus.spec...
pyinstaller --noconfirm --clean install\windows\cvplus.spec

if exist "dist\cvplus.exe" (
    echo ========================================================
    echo   Готово! Автономный файл собран: dist\cvplus.exe
    echo ========================================================
) else (
    echo [ОШИБКА] Сборка завершилась без создания dist\cvplus.exe
    exit /b 1
)
