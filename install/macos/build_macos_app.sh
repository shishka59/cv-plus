#!/usr/bin/env bash
# Сборка нативного macOS бандла dist/cv+.app с поддержкой Retina (HiDPI)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

if ! command -v python3 >/dev/null 2>&1; then
    echo "[ОШИБКА] python3 не найден. Установите: brew install python python-tk@3.12" >&2
    exit 1
fi

python3 -m venv .build-macos-venv
source .build-macos-venv/bin/activate
pip install --upgrade pip >/dev/null
pip install opencv-python pillow numpy pyinstaller

ADD_DATA_ARGS=()
if [[ -f "road.jpg" ]]; then
    ADD_DATA_ARGS+=(--add-data "road.jpg:.")
fi
ADD_DATA_ARGS+=(--add-data "extra:extra")

pyinstaller --noconfirm --clean \
    --windowed \
    --name "cv+" \
    --osx-bundle-identifier "io.cvplus.app" \
    "${ADD_DATA_ARGS[@]}" \
    --hidden-import "_common" \
    --hidden-import "canny" \
    --hidden-import "hsv_picker" \
    --hidden-import "шпора" \
    --hidden-import "PIL._tkinter_finder" \
    main.py

echo "========================================================"
echo "  Собран macOS-бандл: ${REPO_ROOT}/dist/cv+.app"
echo "  Установка: cp -R \"dist/cv+.app\" /Applications/"
echo "========================================================"
