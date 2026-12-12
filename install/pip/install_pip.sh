#!/usr/bin/env bash
# Кроссплатформенная установка команды `cvplus` через uv tool / pipx / pip
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if command -v uv >/dev/null 2>&1; then
    echo "Устанавливаю cvplus через uv tool..."
    uv tool install --force "${REPO_ROOT}"
elif command -v pipx >/dev/null 2>&1; then
    echo "Устанавливаю cvplus через pipx..."
    pipx install --force "${REPO_ROOT}"
else
    echo "Устанавливаю cvplus через pip --user..."
    python3 -m pip install --user "${REPO_ROOT}"
fi

echo "Готово! Запускайте командой: cvplus"
