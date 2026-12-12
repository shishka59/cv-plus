#!/usr/bin/env bash
# Удаление пользовательской установки cv+ из ~/.local
set -euo pipefail

APP_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/cvplus"
BIN_FILE="${HOME}/.local/bin/cvplus"
DESKTOP_FILE="${XDG_DATA_HOME:-$HOME/.local/share}/applications/cvplus.desktop"

rm -rf "${APP_DIR}"
rm -f "${BIN_FILE}" "${DESKTOP_FILE}"

echo "cv+ удалён из пользовательского профиля (${APP_DIR})."
