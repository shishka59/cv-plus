#!/usr/bin/env bash
# Универсальный пользовательский установщик cv+ для любого дистрибутива Linux (XDG ~/.local)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

APP_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/cvplus"
BIN_DIR="${HOME}/.local/bin"
DESKTOP_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"

echo "=== Установка cv+ в ${APP_DIR} ==="

if ! command -v python3 >/dev/null 2>&1; then
    echo "[ОШИБКА] python3 не найден. Установите Python 3.10+ через пакетный менеджер." >&2
    exit 1
fi

# Проверка наличия tkinter (системный пакет)
if ! python3 -c "import tkinter" >/dev/null 2>&1; then
    echo "[ВНИМАНИЕ] Модуль tkinter не установлен. Установите системный пакет:" >&2
    echo "  Debian/Ubuntu: sudo apt install python3-tk" >&2
    echo "  Fedora:        sudo dnf install python3-tkinter" >&2
    echo "  Arch Linux:    sudo pacman -S tk" >&2
    echo "  openSUSE:      sudo zypper install python3-tk" >&2
    exit 1
fi

mkdir -p "${APP_DIR}/extra" "${BIN_DIR}" "${DESKTOP_DIR}"

cp "${REPO_ROOT}/main.py" \
   "${REPO_ROOT}/_common.py" \
   "${REPO_ROOT}/canny.py" \
   "${REPO_ROOT}/hsv_picker.py" \
   "${REPO_ROOT}/шпора.py" \
   "${APP_DIR}/"
[[ -f "${REPO_ROOT}/road.jpg" ]] && cp "${REPO_ROOT}/road.jpg" "${APP_DIR}/"
cp "${REPO_ROOT}/extra/"*.py "${APP_DIR}/extra/"
chmod 0755 "${APP_DIR}/main.py"

# Если системные cv2 / PIL / numpy уже есть — используем системный python3 без дублирования;
# иначе создаём изолированное виртуальное окружение внутри ~/.local/share/cvplus/.venv
if python3 -c "import cv2, PIL, numpy" >/dev/null 2>&1; then
    PY_BIN="python3"
    echo "Найдены системные пакеты OpenCV, Pillow и NumPy — виртуальное окружение не требуется."
else
    echo "Создаю локальное окружение ${APP_DIR}/.venv и устанавливаю opencv-python, pillow, numpy..."
    python3 -m venv --system-site-packages "${APP_DIR}/.venv"
    "${APP_DIR}/.venv/bin/pip" install --upgrade pip >/dev/null
    "${APP_DIR}/.venv/bin/pip" install opencv-python pillow numpy
    PY_BIN="${APP_DIR}/.venv/bin/python3"
fi

cat > "${BIN_DIR}/cvplus" <<EOF
#!/usr/bin/env bash
exec "${PY_BIN}" "${APP_DIR}/main.py" "\$@"
EOF
chmod 0755 "${BIN_DIR}/cvplus"

sed "s|^Exec=.*|Exec=${BIN_DIR}/cvplus %F|" \
    "${REPO_ROOT}/install/deb/cvplus.desktop" > "${DESKTOP_DIR}/cvplus.desktop"

if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "${DESKTOP_DIR}" >/dev/null 2>&1 || true
fi

echo "========================================================"
echo "  Готово! Запуск из терминала:  ${BIN_DIR}/cvplus"
echo "  Ярлык добавлен в меню приложений рабочего стола."
echo "========================================================"
