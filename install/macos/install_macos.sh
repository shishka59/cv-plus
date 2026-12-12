#!/usr/bin/env bash
# Установка cv+ в macOS (через Homebrew python-tk + локальное окружение и /Applications/cv+.app)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
APP_SUPPORT="${HOME}/Library/Application Support/cvplus"
APP_BUNDLE="${HOME}/Applications/cv+.app"

if command -v brew >/dev/null 2>&1; then
    if ! python3 -c "import tkinter" >/dev/null 2>&1; then
        PY_VER="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
        echo "Устанавливаю python-tk@${PY_VER} через Homebrew..."
        brew install "python-tk@${PY_VER}"
    fi
fi

mkdir -p "${APP_SUPPORT}/extra" "${APP_BUNDLE}/Contents/MacOS" "${HOME}/.local/bin"

cp "${REPO_ROOT}/main.py" \
   "${REPO_ROOT}/_common.py" \
   "${REPO_ROOT}/canny.py" \
   "${REPO_ROOT}/hsv_picker.py" \
   "${REPO_ROOT}/шпора.py" \
   "${APP_SUPPORT}/"
[[ -f "${REPO_ROOT}/road.jpg" ]] && cp "${REPO_ROOT}/road.jpg" "${APP_SUPPORT}/"
cp "${REPO_ROOT}/extra/"*.py "${APP_SUPPORT}/extra/"

python3 -m venv "${APP_SUPPORT}/.venv"
"${APP_SUPPORT}/.venv/bin/pip" install --upgrade pip >/dev/null
"${APP_SUPPORT}/.venv/bin/pip" install opencv-python pillow numpy

cat > "${APP_BUNDLE}/Contents/Info.plist" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleExecutable</key>
    <string>cvplus</string>
    <key>CFBundleIdentifier</key>
    <string>io.cvplus.app</string>
    <key>CFBundleName</key>
    <string>cv+</string>
    <key>CFBundleVersion</key>
    <string>1.0.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
</dict>
</plist>
EOF

cat > "${APP_BUNDLE}/Contents/MacOS/cvplus" <<EOF
#!/usr/bin/env bash
exec "${APP_SUPPORT}/.venv/bin/python3" "${APP_SUPPORT}/main.py" "\$@"
EOF
chmod 0755 "${APP_BUNDLE}/Contents/MacOS/cvplus"
ln -sf "${APP_BUNDLE}/Contents/MacOS/cvplus" "${HOME}/.local/bin/cvplus"

echo "Готово! Приложение установлено в ${APP_BUNDLE}"
