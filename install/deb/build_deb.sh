#!/usr/bin/env bash
# Сборка системного пакета dist/cvplus_1.0.0_all.deb (без использования pip — только apt-зависимости)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VERSION="1.0.0"
PKG_NAME="cvplus_${VERSION}_all"
STAGE_DIR="$(mktemp -d)"
trap 'rm -rf "${STAGE_DIR}"' EXIT

if ! command -v dpkg-deb >/dev/null 2>&1; then
    echo "[ОШИБКА] Утилита dpkg-deb не найдена (установите пакет dpkg)." >&2
    exit 1
fi

mkdir -p \
    "${STAGE_DIR}/DEBIAN" \
    "${STAGE_DIR}/usr/bin" \
    "${STAGE_DIR}/usr/lib/cvplus/extra" \
    "${STAGE_DIR}/usr/share/applications" \
    "${STAGE_DIR}/usr/share/doc/cvplus"

cp "${SCRIPT_DIR}/control" "${STAGE_DIR}/DEBIAN/control"
cp "${SCRIPT_DIR}/cvplus.desktop" "${STAGE_DIR}/usr/share/applications/cvplus.desktop"

cp "${REPO_ROOT}/main.py" \
   "${REPO_ROOT}/_common.py" \
   "${REPO_ROOT}/canny.py" \
   "${REPO_ROOT}/hsv_picker.py" \
   "${REPO_ROOT}/шпора.py" \
   "${STAGE_DIR}/usr/lib/cvplus/"

if [[ -f "${REPO_ROOT}/road.jpg" ]]; then
    cp "${REPO_ROOT}/road.jpg" "${STAGE_DIR}/usr/lib/cvplus/"
fi

cp "${REPO_ROOT}/extra/"*.py "${STAGE_DIR}/usr/lib/cvplus/extra/"
if [[ -f "${REPO_ROOT}/README.md" ]]; then
    cp "${REPO_ROOT}/README.md" "${STAGE_DIR}/usr/share/doc/cvplus/"
fi

cat > "${STAGE_DIR}/usr/bin/cvplus" <<'EOF'
#!/usr/bin/env bash
exec python3 /usr/lib/cvplus/main.py "$@"
EOF
chmod 0755 "${STAGE_DIR}/usr/bin/cvplus"
chmod 0755 "${STAGE_DIR}/usr/lib/cvplus/main.py"

mkdir -p "${REPO_ROOT}/dist"
OUT_DEB="${REPO_ROOT}/dist/${PKG_NAME}.deb"
dpkg-deb --build --root-owner-group "${STAGE_DIR}" "${OUT_DEB}"

echo "========================================================"
echo "  Готово: ${OUT_DEB}"
echo "  Установка: sudo apt install ./dist/${PKG_NAME}.deb"
echo "========================================================"
