#!/usr/bin/env bash
# Локальная сборка и установка пакета cvplus в Arch / Manjaro / EndeavourOS
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
makepkg -si --needed
