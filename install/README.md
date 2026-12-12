# `install/` — установщики и сборка пакетов `cv+` под разные ОС

Все установщики разворачивают единую точку входа `cvplus` ([`../main.py`](../main.py)) со всеми **29 инструментами**.

| Платформа | Папка | Что внутри | Быстрая команда |
|---|---|---|---|
| **Windows 10/11** | [`windows/`](windows/) | `cvplus.spec` (PyInstaller `--onefile --noconsole`), `build_exe.bat`, `install_windows.ps1`, `uninstall_windows.ps1`, `winget-manifest.yaml` | `powershell -ExecutionPolicy Bypass -File install\windows\install_windows.ps1` |
| **Debian / Ubuntu / Mint** | [`deb/`](deb/) | `control` (только системные `apt`-пакеты без `pip`), `cvplus.desktop`, `build_deb.sh` | `bash install/deb/build_deb.sh && sudo apt install ./dist/cvplus_1.0.0_all.deb` |
| **Arch / Manjaro / AUR** | [`arch/`](arch/) | `PKGBUILD`, `.SRCINFO`, `install_arch.sh` | `bash install/arch/install_arch.sh` |
| **Любой Linux (XDG)** | [`linux/`](linux/) | `install_linux.sh`, `uninstall_linux.sh` (`~/.local/share/cvplus` + ярлык в меню без `sudo`) | `bash install/linux/install_linux.sh` |
| **macOS** | [`macos/`](macos/) | `build_macos_app.sh` (Retina `.app`), `install_macos.sh`, формула Homebrew `cvplus.rb` | `bash install/macos/install_macos.sh` |
| **Python (`uv` / `pipx` / `pip`)** | [`pip/`](pip/) + [`../pyproject.toml`](../pyproject.toml) | `requirements.txt`, `install_pip.sh` | `bash install/pip/install_pip.sh` |
