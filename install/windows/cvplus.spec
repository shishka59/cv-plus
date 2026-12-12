# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec для сборки единого автономного файла cvplus.exe / cvplus."""
from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent.parent

hidden_tools = [
    '_common',
    'canny',
    'hsv_picker',
    'шпора',
    'extra',
    'extra._tuner',
    'extra.launcher',
    'extra.threshold_picker',
    'extra.blur_tuner',
    'extra.morphology_tuner',
    'extra.hough_tuner',
    'extra.contour_filter',
    'extra.color_space_explorer',
    'extra.clahe_tuner',
    'extra.perspective_warp_picker',
    'extra.template_match_tuner',
    'extra.feature_detector_comparator',
    'extra.bg_subtraction_tuner',
    'extra.stereo_sgbm_tuner',
    'extra.optical_flow_tuner',
    'extra.histogram_viewer',
    'extra.camera_exposure_tuner',
    'extra.video_codec_comparator',
    'extra.framerate_resolution_picker',
    'extra.butterworth_filter_tuner',
    'extra.fft_window_comparator',
    'extra.eq_compressor_tuner',
    'extra.curve_fit_starter',
    'extra.peak_finder_tuner',
    'extra.fft_analyzer',
    'extra.cluster_visualizer',
    'extra.classifier_threshold_picker',
    'extra.pca_tsne_explorer',
    'PIL._tkinter_finder',
]

datas = []
road_img = ROOT / 'road.jpg'
if road_img.is_file():
    datas.append((str(road_img), '.'))

a = Analysis(
    [str(ROOT / 'main.py')],
    pathex=[str(ROOT), str(ROOT / 'extra')],
    binaries=[],
    datas=datas,
    hiddenimports=hidden_tools,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['matplotlib', 'pytest', 'IPython', 'notebook'],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='cvplus',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,  # --noconsole: готовый код отображается прямо в окне main.py и логе
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
