#!/usr/bin/env python3
"""cv+ (main.py) — единая точка входа для всех 29 интерактивных утилит.

Режимы запуска:
  python3 main.py                            # Единое GUI-окно лаунчера
  python3 main.py --list                     # Список всех доступных утилит
  python3 main.py --tool hsv_picker [файл]   # Прямой запуск конкретной утилиты
  python3 main.py --color "бирюзовый"        # Быстрый расчёт HSV-диапазона в CLI
  python3 main.py --version                  # Версия пакета
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib
from pathlib import Path
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

if getattr(sys, 'frozen', False):
    BASE_DIR = Path(getattr(sys, '_MEIPASS', Path(sys.executable).resolve().parent))
else:
    BASE_DIR = Path(__file__).resolve().parent

EXTRA_DIR = BASE_DIR / 'extra'
for _p in (str(BASE_DIR), str(EXTRA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _common as root_common  # noqa: E402
from extra import _tuner as extra_tuner  # noqa: E402

__version__ = '1.0.0'


@dataclass(frozen=True)
class ToolSpec:
    tool_id: str
    category: str
    title: str
    module: str
    cls_name: str
    kind: str  # 'image' | 'wav' | 'csv' | 'live' | 'tool'
    sliders_hint: str
    why_needed: str


TOOLS: list[ToolSpec] = [
    # ⭐ Базовые утилиты (Core)
    ToolSpec(
        'hsv_picker', '⭐ Базовые OpenCV', 'HSV ROI Picker',
        'hsv_picker', 'HsvPicker', 'image',
        'H min/max (0..179), S min/max (0..255), V min/max (0..255)',
        'Интерактивное выделение объекта по цвету в пространстве HSV с выводом готовых массивов lower/upper для cv2.inRange.',
    ),
    ToolSpec(
        'canny', '⭐ Базовые OpenCV', 'Canny Viewer',
        'canny', 'CannyViewer', 'image',
        'Canny min (0..255), Canny max (0..255)',
        'Мгновенный подбор нижнего и верхнего порогов детектора границ cv2.Canny без ручных перезапусков скрипта.',
    ),
    ToolSpec(
        'color_cheatsheet', '⭐ Базовые OpenCV', 'HSV Шпаргалка цветов',
        'шпора', 'ColorCheatSheet', 'tool',
        'Название цвета / #HEX / (R,G,B), допуск ±tolerance',
        'Быстрый перевод человеческого названия цвета, HEX или RGB в стартовые HSV-границы для cv2.inRange.',
    ),

    # 🥇 Топ-5 OpenCV
    ToolSpec(
        'threshold_picker', '🥇 Топ-5 OpenCV', 'Threshold Picker',
        'extra.threshold_picker', 'ThresholdPicker', 'image',
        'Режим (Global / Otsu / Triangle / Adaptive), thresh, maxval, blockSize, C',
        'Подбор глобальной, автоматической (Otsu) или адаптивной бинаризации при неравномерном освещении.',
    ),
    ToolSpec(
        'blur_tuner', '🥇 Топ-5 OpenCV', 'Blur Tuner',
        'extra.blur_tuner', 'BlurTuner', 'image',
        'Gaussian / Median / Bilateral / Box, ksize, sigma, d, sigmaColor, sigmaSpace',
        'Выбор сглаживания перед детекцией границ с панелью разницы x4 (показывает, ушёл только шум или полезные контуры).',
    ),
    ToolSpec(
        'morphology_tuner', '🥇 Топ-5 OpenCV', 'Morphology Tuner',
        'extra.morphology_tuner', 'MorphologyTuner', 'image',
        'erode / dilate / open / close / gradient / tophat / blackhat, форма ядра, ksize, iterations',
        'Очистка бинарной маски от мелкого шума и заливка разрывов после inRange или threshold.',
    ),
    ToolSpec(
        'hough_tuner', '🥇 Топ-5 OpenCV', 'Hough Lines / Circles Tuner',
        'extra.hough_tuner', 'HoughTuner', 'image',
        'Canny min/max, threshold, minLineLength, maxLineGap / dp, minDist, param1, param2, R',
        'Визуальная настройка поиска прямых (HoughLinesP) и окружностей (HoughCircles), которые практически невозможно подобрать вслепую.',
    ),
    ToolSpec(
        'contour_filter', '🥇 Топ-5 OpenCV', 'Contour Filter',
        'extra.contour_filter', 'ContourFilter', 'image',
        'RETR_*, CHAIN_*, min_area, max_area, min_perimeter, circularity',
        'Отсев ложных контуров по площади, периметру и округлости с наглядной подсветкой прошедших (зелёным) и отброшенных (красным).',
    ),

    # 🖼️ Расширенный CV
    ToolSpec(
        'color_space_explorer', '🖼️ Расширенный CV', 'Color Space Explorer',
        'extra.color_space_explorer', 'ColorSpaceExplorer', 'image',
        'BGR / RGB / HSV / LAB / YCrCb / HLS / XYZ, канал 0..2, палитра',
        'Поиск цветового пространства и отдельного канала, в котором целевой объект максимально контрастен к фону.',
    ),
    ToolSpec(
        'clahe_tuner', '🖼️ Расширенный CV', 'CLAHE Tuner',
        'extra.clahe_tuner', 'ClaheTuner', 'image',
        'LAB / HSV / Grayscale, clipLimit, tileGridSize (X, Y)',
        'Вытягивание деталей из глубоких теней и засветов локальным выравниванием гистограммы без перешумления кадра.',
    ),
    ToolSpec(
        'perspective_warp_picker', '🖼️ Расширенный CV', 'Perspective Warp Picker',
        'extra.perspective_warp_picker', 'PerspectiveWarpPicker', 'image',
        '4 угла мышью на кадре, ширина/высота выхода, проверочная сетка',
        'Интерактивное выпрямление перспективы (документы, дорожная разметка, экраны) с готовой матрицей getPerspectiveTransform.',
    ),
    ToolSpec(
        'template_match_tuner', '🖼️ Расширенный CV', 'Template Match Tuner',
        'extra.template_match_tuner', 'TemplateMatchTuner', 'image',
        'TM_CCOEFF_NORMED и др., threshold, NMS-дистанция, выделение шаблона мышью',
        'Настройка поиска эталонного фрагмента (иконки, детали, метки) на сцене с тепловой картой отклика.',
    ),
    ToolSpec(
        'feature_detector_comparator', '🖼️ Расширенный CV', 'Feature Detector Comparator',
        'extra.feature_detector_comparator', 'FeatureDetectorComparator', 'image',
        'ORB / SIFT / AKAZE / BRISK (парное сравнение), nfeatures, threshold',
        'Сравнение ключевых точек и скорости работы разных детекторов бок о бок на вашем реальном изображении.',
    ),
    ToolSpec(
        'bg_subtraction_tuner', '🖼️ Расширенный CV', 'Background Subtraction Tuner',
        'extra.bg_subtraction_tuner', 'BgSubtractionTuner', 'image',
        'MOG2 / KNN, history, varThreshold, detectShadows, learningRate',
        'Отделение движущихся объектов от фона на видео, веб-камере или одиночном фото (через виртуальный фон).',
    ),
    ToolSpec(
        'stereo_sgbm_tuner', '🖼️ Расширенный CV', 'Stereo SGBM Tuner',
        'extra.stereo_sgbm_tuner', 'StereoSgbmTuner', 'image',
        'minDisparity, numDisparities, blockSize, P1, P2, disp12MaxDiff, uniqueness, speckle',
        'Визуальная калибровка полуглобального стереосопоставления SGBM для получения плотной карты глубины.',
    ),
    ToolSpec(
        'optical_flow_tuner', '🖼️ Расширенный CV', 'Optical Flow Tuner',
        'extra.optical_flow_tuner', 'OpticalFlowTuner', 'image',
        'Farneback: pyr_scale, levels, winsize, iterations, poly_n, poly_sigma',
        'Оценка векторного поля движения между двумя кадрами или в видеопотоке.',
    ),
    ToolSpec(
        'histogram_viewer', '🖼️ Расширенный CV', 'Histogram Viewer',
        'extra.histogram_viewer', 'HistogramViewer', 'image',
        'Пространство, канал, bins, диапазон, маркер порога, кривая CDF',
        'Диагностика экспозиции и распределения яркостей снимка перед выбором порогов бинаризации.',
    ),

    # 🎥 Видео и камера
    ToolSpec(
        'camera_exposure_tuner', '🎥 Видео и камера', 'Camera Exposure Tuner',
        'extra.camera_exposure_tuner', 'CameraExposureTuner', 'image',
        'CAP_PROP_EXPOSURE, GAIN, BRIGHTNESS, CONTRAST, SATURATION, зебра пересветов',
        'Ручная фиксация экспозиции и усиления веб-камеры перед записью датасета или промышленным трекингом.',
    ),
    ToolSpec(
        'video_codec_comparator', '🎥 Видео и камера', 'Video Codec Comparator',
        'extra.video_codec_comparator', 'VideoCodecComparator', 'image',
        'FourCC (MJPG / XVID / mp4v / H264), bitrate (kbps), длительность, FPS',
        'Наглядное сравнение кодеков по реальному размеру файла, битрейту, PSNR и карте артефактов сжатия.',
    ),
    ToolSpec(
        'framerate_resolution_picker', '🎥 Видео и камера', 'Frame Rate / Resolution Picker',
        'extra.framerate_resolution_picker', 'FrameRateResolutionPicker', 'live',
        'Разрешение (QVGA..FullHD), целевой FPS, индекс камеры',
        'Проверка реальной частоты кадров и фактического разрешения камеры против часто врущего cap.get(CAP_PROP_FPS).',
    ),

    # 🔊 Звук
    ToolSpec(
        'butterworth_filter_tuner', '🔊 Звук', 'Butterworth Filter Tuner',
        'extra.butterworth_filter_tuner', 'ButterworthFilterTuner', 'wav',
        'lowpass / highpass / bandpass / bandstop, order, cutoff Гц',
        'Частотная фильтрация аудиосигналов и датчиков нуль-фазовым каскадом Баттерворта (sosfiltfilt).',
    ),
    ToolSpec(
        'fft_window_comparator', '🔊 Звук', 'FFT Window Comparator',
        'extra.fft_window_comparator', 'FftWindowComparator', 'wav',
        'Hann / Hamming / Blackman / Bartlett / Kaiser / Rectangular, размер N',
        'Наглядный выбор оконной функции БПФ для компромисса между разрешением по частоте и подавлением боковых лепестков.',
    ),
    ToolSpec(
        'eq_compressor_tuner', '🔊 Звук', 'EQ / Compressor Tuner',
        'extra.eq_compressor_tuner', 'EqCompressorTuner', 'wav',
        '5 полос EQ (100 Гц .. 7 кГц), threshold, ratio, attack, release, makeup',
        'Подбор параметров эквализации и динамической компрессии звука с визуализацией кривой Gain Reduction.',
    ),

    # 📈 Сигналы и данные
    ToolSpec(
        'curve_fit_starter', '📈 Сигналы и данные', 'Curve Fit Starter',
        'extra.curve_fit_starter', 'CurveFitStarter', 'csv',
        'Модель (linear / poly2 / exp / log / sine / gaussian), начальные p0, bounds',
        'Нелинейная аппроксимация экспериментальных CSV-таблиц с графиком остатков, R², RMSE и готовым вызовом curve_fit.',
    ),
    ToolSpec(
        'peak_finder_tuner', '📈 Сигналы и данные', 'Peak Finder Tuner',
        'extra.peak_finder_tuner', 'PeakFinderTuner', 'csv',
        'height, threshold, distance, prominence, width, поиск минимумов',
        'Точная настройка детектора пиков scipy.signal.find_peaks на зашумлённых сигналах датчиков, спектрах и хроматограммах.',
    ),
    ToolSpec(
        'fft_analyzer', '📈 Сигналы и данные', 'FFT Analyzer',
        'extra.fft_analyzer', 'FftAnalyzer', 'wav',
        'Окно STFT, nperseg, overlap %, позиция временного среза, шкала дБ/лин.',
        'Частотно-временной анализ нестационарных сигналов: спектрограмма STFT + мгновенный частотный срез.',
    ),

    # 🤖 ML и данные
    ToolSpec(
        'cluster_visualizer', '🤖 ML и данные', 'Cluster Visualizer (2D)',
        'extra.cluster_visualizer', 'ClusterVisualizer', 'csv',
        'KMeans / DBSCAN / Agglomerative, n_clusters, eps, min_samples',
        'Подбор алгоритма и гиперпараметров кластеризации на 2D-выборках с расчётом метрики Silhouette.',
    ),
    ToolSpec(
        'classifier_threshold_picker', '🤖 ML и данные', 'Classifier Threshold Picker',
        'extra.classifier_threshold_picker', 'ClassifierThresholdPicker', 'csv',
        'Порог вероятности p >= th, вес цены ошибки FN, авто-поиск макс. F1',
        'Выбор оптимального боевого порога бинарного классификатора по ROC-кривой (AUC), матрице ошибок и цене пропусков.',
    ),
    ToolSpec(
        'pca_tsne_explorer', '🤖 ML и данные', 'PCA / t-SNE Explorer',
        'extra.pca_tsne_explorer', 'PcaTsneExplorer', 'csv',
        'PCA / t-SNE, n_components, perplexity, learning_rate, итерации',
        'Наглядное исследование структуры многомерных таблиц и эмбеддингов через проекцию в 2D.',
    ),
]

TOOL_BY_ID: dict[str, ToolSpec] = {t.tool_id: t for t in TOOLS}


def load_tool_class(spec: ToolSpec):
    mod = importlib.import_module(spec.module)
    return getattr(mod, spec.cls_name)


class CvPlusApp:
    """Главное окно консолидированного приложения cv+."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(f'cv+ v{__version__} — Коллекция интерактивных подборщиков параметров')
        self.root.geometry('980x680')
        self.root.minsize(820, 560)

        self.search_var = tk.StringVar(master=self.root, value='')
        self.cat_var = tk.StringVar(master=self.root, value='Все категории')
        self.autoload_var = tk.BooleanVar(master=self.root, value=True)
        default_img = extra_tuner.default_image_path()
        self.sample_path_var = tk.StringVar(
            master=self.root,
            value=str(default_img) if default_img else '',
        )

        self._filtered_specs: list[ToolSpec] = []
        self._orig_root_print = root_common.safe_print
        self._orig_extra_print = extra_tuner.safe_print
        self._install_print_hook()

        self._build_ui()
        self._refresh_list()
        self.root.protocol('WM_DELETE_WINDOW', self.on_close)

    def _install_print_hook(self):
        """Перехватывает вывод готового кода при закрытии утилит в панель лога."""
        def _hooked_print(*args, **kwargs):
            self._orig_root_print(*args, **kwargs)
            msg = ' '.join(str(a) for a in args)
            if self.root.winfo_exists():
                self._append_log(msg)

        root_common.safe_print = _hooked_print
        extra_tuner.safe_print = _hooked_print
        # Обновляем ссылки в уже импортированных модулях, если есть
        for mod_name in list(sys.modules):
            mod = sys.modules.get(mod_name)
            if mod is not None and hasattr(mod, 'safe_print'):
                if getattr(mod, 'safe_print') is self._orig_root_print:
                    setattr(mod, 'safe_print', _hooked_print)

    def _build_ui(self):
        style = ttk.Style(self.root)
        if 'clam' in style.theme_names():
            style.theme_use('clam')

        # Верхняя панель поиска и фильтрации
        top = ttk.Frame(self.root, padding=(12, 10, 12, 6))
        top.pack(fill='x')

        ttk.Label(top, text='🔍 Поиск:').pack(side='left')
        ent = ttk.Entry(top, textvariable=self.search_var, width=28)
        ent.pack(side='left', padx=(4, 14))
        ent.bind('<KeyRelease>', lambda _e: self._refresh_list())

        ttk.Label(top, text='Рубрика:').pack(side='left')
        cats = ['Все категории'] + list(dict.fromkeys(t.category for t in TOOLS))
        cb = ttk.Combobox(top, textvariable=self.cat_var, values=cats,
                          state='readonly', width=22)
        cb.pack(side='left', padx=(4, 14))
        cb.bind('<<ComboboxSelected>>', lambda _e: self._refresh_list())

        ttk.Checkbutton(
            top, text='Автозагрузка снимка:',
            variable=self.autoload_var,
        ).pack(side='left', padx=(4, 4))
        ttk.Button(
            top, text='📂 Выбрать снимок...',
            command=self._pick_default_image,
        ).pack(side='left')

        # Центральная таблица утилит
        mid = ttk.PanedWindow(self.root, orient='vertical')
        mid.pack(fill='both', expand=True, padx=12, pady=4)

        table_frame = ttk.Frame(mid)
        cols = ('category', 'title', 'id', 'sliders')
        self.tree = ttk.Treeview(table_frame, columns=cols,
                                 show='headings', height=13)
        self.tree.heading('category', text='Категория')
        self.tree.heading('title', text='Инструмент')
        self.tree.heading('id', text='ID (--tool)')
        self.tree.heading('sliders', text='Что настраиваем')

        self.tree.column('category', width=165, anchor='w')
        self.tree.column('title', width=225, anchor='w')
        self.tree.column('id', width=205, anchor='w')
        self.tree.column('sliders', width=345, anchor='w')

        sb = ttk.Scrollbar(table_frame, orient='vertical',
                           command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side='left', fill='both', expand=True)
        sb.pack(side='right', fill='y')

        self.tree.bind('<<TreeviewSelect>>', lambda _e: self._on_select())
        self.tree.bind('<Double-1>', lambda _e: self.open_selected())
        self.tree.bind('<Return>', lambda _e: self.open_selected())
        mid.add(table_frame, weight=3)

        # Нижняя панель: описание выбранного скрипта + лог готового кода
        bottom = ttk.Frame(mid)
        mid.add(bottom, weight=2)
        bottom.columnconfigure(0, weight=1)
        bottom.columnconfigure(1, weight=1)
        bottom.rowconfigure(1, weight=1)

        # Левая карточка — зачем нужен выбранный скрипт + кнопка запуска
        card = ttk.LabelFrame(bottom, text='О выбранном инструменте', padding=8)
        card.grid(row=0, column=0, rowspan=2, sticky='nsew', padx=(0, 6))
        card.columnconfigure(0, weight=1)
        card.rowconfigure(1, weight=1)

        self.lbl_tool_header = ttk.Label(
            card, text='', font=('TkDefaultFont', 11, 'bold'))
        self.lbl_tool_header.grid(row=0, column=0, sticky='w', pady=(0, 4))

        self.txt_desc = tk.Text(
            card, height=6, wrap='word', state='disabled',
            font=('TkDefaultFont', 10), relief='flat', padx=4, pady=4)
        self.txt_desc.grid(row=1, column=0, sticky='nsew')

        btn_bar = ttk.Frame(card)
        btn_bar.grid(row=2, column=0, sticky='ew', pady=(8, 0))
        ttk.Button(
            btn_bar, text='▶ Открыть утилиту (Enter / Двойной клик)',
            command=self.open_selected,
        ).pack(side='left', fill='x', expand=True)

        # Правая карточка — перехваченный готовый код при закрытии окон
        log_box = ttk.LabelFrame(
            bottom, text='📋 Готовый Python-код (появляется при закрытии утилиты)',
            padding=8)
        log_box.grid(row=0, column=1, rowspan=2, sticky='nsew', padx=(6, 0))
        log_box.columnconfigure(0, weight=1)
        log_box.rowconfigure(0, weight=1)

        self.txt_log = tk.Text(
            log_box, height=6, wrap='none', font=('monospace', 9))
        self.txt_log.grid(row=0, column=0, sticky='nsew')
        self.txt_log.insert(
            '1.0',
            '# Откройте любую утилиту, подберите ползунки и закройте её окно —\n'
            '# готовый к вставке Python-код появится здесь и в консоли.\n',
        )

        log_btns = ttk.Frame(log_box)
        log_btns.grid(row=1, column=0, sticky='ew', pady=(6, 0))
        ttk.Button(log_btns, text='📎 Копировать код',
                   command=self._copy_log).pack(side='left')
        ttk.Button(log_btns, text='🧹 Очистить',
                   command=self._clear_log).pack(side='left', padx=6)

        # Строка состояния
        self.status = ttk.Label(
            self.root, text='', font=('TkDefaultFont', 9), padding=(12, 2, 12, 6))
        self.status.pack(fill='x')

    def _pick_default_image(self):
        p = filedialog.askopenfilename(
            title='Выберите изображение для автозагрузки в CV-утилиты',
            filetypes=[('Изображения', '*.png *.jpg *.jpeg *.bmp *.webp'),
                       ('Все файлы', '*.*')])
        if p:
            self.sample_path_var.set(p)
            self.autoload_var.set(True)
            self.status.configure(text=f'Снимок по умолчанию: {p}')

    def _refresh_list(self):
        q = self.search_var.get().strip().lower()
        cat = self.cat_var.get()
        for item in self.tree.get_children():
            self.tree.delete(item)

        self._filtered_specs = []
        for spec in TOOLS:
            if cat != 'Все категории' and spec.category != cat:
                continue
            hay = f'{spec.tool_id} {spec.title} {spec.sliders_hint} {spec.why_needed}'.lower()
            if q and q not in hay:
                continue
            self._filtered_specs.append(spec)
            self.tree.insert(
                '', 'end', iid=spec.tool_id,
                values=(spec.category, spec.title, spec.tool_id, spec.sliders_hint),
            )

        if self._filtered_specs:
            first_id = self._filtered_specs[0].tool_id
            self.tree.selection_set(first_id)
            self._on_select()
        self.status.configure(
            text=f'Показано утилит: {len(self._filtered_specs)} из {len(TOOLS)}'
                 + (f'  |  Автоснимок: {Path(self.sample_path_var.get()).name}'
                    if self.autoload_var.get() and self.sample_path_var.get() else '')
        )

    def _selected_spec(self) -> ToolSpec | None:
        sel = self.tree.selection()
        if not sel:
            return None
        return TOOL_BY_ID.get(sel[0])

    def _on_select(self):
        spec = self._selected_spec()
        if spec is None:
            return
        self.lbl_tool_header.configure(text=f'{spec.title}  ({spec.tool_id})')
        self.txt_desc.configure(state='normal')
        self.txt_desc.delete('1.0', 'end')
        self.txt_desc.insert(
            '1.0',
            f'Зачем нужен:\n{spec.why_needed}\n\n'
            f'Параметры:\n{spec.sliders_hint}\n\n'
            f'CLI запуск:  python3 main.py --tool {spec.tool_id}',
        )
        self.txt_desc.configure(state='disabled')

    def open_selected(self):
        spec = self._selected_spec()
        if spec is None:
            return
        self.open_tool(spec)

    def open_tool(self, spec: ToolSpec, explicit_file: str | None = None):
        try:
            cls = load_tool_class(spec)
        except Exception as exc:
            messagebox.showerror(
                'Ошибка загрузки модуля',
                f'Не удалось загрузить {spec.module}.{spec.cls_name}:\n{exc}',
            )
            return

        # Повторно устанавливаем хук safe_print для только что импортированного модуля
        mod = sys.modules.get(spec.module)
        if mod is not None and hasattr(mod, 'safe_print'):
            setattr(mod, 'safe_print', root_common.safe_print)

        win = tk.Toplevel(self.root)
        app = cls(win)

        img_to_load = explicit_file
        if (img_to_load is None and spec.kind == 'image'
                and self.autoload_var.get()):
            cand = self.sample_path_var.get().strip()
            if cand and Path(cand).is_file():
                img_to_load = cand

        if img_to_load and hasattr(app, 'load_path'):
            # Для Stereo SGBM не перезаписываем демо-стереопару одиночным снимком без явного файла
            if explicit_file or spec.tool_id != 'stereo_sgbm_tuner':
                app.load_path(img_to_load)

        self.status.configure(text=f'Открыто окно: {spec.title}')
        return app

    def _append_log(self, msg: str):
        self.txt_log.insert('end', msg + '\n')
        self.txt_log.see('end')

    def _copy_log(self):
        content = self.txt_log.get('1.0', 'end').strip()
        self.root.clipboard_clear()
        self.root.clipboard_append(content)
        self.status.configure(text='Код скопирован в буфер обмена.')

    def _clear_log(self):
        self.txt_log.delete('1.0', 'end')

    def on_close(self):
        root_common.safe_print = self._orig_root_print
        extra_tuner.safe_print = self._orig_extra_print
        self.root.destroy()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='cvplus',
        description='cv+ — коллекция из 29 интерактивных подборщиков параметров OpenCV, звука, сигналов и ML.',
    )
    parser.add_argument(
        'file', nargs='?', default=None,
        help='Необязательный путь к файлу (изображению / WAV / CSV) при запуске с --tool',
    )
    parser.add_argument(
        '-t', '--tool', metavar='ID',
        help='Прямой запуск конкретной утилиты по ID (см. --list)',
    )
    parser.add_argument(
        '-l', '--list', action='store_true',
        help='Вывести список всех 29 утилит с их ID и выйти',
    )
    parser.add_argument(
        '-c', '--color', metavar='COLOR',
        help='Рассчитать HSV-диапазон для цвета (имя / #HEX / "(R,G,B)") и выйти',
    )
    parser.add_argument(
        '--tolerance', type=int, default=15,
        help='Допуск ±tolerance для --color (по умолчанию 15)',
    )
    parser.add_argument(
        '-v', '--version', action='version', version=f'cv+ {__version__}',
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.list:
        print(f'cv+ v{__version__} — доступные утилиты ({len(TOOLS)} шт.):\n')
        cur_cat = None
        for spec in TOOLS:
            if spec.category != cur_cat:
                cur_cat = spec.category
                print(f'[{cur_cat}]')
            print(f'  {spec.tool_id:30s} — {spec.title}')
        return 0

    if args.color:
        import шпора
        lo, hi = шпора.get_hsv_ranges(args.color, tolerance=args.tolerance)
        return 0 if lo is not None else 1

    if args.tool:
        key = args.tool.strip().lower().removesuffix('.py')
        spec = TOOL_BY_ID.get(key)
        if spec is None:
            print(f"Неизвестная утилита: '{args.tool}'. Запустите с --list для списка ID.",
                  file=sys.stderr)
            return 2
        cls = load_tool_class(spec)
        root = tk.Tk()
        app = cls(root)
        if args.file and Path(args.file).is_file() and hasattr(app, 'load_path'):
            app.load_path(args.file)
        root.mainloop()
        return 0

    root = tk.Tk()
    launcher = CvPlusApp(root)
    if args.file and Path(args.file).is_file():
        launcher.sample_path_var.set(str(Path(args.file).resolve()))
    root.mainloop()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
