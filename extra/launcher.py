"""Лаунчер всех 26 утилит из папки extra/ в едином компактном окне."""
from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import ttk


_HERE = Path(__file__).resolve().parent

CATALOG: list[tuple[str, str, str]] = [
    # (Категория, Файл, Описание)
    ('🥇 Топ-5 OpenCV', 'threshold_picker.py',
     'Threshold Picker — бинаризация (global / Otsu / Triangle / adaptive)'),
    ('🥇 Топ-5 OpenCV', 'blur_tuner.py',
     'Blur Tuner — сглаживание (Gaussian / Median / Bilateral / Box)'),
    ('🥇 Топ-5 OpenCV', 'morphology_tuner.py',
     'Morphology Tuner — морфология (erode / dilate / open / close / ...)'),
    ('🥇 Топ-5 OpenCV', 'hough_tuner.py',
     'Hough Lines/Circles Tuner — поиск прямых и окружностей Хафа'),
    ('🥇 Топ-5 OpenCV', 'contour_filter.py',
     'Contour Filter — фильтрация контуров (площадь, периметр, округлость)'),

    ('🖼️ Расширенный CV', 'color_space_explorer.py',
     'Color Space Explorer — каналы BGR / RGB / HSV / LAB / YCrCb / HLS / XYZ'),
    ('🖼️ Расширенный CV', 'clahe_tuner.py',
     'CLAHE Tuner — локальное адаптивное выравнивание гистограммы'),
    ('🖼️ Расширенный CV', 'perspective_warp_picker.py',
     'Perspective Warp Picker — 4 угла мышью + матрица getPerspectiveTransform'),
    ('🖼️ Расширенный CV', 'template_match_tuner.py',
     'Template Match Tuner — поиск шаблона на сцене и карта отклика'),
    ('🖼️ Расширенный CV', 'feature_detector_comparator.py',
     'Feature Detector Comparator — сравнение ORB / SIFT / AKAZE / BRISK'),
    ('🖼️ Расширенный CV', 'bg_subtraction_tuner.py',
     'Background Subtraction Tuner — MOG2 / KNN (видео, камера, вирт. фон)'),
    ('🖼️ Расширенный CV', 'stereo_sgbm_tuner.py',
     'Stereo SGBM Tuner — настройка карты диспаритета StereoSGBM'),
    ('🖼️ Расширенный CV', 'optical_flow_tuner.py',
     'Optical Flow Tuner — плотный оптический поток Farneback'),
    ('🖼️ Расширенный CV', 'histogram_viewer.py',
     'Histogram Viewer — гистограмма каналов + кривая CDF'),

    ('🎥 Видео и камера', 'camera_exposure_tuner.py',
     'Camera Exposure Tuner — CAP_PROP_EXPOSURE / GAIN / BRIGHTNESS / CONTRAST'),
    ('🎥 Видео и камера', 'video_codec_comparator.py',
     'Video Codec Comparator — сравнение кодеков FourCC (размер, кбит/с, PSNR)'),
    ('🎥 Видео и камера', 'framerate_resolution_picker.py',
     'Frame Rate / Resolution Picker — реальный FPS против cap.get(CAP_PROP_FPS)'),

    ('🔊 Звук', 'butterworth_filter_tuner.py',
     'Butterworth Filter Tuner — фильтр Баттерворта (осциллограмма + спектр)'),
    ('🔊 Звук', 'fft_window_comparator.py',
     'FFT Window Comparator — спектральная утечка окон Hann / Hamming / Blackman'),
    ('🔊 Звук', 'eq_compressor_tuner.py',
     'EQ / Compressor Tuner — 5-полосный эквалайзер и динамический компрессор'),

    ('📈 Сигналы и данные', 'curve_fit_starter.py',
     'Curve Fit Starter — нелинейная аппроксимация CSV, остатки и curve_fit'),
    ('📈 Сигналы и данные', 'peak_finder_tuner.py',
     'Peak Finder Tuner — поиск пиков (height, distance, prominence, width)'),
    ('📈 Сигналы и данные', 'fft_analyzer.py',
     'FFT Analyzer — спектрограмма STFT + интерактивный частотный срез'),

    ('🤖 ML и данные', 'cluster_visualizer.py',
     'Cluster Visualizer (2D) — кластеризация KMeans / DBSCAN / Agglomerative'),
    ('🤖 ML и данные', 'classifier_threshold_picker.py',
     'Classifier Threshold Picker — ROC-кривая (AUC) и матрица ошибок'),
    ('🤖 ML и данные', 'pca_tsne_explorer.py',
     'PCA / t-SNE Explorer — 2D-проекция многомерных датасетов'),
]


class ExtraLauncher:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title('cv+ extra — Каталог 26 утилит')
        self.root.geometry('760x520')

        top = ttk.Frame(root, padding=10)
        top.pack(fill='both', expand=True)

        cols = ('category', 'script', 'desc')
        self.tree = ttk.Treeview(top, columns=cols, show='headings', height=18)
        self.tree.heading('category', text='Категория')
        self.tree.heading('script', text='Файл')
        self.tree.heading('desc', text='Назначение')
        self.tree.column('category', width=145, anchor='w')
        self.tree.column('script', width=215, anchor='w')
        self.tree.column('desc', width=370, anchor='w')

        sb = ttk.Scrollbar(top, orient='vertical', command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side='left', fill='both', expand=True)
        sb.pack(side='right', fill='y')

        for idx, item in enumerate(CATALOG):
            self.tree.insert('', 'end', iid=str(idx), values=item)
        self.tree.selection_set('0')
        self.tree.bind('<Double-1>', lambda _e: self.launch_selected())

        bar = ttk.Frame(root, padding=(10, 0, 10, 10))
        bar.pack(fill='x')
        ttk.Button(bar, text='▶ Запустить выбранную утилиту',
                   command=self.launch_selected).pack(side='left')
        self.status = ttk.Label(
            bar, text='Двойной клик по строке или кнопка запускает утилиту')
        self.status.pack(side='right')

    def launch_selected(self):
        sel = self.tree.selection()
        if not sel:
            return
        _cat, script, _desc = CATALOG[int(sel[0])]
        target = _HERE / script
        subprocess.Popen([sys.executable, str(target)], cwd=str(_HERE.parent))
        self.status.configure(text=f'Запущено: extra/{script}')


if __name__ == '__main__':
    root = tk.Tk()
    ExtraLauncher(root)
    root.mainloop()
