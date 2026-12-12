"""FFT Window Comparator — наглядное сравнение спектральной утечки разных окон БПФ."""
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

try:
    from _tuner import PlotCanvas, TunerBase, load_audio_wav
except ImportError:
    from extra._tuner import PlotCanvas, TunerBase, load_audio_wav


def _make_window(name: str, n: int, beta: float = 8.6) -> np.ndarray:
    if name == 'Hann':
        return np.hanning(n)
    if name == 'Hamming':
        return np.hamming(n)
    if name == 'Blackman':
        return np.blackman(n)
    if name == 'Bartlett':
        return np.bartlett(n)
    if name == 'Kaiser':
        return np.kaiser(n, beta)
    return np.ones(n, dtype=np.float64)


class FftWindowComparator(TunerBase):
    title = 'FFT Window Comparator'
    panels = 2
    filetypes = [('WAV аудио', '*.wav'), ('Все файлы', '*.*')]
    load_button_text = '📂 Загрузить WAV'
    save_button_text = '💾 Сохранить график PNG'

    choices = [
        ('win_a', 'Окно A',
         ['Hann', 'Hamming', 'Blackman', 'Bartlett', 'Kaiser', 'Rectangular'],
         'Hann'),
        ('win_b', 'Окно B',
         ['Rectangular', 'Hann', 'Hamming', 'Blackman', 'Bartlett', 'Kaiser'],
         'Rectangular'),
    ]
    sliders = [
        ('n_pts', 'Размер окна N', 128, 2048, 512, 64),
        ('bin_freq', 'Тон 1 (бины)', 8.0, 90.0, 24.50, 0.10),
        ('tone2_db', 'Тон 2 (дБ)', -80, 0, -42, 1),
        ('kaiser_beta', 'Kaiser beta', 0.0, 18.0, 8.6, 0.2),
        ('floor_db', 'Порог дБ', -120, -40, -95, 5),
    ]

    def __init__(self, root):
        self.wav_signal: np.ndarray | None = None
        self.sr: int = 16000
        self._use_wav = False
        super().__init__(root)
        self.update()

    def _build_extra_buttons(self, left: ttk.Frame, row: int) -> int:
        ttk.Button(left, text='🎵 Двухтоновый тест утечки',
                   command=self.use_synth).grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=(0, 8))
        return row + 1

    def use_synth(self):
        self._use_wav = False
        self.root.title(self.title)
        self.update()

    def load_path(self, p: str) -> bool:
        data, sr = load_audio_wav(p)
        if data is None or sr is None or len(data) < 8:
            messagebox.showerror('Ошибка', f'Не удалось прочитать WAV:\n{p}')
            return False
        self.wav_signal = data
        self.sr = sr
        self._use_wav = True
        self.root.title(f'{self.title} — {Path(p).name}')
        self.update()
        return True

    def has_data(self) -> bool:
        return True

    def update(self):
        n = self.get('n_pts')
        f_bin = self.get('bin_freq')
        t2_db = self.get('tone2_db')
        beta = self.get('kaiser_beta')
        floor_db = float(self.get('floor_db'))
        win_a_name = self.get('win_a')
        win_b_name = self.get('win_b')

        wa = _make_window(win_a_name, n, beta)
        wb = _make_window(win_b_name, n, beta)

        if self._use_wav and self.wav_signal is not None and len(self.wav_signal) > 0:
            if len(self.wav_signal) >= n:
                seg = self.wav_signal[:n]
            else:
                seg = np.pad(self.wav_signal, (0, n - len(self.wav_signal)))
        else:
            idx = np.arange(n, dtype=np.float64)
            amp2 = 10.0 ** (t2_db / 20.0)
            seg = (np.sin(2.0 * np.pi * f_bin * idx / n)
                   + amp2 * np.sin(2.0 * np.pi * (f_bin + 6.0) * idx / n))

        # Панель 1: форма окон во временной области + ENBW
        c1 = PlotCanvas(width=self.panel_width, height=300)
        c1.set_limits(0, n - 1, -0.05, 1.12)
        c1.draw_axes(xlabel='Отсчёт n', ylabel='w[n]')
        ns = np.arange(n, dtype=np.float64)
        c1.plot_line(ns, wa, color=(80, 235, 110), thickness=2, label=win_a_name)
        c1.plot_line(ns, wb, color=(90, 125, 255), thickness=2, dashed=True,
                     label=win_b_name)
        enbw_a = n * float(np.sum(wa ** 2)) / max(1e-12, float(np.sum(wa)) ** 2)
        enbw_b = n * float(np.sum(wb ** 2)) / max(1e-12, float(np.sum(wb)) ** 2)
        c1.text(c1.x0 + 10, c1.y0 + 10,
                f'ENBW: {win_a_name}={enbw_a:.2f} бина | {win_b_name}={enbw_b:.2f} бина',
                (225, 230, 242), 11)
        p1 = c1.finish(f'Окна во времени (N={n})')

        # Панель 2: спектр с 8x zero-padding для отрисовки лепестков
        n_fft = n * 8
        bins_axis = np.arange(n_fft // 2 + 1, dtype=np.float64) / 8.0

        def _spec_db(w: np.ndarray) -> np.ndarray:
            cg = max(1e-9, float(np.sum(w)) * 0.5)
            mag = np.abs(np.fft.rfft(seg * w, n=n_fft)) / cg
            return np.clip(20.0 * np.log10(np.maximum(1e-9, mag)), floor_db, 5.0)

        sa = _spec_db(wa)
        sb = _spec_db(wb)
        max_bin_view = min(float(n // 2), max(60.0, f_bin + 35.0)
                           if not self._use_wav else float(n // 2))
        mask = bins_axis <= max_bin_view

        c2 = PlotCanvas(width=self.panel_width, height=300)
        c2.set_limits(0.0, max_bin_view, floor_db, 4.0)
        c2.draw_axes(xlabel='Частота (бины БПФ)', ylabel='Амплитуда (дБ)')
        c2.plot_line(bins_axis[mask], sb[mask], color=(90, 125, 255),
                     thickness=1, label=win_b_name)
        c2.plot_line(bins_axis[mask], sa[mask], color=(80, 235, 110),
                     thickness=2, label=win_a_name)
        if not self._use_wav:
            c2.vline(f_bin + 6.0, color=(60, 220, 255), thickness=1)
        p2 = c2.finish(f'Спектр утечки: {win_a_name} vs {win_b_name}')

        self.result = np.hstack([p1, p2])
        self.render_panels([p1, p2])
        self.info.configure(
            text=f'{win_a_name} (ENBW={enbw_a:.2f}) vs {win_b_name} '
                 f'(ENBW={enbw_b:.2f})  |  N={n}, тон1={f_bin:.2f} бина, '
                 f'тон2={t2_db} дБ')

    def code_lines(self):
        w = self.get('win_a')
        n = self.get('n_pts')
        beta = self.get('kaiser_beta')
        fn_map = {
            'Hann': f'np.hanning({n})',
            'Hamming': f'np.hamming({n})',
            'Blackman': f'np.blackman({n})',
            'Bartlett': f'np.bartlett({n})',
            'Kaiser': f'np.kaiser({n}, {beta})',
            'Rectangular': f'np.ones({n})',
        }
        return [
            'Значения при выходе (FFT Window Comparator):',
            '-' * 56,
            f'  window = {w!r}',
            f'  N      = {n}',
            '-' * 56,
            'Готовый код:',
            f'  win = {fn_map[w]}',
            '  coherent_gain = win.sum() / 2.0',
            '  spec_db = 20 * np.log10(np.maximum(1e-9, np.abs(np.fft.rfft(x[:len(win)] * win)) / coherent_gain))',
        ]


if __name__ == '__main__':
    root = tk.Tk()
    FftWindowComparator(root)
    root.mainloop()
