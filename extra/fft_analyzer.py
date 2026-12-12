"""FFT Analyzer — спектрограмма STFT и частотный срез сигнала в реальном времени."""
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
import numpy as np

try:
    from _tuner import (
        PlotCanvas,
        TunerBase,
        add_title,
        load_audio_wav,
        load_csv_numeric,
        make_demo_audio,
    )
except ImportError:
    from extra._tuner import (
        PlotCanvas,
        TunerBase,
        add_title,
        load_audio_wav,
        load_csv_numeric,
        make_demo_audio,
    )


def _get_win(name: str, n: int) -> np.ndarray:
    if name == 'hann':
        return np.hanning(n)
    if name == 'hamming':
        return np.hamming(n)
    if name == 'blackman':
        return np.blackman(n)
    if name == 'bartlett':
        return np.bartlett(n)
    return np.ones(n, dtype=np.float64)


def _compute_spectrogram(x: np.ndarray, sr: int, win_name: str,
                         nperseg: int, noverlap: int):
    try:
        from scipy.signal import spectrogram  # type: ignore
        return spectrogram(x, fs=sr, window=win_name,
                           nperseg=nperseg, noverlap=noverlap)
    except Exception:
        step = max(1, nperseg - noverlap)
        win = _get_win(win_name, nperseg)
        win_norm = max(1e-12, float(np.sum(win ** 2)) * sr)
        starts = range(0, max(1, len(x) - nperseg + 1), step)
        frames = np.array([x[s:s + nperseg] * win for s in starts])
        if frames.ndim != 2 or len(frames) == 0:
            pad_x = np.pad(x, (0, max(0, nperseg - len(x))))[:nperseg]
            frames = (pad_x * win)[None, :]
        spec = (np.abs(np.fft.rfft(frames, axis=1)) ** 2) / win_norm
        freqs = np.fft.rfftfreq(nperseg, d=1.0 / sr)
        times = (np.arange(len(frames)) * step + nperseg * 0.5) / sr
        return freqs, times, spec.T


class FftAnalyzer(TunerBase):
    title = 'FFT Analyzer (Spectrogram + Slice)'
    panels = 2
    filetypes = [('WAV / CSV', '*.wav *.csv *.txt'), ('Все файлы', '*.*')]
    load_button_text = '📂 Загрузить WAV / CSV'
    save_button_text = '💾 Сохранить график PNG'

    choices = [
        ('window', 'Окно STFT',
         ['hann', 'hamming', 'blackman', 'bartlett', 'boxcar'], 'hann'),
        ('scale', 'Шкала', ['Log (дБ)', 'Linear'], 'Log (дБ)'),
    ]
    sliders = [
        ('nperseg', 'nperseg', 64, 1024, 256, 64),
        ('overlap_pct', 'overlap (%)', 0, 90, 60, 5),
        ('slice_pct', 'Срез t (%)', 0, 100, 45, 1),
        ('fmax_pct', 'Макс. част.%', 10, 100, 100, 5),
    ]

    def __init__(self, root):
        self.signal: np.ndarray | None = None
        self.sr: int = 16000
        super().__init__(root)
        self.load_demo()

    def _build_extra_buttons(self, left: ttk.Frame, row: int) -> int:
        ttk.Button(left, text='🎵 Демо (ЛЧМ-чирп + гармоники)',
                   command=self.load_demo).grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=(0, 8))
        return row + 1

    def load_demo(self):
        self.signal, self.sr = make_demo_audio(sr=16000, duration=2.0)
        self.root.title(f'{self.title} — Демо-сигнал (16 кГц)')
        self.update()

    def load_path(self, p: str) -> bool:
        if p.lower().endswith('.wav'):
            data, sr = load_audio_wav(p)
            if data is None or sr is None or len(data) < 64:
                messagebox.showerror('Ошибка', f'Не удалось прочитать WAV:\n{p}')
                return False
            self.signal = data[:sr * 6]
            self.sr = sr
        else:
            arr, _ = load_csv_numeric(p)
            if arr is None or len(arr) < 64:
                messagebox.showerror('Ошибка', f'Нужно >=64 отсчётов в CSV:\n{p}')
                return False
            if arr.shape[1] >= 2:
                dt = float(np.median(np.diff(arr[:, 0])))
                self.sr = max(1, int(round(1.0 / dt))) if dt > 1e-9 else 1000
                self.signal = arr[:, 1]
            else:
                self.sr = 1000
                self.signal = arr[:, 0]
        self.path = p
        self.root.title(f'{self.title} — {Path(p).name} (fs={self.sr} Гц)')
        self.update()
        return True

    def has_data(self) -> bool:
        return self.signal is not None

    def update(self):
        if self.signal is None:
            return
        win_name = self.get('window')
        is_log = self.get('scale').startswith('Log')
        nperseg = min(len(self.signal), self.get('nperseg'))
        noverlap = int(round(nperseg * self.get('overlap_pct') / 100.0))
        noverlap = min(nperseg - 1, max(0, noverlap))

        freqs, times, sxx = _compute_spectrogram(
            self.signal, self.sr, win_name, nperseg, noverlap)

        fmax_ratio = self.get('fmax_pct') / 100.0
        n_f = max(4, int(round(len(freqs) * fmax_ratio)))
        freqs_v = freqs[:n_f]
        sxx_v = sxx[:n_f, :]

        if is_log:
            mat = 10.0 * np.log10(np.maximum(1e-12, sxx_v))
            vmin = max(float(mat.max()) - 75.0, float(mat.min()))
            vmax = float(mat.max()) + 1e-6
            ylabel = 'СПМ (дБ/Гц)'
        else:
            mat = np.sqrt(np.maximum(0.0, sxx_v))
            vmin, vmax = 0.0, float(mat.max()) + 1e-9
            ylabel = 'Амплитуда'

        norm_u8 = np.clip((mat - vmin) / max(1e-9, vmax - vmin) * 255.0,
                          0, 255).astype(np.uint8)
        # Переворачиваем ось частот снизу вверх
        spec_flipped = norm_u8[::-1, :]
        spec_h, spec_w = 276, self.panel_width
        heat = cv2.applyColorMap(
            cv2.resize(spec_flipped, (spec_w, spec_h),
                       interpolation=cv2.INTER_LINEAR),
            cv2.COLORMAP_INFERNO,
        )

        n_t = mat.shape[1]
        t_idx = min(n_t - 1, int(round((n_t - 1) * self.get('slice_pct') / 100.0)))
        cx = int(round(t_idx / max(1, n_t - 1) * (spec_w - 1)))
        cv2.line(heat, (cx, 0), (cx, spec_h - 1), (255, 240, 70), 2)
        t_val = float(times[t_idx]) if len(times) else 0.0
        p1 = add_title(
            np.vstack([np.zeros((24, spec_w, 3), dtype=np.uint8), heat]),
            f'Спектрограмма (0..{freqs_v[-1]:.0f} Гц, срез t={t_val:.2f} с)',
        )

        # Панель 2: срез спектра в момент t_idx
        slice_y = mat[:, t_idx]
        peak_i = int(np.argmax(slice_y))
        peak_f = float(freqs_v[peak_i])

        c2 = PlotCanvas(width=self.panel_width, height=300)
        c2.set_limits(float(freqs_v[0]), float(freqs_v[-1]), vmin, vmax * 1.03 if not is_log else vmax + 3.0)
        c2.draw_axes(xlabel='Частота (Гц)', ylabel=ylabel)
        c2.plot_line(freqs_v, slice_y, color=(80, 230, 120), thickness=2,
                     label=f't = {t_val:.2f} с')
        c2.vline(peak_f, color=(80, 210, 255), thickness=1)
        p2 = c2.finish(f'Срез спектра | пик = {peak_f:.0f} Гц')

        self.result = np.hstack([p1, p2])
        self.render_panels([p1, p2])
        self.info.configure(
            text=f'STFT window={win_name}, nperseg={nperseg}, '
                 f'noverlap={noverlap}  |  срез t={t_val:.2f} с, '
                 f'доминирующая частота = {peak_f:.1f} Гц')

    def code_lines(self):
        win_name = self.get('window')
        nperseg = self.get('nperseg')
        noverlap = int(round(nperseg * self.get('overlap_pct') / 100.0))
        return [
            'Значения при выходе (FFT Analyzer):',
            '-' * 56,
            f'  window   = {win_name!r}',
            f'  nperseg  = {nperseg}',
            f'  noverlap = {noverlap}',
            f'  fs       = {self.sr}',
            '-' * 56,
            'Готовый код:',
            '  from scipy.signal import spectrogram',
            (f'  f, t, Sxx = spectrogram(signal, fs={self.sr}, '
             f'window={win_name!r}, nperseg={nperseg}, noverlap={noverlap})'),
            '  Sxx_db = 10 * np.log10(np.maximum(1e-12, Sxx))',
        ]


if __name__ == '__main__':
    root = tk.Tk()
    FftAnalyzer(root)
    root.mainloop()
