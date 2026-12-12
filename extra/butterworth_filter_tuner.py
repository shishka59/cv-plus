"""Butterworth Filter Tuner — фильтрация звука Баттерворта (waveform + спектр до/после)."""
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

try:
    from _tuner import (
        PlotCanvas,
        TunerBase,
        load_audio_wav,
        make_demo_audio,
        save_audio_wav,
    )
except ImportError:
    from extra._tuner import (
        PlotCanvas,
        TunerBase,
        load_audio_wav,
        make_demo_audio,
        save_audio_wav,
    )


def _design_butter_sos_numpy(order: int, wn, btype: str) -> np.ndarray:
    """Точный синтез Баттерворта в виде каскада SOS через билинейное преобразование."""
    n = max(1, int(order))
    k = np.arange(1, n + 1, dtype=np.float64)
    proto_p = np.exp(1j * np.pi * (2 * k + n - 1) / (2 * n))  # Re < 0

    fs2 = 2.0
    if btype in ('lowpass', 'highpass'):
        w_c = 2.0 * np.tan(np.pi * float(wn) / 2.0)
        if btype == 'lowpass':
            pa = w_c * proto_p
            za = np.array([], dtype=np.complex128)
            k_a = float(w_c ** n)
        else:
            pa = w_c / proto_p
            za = np.zeros(n, dtype=np.complex128)
            k_a = 1.0
    else:
        w1 = 2.0 * np.tan(np.pi * float(wn[0]) / 2.0)
        w2 = 2.0 * np.tan(np.pi * float(wn[1]) / 2.0)
        bw = max(1e-6, w2 - w1)
        w02 = w1 * w2
        if btype == 'bandpass':
            b_term = bw * proto_p
            disc = np.lib.scimath.sqrt(b_term * b_term - 4.0 * w02)
            pa = np.concatenate([(b_term + disc) * 0.5, (b_term - disc) * 0.5])
            za = np.zeros(n, dtype=np.complex128)
            k_a = float(bw ** n)
        else:  # bandstop
            b_term = bw / proto_p
            disc = np.lib.scimath.sqrt(b_term * b_term - 4.0 * w02)
            pa = np.concatenate([(b_term + disc) * 0.5, (b_term - disc) * 0.5])
            w0 = np.sqrt(w02)
            za = np.concatenate([1j * w0 * np.ones(n), -1j * w0 * np.ones(n)])
            k_a = 1.0

    # Билинейное отображение s -> z
    deg_diff = len(pa) - len(za)
    zd = (fs2 + za) / (fs2 - za)
    if deg_diff > 0:
        zd = np.concatenate([zd, -np.ones(deg_diff, dtype=np.complex128)])
    pd = (fs2 + pa) / (fs2 - pa)
    prod_p = np.real(np.prod(fs2 - pa))
    prod_z = np.real(np.prod(fs2 - za)) if len(za) else 1.0
    kd = float(k_a * prod_z / max(1e-30, prod_p))

    # Группировка комплексно-сопряжённых полюсов и нулей в биквадратные секции
    def _pair_roots(roots: np.ndarray) -> list[np.ndarray]:
        rem = list(roots)
        sections = []
        while rem:
            r1 = rem.pop(0)
            if abs(r1.imag) > 1e-8 and rem:
                idx = int(np.argmin([abs(r - np.conj(r1)) for r in rem]))
                r2 = rem.pop(idx)
                coeffs = np.real(np.poly([r1, r2]))
            elif rem and abs(rem[0].imag) <= 1e-8:
                r2 = rem.pop(0)
                coeffs = np.real(np.poly([r1, r2]))
            else:
                coeffs = np.array([1.0, -float(np.real(r1)), 0.0])
            if len(coeffs) == 2:
                coeffs = np.array([coeffs[0], coeffs[1], 0.0])
            sections.append(coeffs)
        return sections

    den_secs = _pair_roots(pd)
    num_secs = _pair_roots(zd)
    while len(num_secs) < len(den_secs):
        num_secs.append(np.array([1.0, 0.0, 0.0]))

    n_sec = len(den_secs)
    g = kd ** (1.0 / max(1, n_sec))
    sos = np.zeros((n_sec, 6), dtype=np.float64)
    for i in range(n_sec):
        sos[i, :3] = num_secs[i] * g
        sos[i, 3:] = den_secs[i]
    return sos


def _biquad_pass(sec: np.ndarray, x: np.ndarray) -> np.ndarray:
    b0, b1, b2, _a0, a1, a2 = sec
    y = np.empty_like(x)
    z1 = 0.0
    z2 = 0.0
    for i in range(len(x)):
        xi = float(x[i])
        yi = b0 * xi + z1
        z1 = b1 * xi - a1 * yi + z2
        z2 = b2 * xi - a2 * yi
        y[i] = yi
    return y


def _apply_butter(audio: np.ndarray, sr: int, order: int,
                  low_hz: float, high_hz: float, btype: str) -> np.ndarray:
    nyq = max(10.0, 0.5 * sr)
    lo = max(1.0, min(nyq * 0.88, float(low_hz)))
    hi = max(lo + max(2.0, nyq * 0.04), min(nyq * 0.96, float(high_hz)))
    wn = (lo / nyq if btype in ('lowpass', 'highpass')
          else [lo / nyq, hi / nyq])

    try:
        from scipy.signal import butter, sosfiltfilt  # type: ignore
        sos = butter(order, wn, btype=btype, output='sos')
        return sosfiltfilt(sos, audio)
    except Exception:
        sos = _design_butter_sos_numpy(order, wn, btype)
        pad = min(len(audio) - 1, 3 * max(4, len(sos) * 3))
        y = np.pad(audio, pad, mode='reflect')
        for sec in sos:
            y = _biquad_pass(sec, y)
        y = y[::-1].copy()
        for sec in sos:
            y = _biquad_pass(sec, y)
        y = y[::-1]
        return y[pad:len(y) - pad] if pad > 0 else y


class ButterworthFilterTuner(TunerBase):
    title = 'Butterworth Filter Tuner'
    panels = 2
    filetypes = [('WAV аудио', '*.wav'), ('Все файлы', '*.*')]
    load_button_text = '📂 Загрузить WAV'
    save_button_text = '💾 Сохранить WAV'

    choices = [
        ('btype', 'Тип фильтра',
         ['lowpass', 'highpass', 'bandpass', 'bandstop'], 'lowpass'),
    ]
    sliders = [
        ('order', 'order', 1, 8, 4, 1),
        ('low_cut', 'cutoff / f_low', 30, 7500, 450, 10),
        ('high_cut', 'f_high (band)', 80, 7800, 2200, 10),
        ('zoom_ms', 'Окно (мс)', 15, 400, 70, 5),
    ]

    def __init__(self, root):
        self.audio: np.ndarray | None = None
        self.filtered: np.ndarray | None = None
        self.sr: int = 16000
        super().__init__(root)
        self.load_demo()

    def _build_extra_buttons(self, left: ttk.Frame, row: int) -> int:
        ttk.Button(left, text='🎵 Демо-сигнал (аккорд + шум)',
                   command=self.load_demo).grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=(0, 4))
        row += 1
        ttk.Button(left, text='🖼 Сохранить график PNG',
                   command=super().save_result).grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=(0, 8))
        return row + 1

    def load_demo(self):
        self.audio, self.sr = make_demo_audio(sr=16000, duration=1.5)
        self.root.title(f'{self.title} — Демо-сигнал (16 кГц)')
        self.update()

    def load_path(self, p: str) -> bool:
        data, sr = load_audio_wav(p)
        if data is None or sr is None or len(data) < 32:
            messagebox.showerror('Ошибка', f'Не удалось прочитать WAV:\n{p}')
            return False
        # Ограничиваем предпросмотр первыми 4 секундами для мгновенного отклика
        self.sr = sr
        self.audio = data[:sr * 4]
        self.path = p
        self.root.title(f'{self.title} — {Path(p).name} ({sr} Гц)')
        self.update()
        return True

    def has_data(self) -> bool:
        return self.audio is not None

    def update(self):
        if self.audio is None:
            return
        btype = self.get('btype')
        order = self.get('order')
        nyq = 0.5 * self.sr
        lo = min(float(self.get('low_cut')), nyq * 0.94)
        hi = min(max(lo + 30.0, float(self.get('high_cut'))), nyq * 0.97)

        self.filtered = _apply_butter(self.audio, self.sr, order, lo, hi, btype)

        n_show = max(32, min(len(self.audio),
                             int(self.sr * self.get('zoom_ms') / 1000.0)))
        t_ms = np.arange(n_show, dtype=np.float64) * 1000.0 / self.sr

        c1 = PlotCanvas(width=self.panel_width, height=300)
        ymax = max(0.1, float(np.max(np.abs(self.audio[:n_show]))) * 1.15)
        c1.set_limits(0.0, float(t_ms[-1]), -ymax, ymax)
        c1.draw_axes(xlabel='Время (мс)', ylabel='Амплитуда')
        c1.plot_line(t_ms, self.audio[:n_show], color=(130, 140, 165),
                     thickness=1, label='До фильтра')
        c1.plot_line(t_ms, self.filtered[:n_show], color=(80, 235, 110),
                     thickness=2, label='После Баттерворта')
        p1 = c1.finish(f'Осциллограмма ({self.get("zoom_ms")} мс)')

        # Спектры мощности до/после в дБ
        n_fft = min(len(self.audio), 4096)
        win = np.hanning(n_fft)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / self.sr)
        sp_in = 20.0 * np.log10(
            np.maximum(1e-6, np.abs(np.fft.rfft(self.audio[:n_fft] * win)) / (n_fft * 0.5)))
        sp_out = 20.0 * np.log10(
            np.maximum(1e-6, np.abs(np.fft.rfft(self.filtered[:n_fft] * win)) / (n_fft * 0.5)))

        c2 = PlotCanvas(width=self.panel_width, height=300)
        f_top = min(nyq, 8000.0)
        c2.set_limits(0.0, f_top, -95.0, 5.0)
        c2.draw_axes(xlabel='Частота (Гц)', ylabel='дБ')
        mask_f = freqs <= f_top
        c2.plot_line(freqs[mask_f], sp_in[mask_f], color=(130, 140, 165),
                     thickness=1, label='Спектр ДО')
        c2.plot_line(freqs[mask_f], sp_out[mask_f], color=(255, 195, 55),
                     thickness=2, label='Спектр ПОСЛЕ')
        c2.vline(lo, color=(80, 120, 255), thickness=1)
        if btype in ('bandpass', 'bandstop'):
            c2.vline(hi, color=(80, 120, 255), thickness=1)
        p2 = c2.finish(f'Спектр ({btype}, order={order})')

        self.result = np.hstack([p1, p2])
        self.render_panels([p1, p2])

        rms_in = float(np.sqrt(np.mean(self.audio ** 2)))
        rms_out = float(np.sqrt(np.mean(self.filtered ** 2)))
        cut_str = (f'{lo:.0f}..{hi:.0f} Гц'
                   if btype in ('bandpass', 'bandstop') else f'{lo:.0f} Гц')
        self.info.configure(
            text=f'Butterworth {btype} (order={order}, fc={cut_str}, fs={self.sr} Гц)  '
                 f'|  RMS: {rms_in:.3f} → {rms_out:.3f}')

    def save_result(self):
        if self.filtered is None:
            messagebox.showwarning('Нет данных', 'Сначала загрузите сигнал.')
            return
        p = filedialog.asksaveasfilename(
            title='Сохранить отфильтрованный WAV',
            defaultextension='.wav',
            filetypes=[('WAV аудио', '*.wav')])
        if not p:
            return
        if save_audio_wav(p, self.filtered, self.sr):
            messagebox.showinfo('Сохранено', p)
        else:
            messagebox.showerror('Ошибка', f'Не удалось сохранить WAV:\n{p}')

    def code_lines(self):
        btype = self.get('btype')
        order = self.get('order')
        lo = self.get('low_cut')
        hi = max(lo + 30, self.get('high_cut'))
        wn_code = f'[{lo}, {hi}]' if btype in ('bandpass', 'bandstop') else f'{lo}'
        return [
            'Значения при выходе (Butterworth Filter Tuner):',
            '-' * 56,
            f'  btype  = {btype!r}',
            f'  order  = {order}',
            f'  cutoff = {wn_code} Гц (fs={self.sr})',
            '-' * 56,
            'Готовый код:',
            '  from scipy.signal import butter, sosfiltfilt',
            f'  sos = butter({order}, {wn_code}, btype={btype!r}, fs={self.sr}, output="sos")',
            '  filtered = sosfiltfilt(sos, audio)',
        ]


if __name__ == '__main__':
    root = tk.Tk()
    ButterworthFilterTuner(root)
    root.mainloop()
