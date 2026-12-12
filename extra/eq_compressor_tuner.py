"""EQ / Compressor Tuner — 5-полосный эквалайзер и динамический компрессор."""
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


def _rbj_biquad(kind: str, f0: float, sr: int, db_gain: float,
                q: float = 1.0) -> np.ndarray:
    """Коэффициенты биквадратного фильтра по RBJ Audio EQ Cookbook."""
    a_amp = 10.0 ** (db_gain / 40.0)
    w0 = 2.0 * np.pi * min(0.48 * sr, max(10.0, f0)) / sr
    cw = np.cos(w0)
    sw = np.sin(w0)
    alpha = sw / (2.0 * max(0.1, q))

    if kind == 'peaking':
        b0 = 1.0 + alpha * a_amp
        b1 = -2.0 * cw
        b2 = 1.0 - alpha * a_amp
        a0 = 1.0 + alpha / a_amp
        a1 = -2.0 * cw
        a2 = 1.0 - alpha / a_amp
    elif kind == 'lowshelf':
        sq = 2.0 * np.sqrt(a_amp) * alpha
        b0 = a_amp * ((a_amp + 1) - (a_amp - 1) * cw + sq)
        b1 = 2.0 * a_amp * ((a_amp - 1) - (a_amp + 1) * cw)
        b2 = a_amp * ((a_amp + 1) - (a_amp - 1) * cw - sq)
        a0 = (a_amp + 1) + (a_amp - 1) * cw + sq
        a1 = -2.0 * ((a_amp - 1) + (a_amp + 1) * cw)
        a2 = (a_amp + 1) + (a_amp - 1) * cw - sq
    else:  # highshelf
        sq = 2.0 * np.sqrt(a_amp) * alpha
        b0 = a_amp * ((a_amp + 1) + (a_amp - 1) * cw + sq)
        b1 = -2.0 * a_amp * ((a_amp - 1) + (a_amp + 1) * cw)
        b2 = a_amp * ((a_amp + 1) + (a_amp - 1) * cw - sq)
        a0 = (a_amp + 1) - (a_amp - 1) * cw + sq
        a1 = 2.0 * ((a_amp - 1) - (a_amp + 1) * cw)
        a2 = (a_amp + 1) - (a_amp - 1) * cw - sq
    return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0],
                    dtype=np.float64)


def _run_biquad(sec: np.ndarray, x: np.ndarray) -> np.ndarray:
    try:
        from scipy.signal import sosfilt  # type: ignore
        return sosfilt(sec.reshape(1, 6), x)
    except Exception:
        b0, b1, b2, _, a1, a2 = sec
        y = np.empty_like(x)
        z1 = z2 = 0.0
        for i in range(len(x)):
            xi = float(x[i])
            yi = b0 * xi + z1
            z1 = b1 * xi - a1 * yi + z2
            z2 = b2 * xi - a2 * yi
            y[i] = yi
        return y


def _compress(x: np.ndarray, sr: int, thresh_db: float, ratio: float,
              attack_ms: float, release_ms: float,
              makeup_db: float) -> tuple[np.ndarray, np.ndarray]:
    """Динамический компрессор огибающей; возвращает (выход, gain_reduction_db)."""
    eps = 1e-7
    lvl_db = 20.0 * np.log10(np.maximum(eps, np.abs(x)))
    over = np.maximum(0.0, lvl_db - thresh_db)
    target_gr = over * (1.0 - 1.0 / max(1.0, ratio))

    a_att = np.exp(-1.0 / max(1.0, sr * attack_ms * 0.001))
    a_rel = np.exp(-1.0 / max(1.0, sr * release_ms * 0.001))
    gr = np.empty_like(target_gr)
    cur = 0.0
    for i in range(len(target_gr)):
        tg = float(target_gr[i])
        coeff = a_att if tg > cur else a_rel
        cur = coeff * cur + (1.0 - coeff) * tg
        gr[i] = cur

    gain = 10.0 ** ((makeup_db - gr) / 20.0)
    out = np.clip(x * gain, -1.0, 1.0)
    return out, -gr


_BANDS = [
    ('eq_low', 'EQ 100 Гц', 'lowshelf', 100.0, 0.707),
    ('eq_lmid', 'EQ 350 Гц', 'peaking', 350.0, 1.1),
    ('eq_mid', 'EQ 1 кГц', 'peaking', 1000.0, 1.1),
    ('eq_hmid', 'EQ 3.2 кГц', 'peaking', 3200.0, 1.1),
    ('eq_high', 'EQ 7 кГц', 'highshelf', 7000.0, 0.707),
]


class EqCompressorTuner(TunerBase):
    title = 'EQ / Compressor Tuner'
    panels = 2
    filetypes = [('WAV аудио', '*.wav'), ('Все файлы', '*.*')]
    load_button_text = '📂 Загрузить WAV'
    save_button_text = '💾 Сохранить WAV'

    sliders = [
        ('eq_low', 'Low 100Hz (дБ)', -15.0, 15.0, 2.0, 0.5),
        ('eq_lmid', 'LMid 350Hz', -15.0, 15.0, 0.0, 0.5),
        ('eq_mid', 'Mid 1kHz', -15.0, 15.0, -1.5, 0.5),
        ('eq_hmid', 'HMid 3.2kHz', -15.0, 15.0, 2.5, 0.5),
        ('eq_high', 'High 7kHz', -15.0, 15.0, 3.0, 0.5),
        ('thresh', 'Comp Thresh', -48.0, 0.0, -18.0, 1.0),
        ('ratio', 'Comp Ratio', 1.0, 20.0, 4.0, 0.5),
        ('attack', 'Attack (мс)', 1, 100, 10, 1),
        ('release', 'Release (мс)', 10, 400, 120, 10),
        ('makeup', 'Makeup (дБ)', 0.0, 20.0, 4.0, 0.5),
    ]

    def __init__(self, root):
        self.audio: np.ndarray | None = None
        self.processed: np.ndarray | None = None
        self.sr: int = 16000
        super().__init__(root)
        self.load_demo()

    def _build_extra_buttons(self, left: ttk.Frame, row: int) -> int:
        ttk.Button(left, text='🎵 Демо (ударные всплески + аккорд)',
                   command=self.load_demo).grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=(0, 4))
        row += 1
        ttk.Button(left, text='🖼 Сохранить график PNG',
                   command=super().save_result).grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=(0, 8))
        return row + 1

    def load_demo(self):
        base, sr = make_demo_audio(sr=16000, duration=1.5)
        t = np.arange(len(base), dtype=np.float64) / sr
        # Добавим выраженные транзиенты каждые 0.35 сек для наглядности компрессора
        hits = np.exp(-((t % 0.35) / 0.025)) * np.sin(2 * np.pi * 190 * t) * 0.75
        sig = (base * 0.55 + hits)
        self.audio = sig / max(1e-9, np.max(np.abs(sig)) * 1.02)
        self.sr = sr
        self.root.title(f'{self.title} — Демо-сигнал')
        self.update()

    def load_path(self, p: str) -> bool:
        data, sr = load_audio_wav(p)
        if data is None or sr is None or len(data) < 64:
            messagebox.showerror('Ошибка', f'Не удалось прочитать WAV:\n{p}')
            return False
        self.sr = sr
        self.audio = data[:sr * 3]
        self.path = p
        self.root.title(f'{self.title} — {Path(p).name}')
        self.update()
        return True

    def has_data(self) -> bool:
        return self.audio is not None

    def update(self):
        if self.audio is None:
            return
        y = self.audio.copy()
        secs = []
        for key, _lbl, kind, f0, q in _BANDS:
            g_db = float(self.get(key))
            sec = _rbj_biquad(kind, min(f0, 0.45 * self.sr), self.sr, g_db, q)
            secs.append(sec)
            if abs(g_db) > 0.05:
                y = _run_biquad(sec, y)

        out, gr_db = _compress(
            y, self.sr,
            thresh_db=float(self.get('thresh')),
            ratio=float(self.get('ratio')),
            attack_ms=float(self.get('attack')),
            release_ms=float(self.get('release')),
            makeup_db=float(self.get('makeup')),
        )
        self.processed = out

        # Панель 1: Waveform до/после + кривая Gain Reduction
        t_sec = np.arange(len(self.audio), dtype=np.float64) / self.sr
        c1 = PlotCanvas(width=self.panel_width, height=300)
        c1.set_limits(0.0, float(t_sec[-1]), -1.15, 1.15)
        c1.draw_axes(xlabel='Время (с)', ylabel='Амплитуда')
        c1.plot_line(t_sec, self.audio, color=(120, 130, 155), thickness=1,
                     label='Вход')
        c1.plot_line(t_sec, out, color=(80, 235, 110), thickness=1,
                     label='Выход EQ+Comp')
        # Масштабируем GR (-24..0 дБ -> +0.2..+1.05) сверху
        c1.plot_line(t_sec, 1.0 + gr_db / 24.0, color=(90, 110, 255),
                     thickness=2, label='Gain Red.')
        p1 = c1.finish(f'Waveform и Gain Reduction (пик GR={gr_db.min():.1f} дБ)')

        # Панель 2: АЧХ эквалайзера и спектр сигнала
        freqs = np.linspace(30.0, min(8000.0, 0.48 * self.sr), 300)
        z = np.exp(-1j * 2.0 * np.pi * freqs / self.sr)
        h_tot = np.ones_like(z, dtype=np.complex128)
        for sec in secs:
            num = sec[0] + sec[1] * z + sec[2] * (z ** 2)
            den = 1.0 + sec[4] * z + sec[5] * (z ** 2)
            h_tot *= num / den
        eq_db = 20.0 * np.log10(np.maximum(1e-6, np.abs(h_tot)))

        c2 = PlotCanvas(width=self.panel_width, height=300)
        c2.set_limits(float(freqs[0]), float(freqs[-1]), -20.0, 20.0)
        c2.draw_axes(xlabel='Частота (Гц)', ylabel='Усиление EQ (дБ)')
        c2.hline(0.0, color=(95, 105, 125), thickness=1)
        c2.plot_line(freqs, eq_db, color=(60, 215, 255), thickness=2,
                     label='АЧХ 5-band EQ')
        p2 = c2.finish('Кривая АЧХ эквалайзера')

        self.result = np.hstack([p1, p2])
        self.render_panels([p1, p2])
        self.info.configure(
            text=f'Comp: thresh={self.get("thresh"):.0f}дБ, '
                 f'ratio={self.get("ratio"):.1f}:1, '
                 f'att={self.get("attack")}мс, rel={self.get("release")}мс  |  '
                 f'пик подавления: {gr_db.min():.1f} дБ')

    def save_result(self):
        if self.processed is None:
            return
        p = filedialog.asksaveasfilename(
            title='Сохранить обработанный WAV',
            defaultextension='.wav',
            filetypes=[('WAV аудио', '*.wav')])
        if p:
            if save_audio_wav(p, self.processed, self.sr):
                messagebox.showinfo('Сохранено', p)
            else:
                messagebox.showerror('Ошибка', f'Не удалось сохранить:\n{p}')

    def code_lines(self):
        return [
            'Значения при выходе (EQ / Compressor Tuner):',
            '-' * 56,
            (f'  EQ (дБ)    = Low:{self.get("eq_low")}, LMid:{self.get("eq_lmid")}, '
             f'Mid:{self.get("eq_mid")}, HMid:{self.get("eq_hmid")}, High:{self.get("eq_high")}'),
            (f'  Compressor = thresh={self.get("thresh")} dB, ratio={self.get("ratio")}, '
             f'attack={self.get("attack")} ms, release={self.get("release")} ms, '
             f'makeup={self.get("makeup")} dB'),
            '-' * 56,
            'Готовый код (pedalboard):',
            '  from pedalboard import Pedalboard, LowShelfFilter, PeakFilter, HighShelfFilter, Compressor, Gain',
            '  board = Pedalboard([',
            f'      LowShelfFilter(cutoff_frequency_hz=100, gain_db={self.get("eq_low")}),',
            f'      PeakFilter(cutoff_frequency_hz=350, gain_db={self.get("eq_lmid")}, q=1.1),',
            f'      PeakFilter(cutoff_frequency_hz=1000, gain_db={self.get("eq_mid")}, q=1.1),',
            f'      PeakFilter(cutoff_frequency_hz=3200, gain_db={self.get("eq_hmid")}, q=1.1),',
            f'      HighShelfFilter(cutoff_frequency_hz=7000, gain_db={self.get("eq_high")}),',
            (f'      Compressor(threshold_db={self.get("thresh")}, ratio={self.get("ratio")}, '
             f'attack_ms={self.get("attack")}, release_ms={self.get("release")}),'),
            f'      Gain(gain_db={self.get("makeup")}),',
            '  ])',
        ]


if __name__ == '__main__':
    root = tk.Tk()
    EqCompressorTuner(root)
    root.mainloop()
