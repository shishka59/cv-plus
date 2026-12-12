"""Peak Finder Tuner — интерактивный подбор параметров scipy.signal.find_peaks."""
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

try:
    from _tuner import PlotCanvas, TunerBase, load_audio_wav, load_csv_numeric
except ImportError:
    from extra._tuner import PlotCanvas, TunerBase, load_audio_wav, load_csv_numeric


def _find_peaks_numpy(x: np.ndarray, height: float, threshold: float,
                      distance: int, prominence: float,
                      width: float) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Точный аналог scipy.signal.find_peaks на чистом NumPy."""
    n = len(x)
    if n < 3:
        return np.array([], dtype=int), {}

    # 1) Локальные максимумы (включая плоские вершины)
    cands = []
    i = 1
    while i < n - 1:
        if x[i - 1] < x[i]:
            j = i
            while j + 1 < n and x[j + 1] == x[i]:
                j += 1
            if j < n - 1 and x[j + 1] < x[i]:
                cands.append((i + j) // 2)
            i = j + 1
        else:
            i += 1
    if not cands:
        return np.array([], dtype=int), {}
    peaks = np.array(cands, dtype=int)

    # 2) height и threshold (разница с непосредственными соседями)
    keep = x[peaks] >= height
    if threshold > 0:
        min_diff = np.minimum(x[peaks] - x[peaks - 1],
                              x[peaks] - x[peaks + 1])
        keep &= min_diff >= threshold
    peaks = peaks[keep]
    if len(peaks) == 0:
        return peaks, {}

    # 3) distance: жадный отбор по убыванию высоты пика
    if distance > 1 and len(peaks) > 1:
        order = np.argsort(-x[peaks], kind='mergesort')
        alive = np.ones(len(peaks), dtype=bool)
        for idx in order:
            if not alive[idx]:
                continue
            pos = peaks[idx]
            close = np.abs(peaks - pos) < distance
            close[idx] = False
            alive[close] = False
        peaks = peaks[alive]

    # 4) prominence и контурная полуширина width
    proms = np.empty(len(peaks), dtype=np.float64)
    widths = np.empty(len(peaks), dtype=np.float64)
    w_heights = np.empty(len(peaks), dtype=np.float64)
    l_ips = np.empty(len(peaks), dtype=np.float64)
    r_ips = np.empty(len(peaks), dtype=np.float64)

    for k, p in enumerate(peaks):
        pk_h = float(x[p])
        # Идём влево до более высокого пика или края
        li = p
        l_min = pk_h
        while li > 0 and x[li - 1] <= pk_h:
            li -= 1
            if x[li] < l_min:
                l_min = float(x[li])
        # Идём вправо до более высокого пика или края
        ri = p
        r_min = pk_h
        while ri < n - 1 and x[ri + 1] <= pk_h:
            ri += 1
            if x[ri] < r_min:
                r_min = float(x[ri])

        ref_base = max(l_min, r_min)
        prom = pk_h - ref_base
        proms[k] = prom

        eval_h = pk_h - 0.5 * prom
        w_heights[k] = eval_h

        lw = p
        while lw > li and x[lw] > eval_h:
            lw -= 1
        if lw < p and x[lw + 1] != x[lw]:
            lip = lw + (eval_h - x[lw]) / (x[lw + 1] - x[lw])
        else:
            lip = float(lw)

        rw = p
        while rw < ri and x[rw] > eval_h:
            rw += 1
        if rw > p and x[rw] != x[rw - 1]:
            rip = rw - 1 + (x[rw - 1] - eval_h) / (x[rw - 1] - x[rw])
        else:
            rip = float(rw)

        l_ips[k] = lip
        r_ips[k] = rip
        widths[k] = max(0.0, rip - lip)

    mask = (proms >= prominence) & (widths >= width)
    return peaks[mask], {
        'peak_heights': x[peaks[mask]],
        'prominences': proms[mask],
        'widths': widths[mask],
        'width_heights': w_heights[mask],
        'left_ips': l_ips[mask],
        'right_ips': r_ips[mask],
    }


def _detect_peaks(x: np.ndarray, height: float, threshold: float,
                  distance: int, prominence: float, width: float):
    try:
        from scipy.signal import find_peaks  # type: ignore
        return find_peaks(
            x,
            height=height,
            threshold=threshold if threshold > 0 else None,
            distance=max(1, distance),
            prominence=max(0.0, prominence),
            width=max(0.0, width),
        )
    except Exception:
        return _find_peaks_numpy(x, height, threshold,
                                 max(1, distance), prominence, width)


class PeakFinderTuner(TunerBase):
    title = 'Peak Finder Tuner'
    panels = 2
    filetypes = [
        ('CSV / WAV сигналы', '*.csv *.tsv *.txt *.wav'),
        ('Все файлы', '*.*'),
    ]
    load_button_text = '📂 Загрузить CSV / WAV'
    save_button_text = '💾 Сохранить график PNG'

    sliders = [
        ('height', 'height', -1.50, 4.00, 0.60, 0.05),
        ('threshold', 'threshold', 0.00, 1.00, 0.00, 0.02),
        ('distance', 'distance', 1, 120, 18, 1),
        ('prominence', 'prominence', 0.00, 3.00, 0.35, 0.05),
        ('width', 'width', 0.0, 60.0, 2.0, 0.5),
    ]
    checks = [
        ('invert', 'Искать минимумы (-signal)', False),
    ]

    def __init__(self, root):
        self.signal = np.array([], dtype=np.float64)
        super().__init__(root)
        self.load_demo()

    def _build_extra_buttons(self, left: ttk.Frame, row: int) -> int:
        ttk.Button(left, text='🧪 Демо-сигнал (мультипиковый)',
                   command=self.load_demo).grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=(0, 8))
        return row + 1

    def load_demo(self):
        rng = np.random.default_rng(17)
        n = 420
        t = np.arange(n, dtype=np.float64)
        sig = 0.25 * np.sin(2 * np.pi * t / 140.0) + 0.08 * rng.standard_normal(n)
        specs = [
            (45, 2.4, 5.0), (72, 0.9, 3.0), (118, 3.1, 11.0),
            (168, 1.5, 4.0), (182, 1.3, 3.5), (235, 2.8, 16.0),
            (298, 1.1, 6.0), (345, 3.4, 8.0), (388, 1.8, 5.0),
        ]
        for center, amp, sigma in specs:
            sig += amp * np.exp(-0.5 * ((t - center) / sigma) ** 2)
        self.signal = sig
        self.root.title(f'{self.title} — Демо-сигнал ({n} отсч.)')
        self.update()

    def load_path(self, p: str) -> bool:
        if p.lower().endswith('.wav'):
            data, _sr = load_audio_wav(p)
            if data is None or len(data) < 10:
                messagebox.showerror('Ошибка', f'Не удалось прочитать WAV:\n{p}')
                return False
            self.signal = data[:1200] * 3.0
        else:
            arr, _ = load_csv_numeric(p)
            if arr is None or len(arr) < 5:
                messagebox.showerror('Ошибка', f'Не удалось прочитать CSV:\n{p}')
                return False
            col = 1 if arr.shape[1] >= 2 else 0
            self.signal = arr[:2000, col]
        self.path = p
        self.root.title(f'{self.title} — {Path(p).name}')
        self.update()
        return True

    def has_data(self) -> bool:
        return len(self.signal) >= 3

    def update(self):
        if len(self.signal) < 3:
            return
        work = -self.signal if self.get('invert') else self.signal
        h_val = self.get('height')
        th_val = self.get('threshold')
        dist = self.get('distance')
        prom = self.get('prominence')
        wid = self.get('width')

        peaks, props = _detect_peaks(work, h_val, th_val, dist, prom, wid)
        xs = np.arange(len(work), dtype=np.float64)

        ymin = float(work.min())
        ymax = float(work.max())
        pad = max(0.15, (ymax - ymin) * 0.12)

        c1 = PlotCanvas(width=self.panel_width, height=300)
        c1.set_limits(0, len(work) - 1, ymin - pad, ymax + pad)
        c1.draw_axes(xlabel='Отсчёт i', ylabel='Амплитуда')
        c1.hline(h_val, color=(100, 115, 145), thickness=1)
        c1.plot_line(xs, work, color=(255, 195, 65), thickness=2,
                     label='Сигнал')

        if len(peaks) > 0:
            proms = props.get('prominences', np.zeros(len(peaks)))
            whs = props.get('width_heights', work[peaks])
            lips = props.get('left_ips', peaks.astype(float))
            rips = props.get('right_ips', peaks.astype(float))
            for pk, pr, wh, lp, rp in zip(peaks, proms, whs, lips, rips):
                c1.plot_line([pk, pk], [work[pk] - pr, work[pk]],
                             color=(230, 130, 220), thickness=1)
                c1.plot_line([lp, rp], [wh, wh],
                             color=(80, 235, 110), thickness=2)
            c1.scatter(peaks, work[peaks], color=(80, 95, 255), radius=4,
                       label=f'Пики ({len(peaks)})')

        p1 = c1.finish(f'Найдено пиков: {len(peaks)}')

        # Панель 2: высоты и выраженность (prominence) каждого найденного пика
        c2 = PlotCanvas(width=self.panel_width, height=300)
        if len(peaks) > 0:
            idx_ax = np.arange(1, len(peaks) + 1, dtype=np.float64)
            proms = props.get('prominences', np.zeros(len(peaks)))
            widths = props.get('widths', np.zeros(len(peaks)))
            top = max(1.0, float(max(work[peaks].max(), proms.max())) * 1.15)
            c2.set_limits(0.5, max(2.0, len(peaks) + 0.5), 0.0, top)
            c2.draw_axes(xlabel='Номер пика', ylabel='Величина')
            c2.scatter(idx_ax, work[peaks], color=(80, 95, 255), radius=4,
                       label='Высота')
            c2.plot_line(idx_ax, work[peaks], color=(80, 95, 255), thickness=1)
            c2.scatter(idx_ax, proms, color=(230, 130, 220), radius=4,
                       label='Prominence')
            c2.plot_line(idx_ax, proms, color=(230, 130, 220), thickness=1)
            c2.text(c2.x0 + 10, c2.y0 + 10,
                    f'Средняя ширина width = {widths.mean():.1f} отсч.',
                    (130, 240, 150), 11)
        else:
            c2.set_limits(0, 1, 0, 1)
            c2.draw_axes(xlabel='Номер пика', ylabel='Величина')
            c2.text(c2.x0 + 40, c2.y0 + 90,
                    'Нет пиков с заданными порогами', (235, 180, 100), 12)
        p2 = c2.finish('Параметры найденных пиков')

        self.result = np.hstack([p1, p2])
        self.render_panels([p1, p2])
        self.info.configure(
            text=f'Найдено пиков: {len(peaks)}  |  '
                 f'height>={h_val:.2f}, dist>={dist}, '
                 f'prom>={prom:.2f}, width>={wid:.1f}')

    def code_lines(self):
        expr = '-signal' if self.get('invert') else 'signal'
        return [
            'Значения при выходе (Peak Finder Tuner):',
            '-' * 56,
            f'  height     = {self.get("height")}',
            f'  threshold  = {self.get("threshold")}',
            f'  distance   = {self.get("distance")}',
            f'  prominence = {self.get("prominence")}',
            f'  width      = {self.get("width")}',
            '-' * 56,
            'Готовый код:',
            '  from scipy.signal import find_peaks',
            (f'  peaks, props = find_peaks({expr}, '
             f'height={self.get("height")}, '
             f'threshold={self.get("threshold") or None}, '
             f'distance={self.get("distance")}, '
             f'prominence={self.get("prominence")}, '
             f'width={self.get("width")})'),
        ]


if __name__ == '__main__':
    root = tk.Tk()
    PeakFinderTuner(root)
    root.mainloop()
