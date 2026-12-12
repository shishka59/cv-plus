"""Histogram Viewer — гистограмма + CDF с подсветкой диапазона и маркером порога."""
import tkinter as tk

import cv2
import numpy as np

try:
    from _tuner import PlotCanvas, TunerBase, add_title
except ImportError:
    from extra._tuner import PlotCanvas, TunerBase, add_title


class HistogramViewer(TunerBase):
    title = 'Histogram Viewer'
    panels = 2

    choices = [
        ('space', 'Пространство', ['BGR', 'Grayscale', 'HSV', 'LAB'], 'BGR'),
        ('channel', 'Канал', ['Все каналы', 'Канал 0', 'Канал 1', 'Канал 2'],
         'Все каналы'),
    ]
    sliders = [
        ('bins', 'bins', 8, 256, 64, 4),
        ('rmin', 'range min', 0, 254, 0, 1),
        ('rmax', 'range max', 2, 256, 256, 1),
        ('marker', 'Маркер порога', 0, 255, 127, 1),
    ]
    checks = [
        ('show_cdf', 'Показать кривую CDF', True),
        ('log_scale', 'Логарифмическая шкала log(1+H)', False),
        ('highlight', 'Подсветить [min..max] на снимке', False),
    ]

    def process(self, img):
        space = self.get('space')
        ch_sel = self.get('channel')
        bins = self.get('bins')
        rmin = self.get('rmin')
        rmax = self.get('rmax')
        if rmin > rmax:
            rmin, rmax = rmax, rmin
        if rmin == rmax:
            rmax = min(256, rmin + 1)
            rmin = max(0, rmax - 1)
        marker = self.get('marker')
        use_log = self.get('log_scale')

        if space == 'Grayscale':
            work = self.gray[:, :, None]
            ch_info = [('Gray', (220, 225, 235))]
        elif space == 'HSV':
            work = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            ch_info = [('H', (80, 220, 255)), ('S', (80, 230, 100)),
                       ('V', (230, 230, 230))]
        elif space == 'LAB':
            work = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            ch_info = [('L', (230, 230, 230)), ('a', (110, 110, 255)),
                       ('b', (70, 215, 255))]
        else:
            work = img
            ch_info = [('B', (255, 150, 50)), ('G', (80, 230, 95)),
                       ('R', (90, 95, 255))]

        if ch_sel == 'Все каналы' or work.shape[2] == 1:
            indices = list(range(work.shape[2]))
        else:
            idx = min(work.shape[2] - 1, int(ch_sel.split()[-1]))
            indices = [idx]

        xs = np.linspace(rmin, rmax, bins, endpoint=False) + (rmax - rmin) / (2.0 * bins)
        hists = []
        max_y = 1e-6
        for idx in indices:
            h_raw = cv2.calcHist([work], [idx], None, [bins],
                                 [float(rmin), float(rmax)]).ravel()
            h_plot = np.log1p(h_raw) if use_log else h_raw
            max_y = max(max_y, float(h_plot.max()))
            hists.append((idx, h_raw, h_plot))

        canvas = PlotCanvas(width=self.panel_width, height=max(260, img.shape[0]))
        canvas.set_limits(rmin, rmax, 0.0, max_y * 1.08)
        canvas.draw_axes(xlabel='Значение канала',
                         ylabel='log(1+N)' if use_log else 'Пиксели')

        cdf_at_marker = 0.0
        for idx, h_raw, h_plot in hists:
            name, col = ch_info[idx]
            canvas.plot_line(xs, h_plot, color=col, thickness=2, label=name)
            if self.get('show_cdf') and idx == indices[0]:
                full_h = cv2.calcHist([work], [idx], None, [256], [0, 256]).ravel()
                total = max(1.0, float(full_h.sum()))
                cdf = np.cumsum(full_h) / total
                cdf_at_marker = float(cdf[min(255, max(0, marker))])
                cdf_x = np.arange(256, dtype=np.float64)
                mask = (cdf_x >= rmin) & (cdf_x <= rmax)
                if mask.sum() >= 2:
                    canvas.plot_line(cdf_x[mask], cdf[mask] * max_y,
                                     color=(235, 145, 240), thickness=2,
                                     dashed=True, label=f'CDF ({name})')

        if rmin <= marker <= rmax:
            canvas.vline(marker, color=(60, 235, 255), thickness=1)

        chart = canvas.finish(
            f'Гистограмма ({space}, bins={bins})'
            + (f' | CDF({marker})={cdf_at_marker:.2f}' if self.get('show_cdf') else '')
        )
        self.result = chart

        preview = img.copy()
        if self.get('highlight'):
            ref_ch = work[:, :, indices[0]]
            in_rng = (ref_ch >= rmin) & (ref_ch < rmax)
            preview[~in_rng] = (preview[~in_rng] * 0.25).astype(np.uint8)
        info = (f'{space} ({ch_sel})  |  bins={bins}, range=[{rmin}, {rmax})  |  '
                f'порог={marker}, CDF({marker})={cdf_at_marker * 100:.1f}%')
        return [
            add_title(preview, 'Снимок (выбранный диапазон)'
                      if self.get('highlight') else 'Оригинал'),
            chart,
        ], info

    def code_lines(self):
        space = self.get('space')
        ch_sel = self.get('channel')
        bins = self.get('bins')
        rmin, rmax = sorted((self.get('rmin'), self.get('rmax')))
        ch_idx = 0 if ch_sel == 'Все каналы' else int(ch_sel.split()[-1])
        return [
            'Значения при выходе (Histogram Viewer):',
            '-' * 56,
            f'  space   = {space!r}',
            f'  channel = {ch_idx}',
            f'  bins    = {bins}',
            f'  range   = [{rmin}, {rmax}]',
            '-' * 56,
            'Готовый код:',
            f'  hist = cv2.calcHist([img], [{ch_idx}], None, [{bins}], [{rmin}, {rmax}]).ravel()',
            '  cdf = hist.cumsum() / max(1.0, hist.sum())',
        ]


if __name__ == '__main__':
    root = tk.Tk()
    HistogramViewer(root)
    root.mainloop()
