"""Classifier Threshold Picker — подбор порога вероятности с ROC-кривой и матрицей ошибок."""
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageDraw

try:
    from _tuner import PlotCanvas, TunerBase, add_title, get_font, load_csv_numeric
except ImportError:
    from extra._tuner import PlotCanvas, TunerBase, add_title, get_font, load_csv_numeric


def _make_demo_scores(n: int, sep: float, pos_rate: float,
                      seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_pos = max(5, min(n - 5, int(round(n * pos_rate))))
    n_neg = n - n_pos
    logits_neg = rng.normal(-0.5 * sep, 1.0, size=n_neg)
    logits_pos = rng.normal(+0.5 * sep, 1.0, size=n_pos)
    logits = np.concatenate([logits_neg, logits_pos])
    y_true = np.concatenate([np.zeros(n_neg, dtype=int),
                             np.ones(n_pos, dtype=int)])
    proba = 1.0 / (1.0 + np.exp(-logits))
    perm = rng.permutation(n)
    return y_true[perm], proba[perm]


def _roc_curve_numpy(y_true: np.ndarray, y_score: np.ndarray):
    order = np.argsort(-y_score)
    yt = y_true[order]
    tp_cum = np.concatenate([[0.0], np.cumsum(yt == 1)])
    fp_cum = np.concatenate([[0.0], np.cumsum(yt == 0)])
    tpr = tp_cum / max(1.0, float((yt == 1).sum()))
    fpr = fp_cum / max(1.0, float((yt == 0).sum()))
    # Площадь методом трапеций
    auc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) * 0.5))
    return fpr, tpr, auc


class ClassifierThresholdPicker(TunerBase):
    title = 'Classifier Threshold Picker'
    panels = 2
    filetypes = [('CSV (y_true, y_proba)', '*.csv *.tsv *.txt'),
                 ('Все файлы', '*.*')]
    load_button_text = '📂 Загрузить CSV (y_true, y_proba)'
    save_button_text = '💾 Сохранить отчёт PNG'

    sliders = [
        ('threshold', 'Порог p >=', 0.01, 0.99, 0.50, 0.01),
        ('fn_cost', 'Цена FN', 1.0, 10.0, 1.0, 0.5),
        ('separation', 'Демо d\'', 0.4, 3.8, 1.8, 0.1),
        ('pos_rate', 'Доля кл. 1', 0.05, 0.90, 0.35, 0.05),
    ]

    def __init__(self, root):
        self.y_true = np.array([], dtype=int)
        self.y_proba = np.array([], dtype=np.float64)
        self._custom_csv = False
        self._demo_sig = None
        super().__init__(root)
        self.generate_demo()

    def _build_extra_buttons(self, left: ttk.Frame, row: int) -> int:
        btn_row = ttk.Frame(left)
        btn_row.grid(row=row, column=0, columnspan=3, sticky='ew', pady=(0, 8))
        btn_row.columnconfigure(0, weight=1)
        btn_row.columnconfigure(1, weight=1)
        ttk.Button(btn_row, text='🎯 Макс. F1',
                   command=self.pick_best_f1).grid(
            row=0, column=0, sticky='ew', padx=(0, 2))
        ttk.Button(btn_row, text='🎲 Демо',
                   command=self.generate_demo).grid(
            row=0, column=1, sticky='ew', padx=(2, 0))
        return row + 1

    def generate_demo(self):
        self._custom_csv = False
        self._demo_sig = (self.get('separation'), self.get('pos_rate'))
        self.y_true, self.y_proba = _make_demo_scores(
            500, self._demo_sig[0], self._demo_sig[1])
        self.root.title(f'{self.title} — Демо (N=500)')
        self.update()

    def pick_best_f1(self):
        if len(self.y_true) == 0:
            return
        best_th, best_f1 = 0.50, -1.0
        for th in np.linspace(0.02, 0.98, 97):
            pred = (self.y_proba >= th).astype(int)
            tp = int(((pred == 1) & (self.y_true == 1)).sum())
            fp = int(((pred == 1) & (self.y_true == 0)).sum())
            fn = int(((pred == 0) & (self.y_true == 1)).sum())
            f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
            if f1 > best_f1:
                best_f1, best_th = f1, float(th)
        self.set_val('threshold', best_th, trigger=True)

    def load_path(self, p: str) -> bool:
        arr, _ = load_csv_numeric(p)
        if arr is None or arr.shape[0] < 5 or arr.shape[1] < 2:
            messagebox.showerror(
                'Ошибка CSV',
                f'Ожидаются 2 числовых столбца (y_true, y_proba):\n{p}')
            return False
        yt = (arr[:, 0] > 0.5).astype(int)
        yp = np.clip(arr[:, 1], 0.0, 1.0)
        self.y_true = yt
        self.y_proba = yp
        self._custom_csv = True
        self.path = p
        self.root.title(f'{self.title} — {Path(p).name} (N={len(yt)})')
        self.update()
        return True

    def has_data(self) -> bool:
        return len(self.y_true) >= 4

    def _draw_confusion_panel(self, tn: int, fp: int, fn: int, tp: int,
                              prec: float, rec: float, f1: float,
                              acc: float, cost: float) -> np.ndarray:
        w, h = self.panel_width, 300
        panel = np.full((h, w, 3), (26, 29, 36), dtype=np.uint8)
        total = max(1, tn + fp + fn + tp)

        cells = [
            (0, 0, f'TN = {tn}', f'({100 * tn / total:.1f}%)', (55, 115, 70)),
            (1, 0, f'FP = {fp}', f'({100 * fp / total:.1f}%)', (55, 75, 145)),
            (0, 1, f'FN = {fn}', f'({100 * fn / total:.1f}%)', (50, 60, 165)),
            (1, 1, f'TP = {tp}', f'({100 * tp / total:.1f}%)', (55, 135, 85)),
        ]
        cw, ch = 128, 72
        ox, oy = 84, 52
        for cx_i, cy_i, main_txt, sub_txt, bgr in cells:
            x0 = ox + cx_i * (cw + 8)
            y0 = oy + cy_i * (ch + 8)
            cv2.rectangle(panel, (x0, y0), (x0 + cw, y0 + ch), bgr, -1)
            cv2.rectangle(panel, (x0, y0), (x0 + cw, y0 + ch), (150, 165, 190), 1)

        pil = Image.fromarray(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        f_big = get_font(15)
        f_sm = get_font(11)

        draw.text((ox + 22, 30), 'Pred: 0', fill=(195, 205, 225), font=f_sm)
        draw.text((ox + cw + 34, 30), 'Pred: 1', fill=(195, 205, 225), font=f_sm)
        draw.text((16, oy + 26), 'True: 0', fill=(195, 205, 225), font=f_sm)
        draw.text((16, oy + ch + 34), 'True: 1', fill=(195, 205, 225), font=f_sm)

        for cx_i, cy_i, main_txt, sub_txt, _ in cells:
            x0 = ox + cx_i * (cw + 8)
            y0 = oy + cy_i * (ch + 8)
            draw.text((x0 + 18, y0 + 16), main_txt, fill=(250, 252, 255), font=f_big)
            draw.text((x0 + 24, y0 + 40), sub_txt, fill=(215, 225, 238), font=f_sm)

        metrics_y = oy + 2 * (ch + 8) + 12
        draw.text(
            (22, metrics_y),
            f'Precision = {prec:.3f}   |   Recall (TPR) = {rec:.3f}   |   F1 = {f1:.3f}',
            fill=(115, 240, 145), font=get_font(12),
        )
        draw.text(
            (22, metrics_y + 22),
            f'Accuracy = {acc:.3f}   |   Взвеш. потери (FP + w·FN) = {cost:.1f}',
            fill=(235, 220, 130), font=get_font(12),
        )
        out = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
        return add_title(out, f'Матрица ошибок (порог = {self.get("threshold"):.2f})')

    def update(self):
        if not self._custom_csv:
            sig = (self.get('separation'), self.get('pos_rate'))
            if sig != self._demo_sig:
                self._demo_sig = sig
                self.y_true, self.y_proba = _make_demo_scores(500, sig[0], sig[1])

        if len(self.y_true) < 4:
            return

        th = self.get('threshold')
        pred = (self.y_proba >= th).astype(int)
        tp = int(((pred == 1) & (self.y_true == 1)).sum())
        fp = int(((pred == 1) & (self.y_true == 0)).sum())
        fn = int(((pred == 0) & (self.y_true == 1)).sum())
        tn = int(((pred == 0) & (self.y_true == 0)).sum())

        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        fpr_pt = fp / max(1, fp + tn)
        f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        acc = (tp + tn) / max(1, len(self.y_true))
        cost = fp + self.get('fn_cost') * fn

        fpr, tpr, auc = _roc_curve_numpy(self.y_true, self.y_proba)

        c1 = PlotCanvas(width=self.panel_width, height=300)
        c1.set_limits(0.0, 1.0, 0.0, 1.02)
        c1.draw_axes(xlabel='FPR (1 - Specificity)', ylabel='TPR (Recall)')
        c1.plot_line([0.0, 1.0], [0.0, 1.0], color=(95, 105, 125),
                     thickness=1, dashed=True, label='Случайный')
        c1.plot_line(fpr, tpr, color=(255, 195, 55), thickness=2,
                     label=f'ROC (AUC={auc:.3f})')
        c1.scatter([fpr_pt], [rec], color=(80, 95, 255), radius=6,
                   label=f'th={th:.2f}')
        p1 = c1.finish(f'ROC-кривая (AUC = {auc:.3f})')

        p2 = self._draw_confusion_panel(tn, fp, fn, tp, prec, rec, f1, acc, cost)

        self.result = np.hstack([p1, p2])
        self.render_panels([p1, p2])
        self.info.configure(
            text=f'threshold={th:.2f}  |  F1={f1:.3f}, Prec={prec:.3f}, '
                 f'Rec={rec:.3f}, AUC={auc:.3f}  |  TP={tp}, FP={fp}, FN={fn}, TN={tn}')

    def code_lines(self):
        th = self.get('threshold')
        return [
            'Значения при выходе (Classifier Threshold Picker):',
            '-' * 56,
            f'  threshold = {th:.2f}',
            '-' * 56,
            'Готовый код:',
            f'  threshold = {th:.2f}',
            '  y_pred = (y_proba >= threshold).astype(int)',
        ]


if __name__ == '__main__':
    root = tk.Tk()
    ClassifierThresholdPicker(root)
    root.mainloop()
