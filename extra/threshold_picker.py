"""Threshold Picker — подбор параметров бинаризации (global / Otsu / adaptive)."""
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2

try:
    from _tuner import TunerBase, add_title, ensure_odd, save_image
except ImportError:
    from extra._tuner import TunerBase, add_title, ensure_odd, save_image


class ThresholdPicker(TunerBase):
    title = 'Threshold Picker'
    panels = 3
    panel_width = 360
    save_button_text = '💾 Сохранить обе'

    choices = [
        ('mode', 'Режим', [
            'Global BINARY',
            'Global BINARY_INV',
            'Otsu',
            'Otsu INV',
            'Triangle',
            'Adaptive Mean',
            'Adaptive Mean INV',
            'Adaptive Gaussian',
            'Adaptive Gaussian INV',
        ], 'Global BINARY'),
    ]
    sliders = [
        ('thresh', 'thresh', 0, 255, 127, 1),
        ('maxval', 'maxval', 1, 255, 255, 1),
        ('blockSize', 'blockSize', 3, 99, 11, 2),
        ('C', 'C', -40, 40, 2, 1),
    ]

    def __init__(self, root):
        self.mask = None
        self.roi = None
        self.used_thresh = 127.0
        super().__init__(root)

    def process(self, img):
        mode = self.get('mode')
        th = self.get('thresh')
        mv = self.get('maxval')
        bs = ensure_odd(self.get('blockSize'), 3)
        c_val = self.get('C')

        if mode == 'Global BINARY':
            ret, mask = cv2.threshold(self.gray, th, mv, cv2.THRESH_BINARY)
        elif mode == 'Global BINARY_INV':
            ret, mask = cv2.threshold(self.gray, th, mv, cv2.THRESH_BINARY_INV)
        elif mode == 'Otsu':
            ret, mask = cv2.threshold(
                self.gray, 0, mv, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        elif mode == 'Otsu INV':
            ret, mask = cv2.threshold(
                self.gray, 0, mv, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        elif mode == 'Triangle':
            ret, mask = cv2.threshold(
                self.gray, 0, mv, cv2.THRESH_BINARY | cv2.THRESH_TRIANGLE)
        elif mode.startswith('Adaptive Mean'):
            ttype = (cv2.THRESH_BINARY_INV if mode.endswith('INV')
                     else cv2.THRESH_BINARY)
            mask = cv2.adaptiveThreshold(
                self.gray, mv, cv2.ADAPTIVE_THRESH_MEAN_C, ttype, bs, c_val)
            ret = float(th)
        else:
            ttype = (cv2.THRESH_BINARY_INV if mode.endswith('INV')
                     else cv2.THRESH_BINARY)
            mask = cv2.adaptiveThreshold(
                self.gray, mv, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                ttype, bs, c_val)
            ret = float(th)

        self.used_thresh = float(ret)
        self.mask = mask
        self.roi = cv2.bitwise_and(img, img, mask=mask)
        self.result = mask

        white_pct = 100.0 * (mask > 0).mean()
        p1 = add_title(img, 'Оригинал')
        p2 = add_title(mask, f'Маска ({white_pct:.1f}% бел.)')
        p3 = add_title(self.roi, 'ROI (наложение)')

        if mode.startswith('Adaptive'):
            info = (f'{mode}  |  blockSize={bs}, C={c_val}, maxval={mv}  '
                    f'|  белых: {white_pct:.1f}%')
        elif mode in ('Otsu', 'Otsu INV', 'Triangle'):
            info = (f'{mode}  |  авто-порог = {ret:.1f}, maxval={mv}  '
                    f'|  белых: {white_pct:.1f}%')
        else:
            info = (f'{mode}  |  thresh={th}, maxval={mv}  '
                    f'|  белых: {white_pct:.1f}%')
        return [p1, p2, p3], info

    def save_result(self):
        if self.mask is None or self.roi is None:
            messagebox.showwarning('Нет данных',
                                   'Сначала загрузите изображение.')
            return
        base = filedialog.asksaveasfilename(
            title='Куда сохранить (имя без расширения)',
            defaultextension='.png',
            filetypes=[('PNG', '*.png')])
        if not base:
            return
        if base.lower().endswith('.png'):
            base = base[:-4]
        saved = []
        for suffix, arr in [('_mask.png', self.mask), ('_roi.png', self.roi)]:
            out = base + suffix
            if save_image(out, arr):
                saved.append(out)
            else:
                messagebox.showerror('Ошибка', f'Не удалось сохранить:\n{out}')
                return
        messagebox.showinfo('Сохранено', '\n'.join(saved))

    def code_lines(self):
        mode = self.get('mode')
        th = self.get('thresh')
        mv = self.get('maxval')
        bs = ensure_odd(self.get('blockSize'), 3)
        c_val = self.get('C')

        if mode == 'Global BINARY':
            call = f'ret, mask = cv2.threshold(gray, {th}, {mv}, cv2.THRESH_BINARY)'
        elif mode == 'Global BINARY_INV':
            call = f'ret, mask = cv2.threshold(gray, {th}, {mv}, cv2.THRESH_BINARY_INV)'
        elif mode == 'Otsu':
            call = (f'ret, mask = cv2.threshold(gray, 0, {mv}, '
                    f'cv2.THRESH_BINARY | cv2.THRESH_OTSU)  # ret={self.used_thresh:.1f}')
        elif mode == 'Otsu INV':
            call = (f'ret, mask = cv2.threshold(gray, 0, {mv}, '
                    f'cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)  # ret={self.used_thresh:.1f}')
        elif mode == 'Triangle':
            call = (f'ret, mask = cv2.threshold(gray, 0, {mv}, '
                    f'cv2.THRESH_BINARY | cv2.THRESH_TRIANGLE)  # ret={self.used_thresh:.1f}')
        elif mode.startswith('Adaptive Mean'):
            ttype = ('cv2.THRESH_BINARY_INV' if mode.endswith('INV')
                     else 'cv2.THRESH_BINARY')
            call = (f'mask = cv2.adaptiveThreshold(gray, {mv}, '
                    f'cv2.ADAPTIVE_THRESH_MEAN_C, {ttype}, {bs}, {c_val})')
        else:
            ttype = ('cv2.THRESH_BINARY_INV' if mode.endswith('INV')
                     else 'cv2.THRESH_BINARY')
            call = (f'mask = cv2.adaptiveThreshold(gray, {mv}, '
                    f'cv2.ADAPTIVE_THRESH_GAUSSIAN_C, {ttype}, {bs}, {c_val})')

        return [
            'Значения при выходе (Threshold Picker):',
            '-' * 56,
            f'  mode      = {mode!r}',
            f'  thresh    = {th} (фактический: {self.used_thresh:.1f})',
            f'  maxval    = {mv}',
            f'  blockSize = {bs}',
            f'  C         = {c_val}',
            '-' * 56,
            'Готовый код:',
            '  gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)',
            f'  {call}',
        ]


if __name__ == '__main__':
    root = tk.Tk()
    ThresholdPicker(root)
    root.mainloop()
