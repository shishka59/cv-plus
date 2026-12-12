"""HSV ROI Picker — подбор порогов HSV с визуальной обратной связью."""
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from _common import (
    add_title, load_image, prepare, safe_print, save_image,
)


class HsvPicker:
    def __init__(self, root):
        self.root = root
        self.root.title('HSV ROI Picker')

        # Состояние (никаких глобалов)
        self.img = None
        self.hsv = None
        self.mask = None
        self.roi = None
        self.path = None

        # Значения ползунков
        self.values = {
            'H min': tk.IntVar(master=self.root, value=0),
            'H max': tk.IntVar(master=self.root, value=179),
            'S min': tk.IntVar(master=self.root, value=0),
            'S max': tk.IntVar(master=self.root, value=255),
            'V min': tk.IntVar(master=self.root, value=0),
            'V max': tk.IntVar(master=self.root, value=255),
        }
        self.captions = {
            'H min': 'Hue мин. (оттенок)',
            'H max': 'Hue макс. (оттенок)',
            'S min': 'Saturation мин. (насыщ.)',
            'S max': 'Saturation макс. (насыщ.)',
            'V min': 'Value мин. (яркость)',
            'V max': 'Value макс. (яркость)',
        }

        self._build_ui()
        self.root.protocol('WM_DELETE_WINDOW', self.on_close)

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------
    def _build_ui(self):
        left = ttk.Frame(self.root, padding=8)
        left.grid(row=0, column=0, sticky='ns')

        ttk.Button(left, text='📂 Загрузить',
                   command=self.load_file).grid(
            row=0, column=0, columnspan=3, sticky='ew', pady=(0, 6))
        ttk.Button(left, text='💾 Сохранить обе',
                   command=self.save_both).grid(
            row=1, column=0, columnspan=3, sticky='ew', pady=(0, 10))

        row = 2
        for name in ['H min', 'H max', 'S min', 'S max', 'V min', 'V max']:
            ttk.Label(left, text=name, width=6, anchor='w').grid(
                row=row, column=0, sticky='w', pady=2)
            max_val = 179 if name.startswith('H') else 255
            ttk.Scale(left, from_=0, to=max_val,
                      orient='horizontal', length=200,
                      variable=self.values[name],
                      command=lambda v, n=name: self._on_slide(n, v)).grid(
                row=row, column=1, sticky='ew', padx=4, pady=2)
            ttk.Label(left, textvariable=self.values[name],
                      width=5, anchor='e').grid(
                row=row, column=2, sticky='e', pady=2)
            row += 1

        right = ttk.Frame(self.root, padding=8)
        right.grid(row=0, column=1, sticky='nsew')

        self.lbl_orig = ttk.Label(right)
        self.lbl_orig.grid(row=0, column=0, padx=2)
        self.lbl_mask = ttk.Label(right)
        self.lbl_mask.grid(row=0, column=1, padx=2)
        self.lbl_roi = ttk.Label(right)
        self.lbl_roi.grid(row=0, column=2, padx=2)

        self.info = ttk.Label(
            self.root,
            text='Загрузите изображение кнопкой «📂 Загрузить»',
            font=('TkDefaultFont', 9))
        self.info.grid(row=1, column=0, columnspan=2, sticky='w',
                       padx=8, pady=4)

    def _on_slide(self, name: str, raw_val):
        self.values[name].set(int(round(float(raw_val))))
        self.update()

    # ------------------------------------------------------------------
    # Логика
    # ------------------------------------------------------------------
    def _ranges(self):
        """Возвращает нормализованные (hmin, hmax, smin, smax, vmin, vmax)."""
        hmin = int(self.values['H min'].get())
        hmax = int(self.values['H max'].get())
        smin = int(self.values['S min'].get())
        smax = int(self.values['S max'].get())
        vmin = int(self.values['V min'].get())
        vmax = int(self.values['V max'].get())
        if hmin > hmax:
            hmin, hmax = hmax, hmin
        if smin > smax:
            smin, smax = smax, smin
        if vmin > vmax:
            vmin, vmax = vmax, vmin
        return hmin, hmax, smin, smax, vmin, vmax

    def update(self):
        if self.img is None or self.hsv is None:
            return

        hmin, hmax, smin, smax, vmin, vmax = self._ranges()
        lower = np.array([hmin, smin, vmin], dtype=np.uint8)
        upper = np.array([hmax, smax, vmax], dtype=np.uint8)

        self.mask = cv2.inRange(self.hsv, lower, upper)
        self.roi = cv2.bitwise_and(self.img, self.img, mask=self.mask)
        mask_bgr = cv2.cvtColor(self.mask, cv2.COLOR_GRAY2BGR)

        panels = [
            (self.lbl_orig, add_title(self.img, 'Оригинал')),
            (self.lbl_mask, add_title(mask_bgr, 'Маска (бинарная)')),
            (self.lbl_roi, add_title(self.roi, 'ROI (цветной)')),
        ]
        for lbl, arr in panels:
            rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
            tkimg = ImageTk.PhotoImage(Image.fromarray(rgb), master=self.root)
            lbl.configure(image=tkimg)
            lbl.image = tkimg

        self.info.configure(
            text=f'H=[{hmin},{hmax}]  S=[{smin},{smax}]  V=[{vmin},{vmax}]')

    def load_file(self):
        p = filedialog.askopenfilename(
            title='Выберите изображение',
            filetypes=[('Изображения',
                        '*.png *.jpg *.jpeg *.bmp *.webp')])
        if p:
            self.load_path(p)

    def load_path(self, p: str) -> bool:
        im = load_image(p)
        if im is None:
            messagebox.showerror('Ошибка',
                                 f'Не удалось прочитать файл:\n{p}')
            return False
        self.img = prepare(im)
        self.hsv = cv2.cvtColor(self.img, cv2.COLOR_BGR2HSV)
        self.path = str(p)
        self.root.title(f'HSV ROI Picker — {Path(p).name}')
        self.update()
        return True

    def save_both(self):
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
        for suffix, arr in [('_mask.png', self.mask),
                            ('_roi.png', self.roi)]:
            out = base + suffix
            if save_image(out, arr):
                saved.append(out)
            else:
                messagebox.showerror('Ошибка',
                                     f'Не удалось сохранить:\n{out}')
                return
        messagebox.showinfo('Сохранено', '\n'.join(saved))

    def on_close(self):
        if self.img is not None:
            hmin, hmax, smin, smax, vmin, vmax = self._ranges()
            lines = ['=' * 52, 'Значения ползунков при выходе:', '-' * 52]
            for name in ['H min', 'H max', 'S min', 'S max', 'V min', 'V max']:
                lines.append(f'  {name:6s} = {int(self.values[name].get()):<4d}   '
                             f'({self.captions[name]})')
            lines += [
                '-' * 52,
                'Готовые массивы для cv2.inRange:',
                f'  lower = np.array([{hmin}, {smin}, {vmin}], dtype=np.uint8)',
                f'  upper = np.array([{hmax}, {smax}, {vmax}], dtype=np.uint8)',
                '=' * 52,
            ]
            safe_print('\n'.join(lines))
        self.root.destroy()


if __name__ == '__main__':
    root = tk.Tk()
    app = HsvPicker(root)
    root.mainloop()
