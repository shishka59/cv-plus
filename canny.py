"""Canny Viewer — подбор порогов Canny с визуальной обратной связью."""
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from _common import (
    add_title, load_image, prepare, safe_print, save_image,
)


class CannyViewer:
    def __init__(self, root):
        self.root = root
        self.root.title('Canny Viewer')

        # Состояние
        self.img = None
        self.gray = None
        self.edges = None
        self.path = None

        self.values = {
            'min': tk.IntVar(master=self.root, value=100),
            'max': tk.IntVar(master=self.root, value=200),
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
        ttk.Button(left, text='💾 Сохранить',
                   command=self.save_result).grid(
            row=1, column=0, columnspan=3, sticky='ew', pady=(0, 10))

        row = 2
        for name in ['min', 'max']:
            ttk.Label(left, text=f'Canny {name}',
                      width=9, anchor='w').grid(
                row=row, column=0, sticky='w', pady=2)
            ttk.Scale(left, from_=0, to=255,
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
        self.lbl_edges = ttk.Label(right)
        self.lbl_edges.grid(row=0, column=1, padx=2)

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
        """Возвращает (lo, hi) с гарантией lo <= hi."""
        lo = int(self.values['min'].get())
        hi = int(self.values['max'].get())
        if lo > hi:
            lo, hi = hi, lo
        return lo, hi

    def update(self):
        if self.gray is None:
            return
        lo, hi = self._ranges()
        self.edges = cv2.Canny(self.gray, lo, hi)

        p1 = add_title(self.img, 'Оригинал')
        p2 = add_title(self.edges, f'Canny (min={lo}, max={hi})')

        for lbl, arr in [(self.lbl_orig, p1), (self.lbl_edges, p2)]:
            rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
            tkimg = ImageTk.PhotoImage(Image.fromarray(rgb), master=self.root)
            lbl.configure(image=tkimg)
            lbl.image = tkimg

        self.info.configure(text=f'Canny: min={lo}  |  max={hi}')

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
        self.gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
        self.path = str(p)
        self.root.title(f'Canny Viewer — {Path(p).name}')
        self.update()
        return True

    def save_result(self):
        if self.edges is None:
            messagebox.showwarning('Нет данных',
                                   'Сначала загрузите изображение.')
            return
        p = filedialog.asksaveasfilename(
            title='Сохранить результат',
            defaultextension='.png',
            filetypes=[('PNG', '*.png'), ('JPEG', '*.jpg'),
                       ('BMP', '*.bmp'), ('WebP', '*.webp')])
        if not p:
            return
        if save_image(p, self.edges):
            messagebox.showinfo('Сохранено', p)
        else:
            messagebox.showerror('Ошибка',
                                 f'Не удалось сохранить:\n{p}')

    def on_close(self):
        if self.gray is not None:
            lo, hi = self._ranges()
            lines = [
                '=' * 52,
                'Значения при выходе:',
                '-' * 52,
                f'  Canny min = {lo}',
                f'  Canny max = {hi}',
                '-' * 52,
                'Готовый вызов:',
                f'  edges = cv2.Canny(gray, {lo}, {hi})',
                '=' * 52,
            ]
            safe_print('\n'.join(lines))
        self.root.destroy()


if __name__ == '__main__':
    root = tk.Tk()
    app = CannyViewer(root)
    root.mainloop()
