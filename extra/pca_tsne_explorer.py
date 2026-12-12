"""PCA / t-SNE Explorer — интерактивное снижение размерности многомерных данных в 2D."""
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

try:
    from _tuner import PALETTE_BGR, PlotCanvas, TunerBase, load_csv_numeric
except ImportError:
    from extra._tuner import PALETTE_BGR, PlotCanvas, TunerBase, load_csv_numeric


def _make_hd_dataset(name: str, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if name.startswith('Мини-цифры'):
        # 5 классов прототипов 8x8 (64D): 0, 1, 2, 3, 4 с вариациями и шумом
        protos = np.zeros((5, 8, 8), dtype=np.float64)
        # 0: кольцо
        protos[0, 1:7, 2:6] = 1.0
        protos[0, 2:6, 3:5] = 0.0
        # 1: вертикальный штрих
        protos[1, 1:7, 3:5] = 1.0
        # 2: Z-образный
        protos[2, 1, 2:6] = protos[2, 4, 2:6] = protos[2, 6, 2:6] = 1.0
        protos[2, 2:4, 5] = protos[2, 5, 2] = 1.0
        # 3: три перекладины + правый край
        protos[3, 1, 2:6] = protos[3, 4, 2:6] = protos[3, 6, 2:6] = 1.0
        protos[3, 1:7, 5] = 1.0
        # 4: вилка сверху + правый штрих
        protos[4, 1:4, 2] = protos[4, 4, 2:6] = protos[4, 1:7, 5] = 1.0

        xs, ys = [], []
        for cls in range(5):
            for _ in range(36):
                sample = np.roll(protos[cls], rng.integers(-1, 2), axis=1)
                noisy = sample + rng.normal(0, 0.25, size=(8, 8))
                xs.append(noisy.ravel())
                ys.append(cls)
        return np.array(xs), np.array(ys, dtype=int)

    if name.startswith('Спирали'):
        xs, ys = [], []
        basis = rng.normal(0, 1.0, size=(3, 10))
        for cls in range(3):
            t = np.linspace(0.4, 3.8, 55)
            ang = t * 1.9 + cls * (2.0 * np.pi / 3.0)
            pts3 = np.column_stack([t * np.cos(ang), t * np.sin(ang),
                                    0.6 * np.sin(2 * t)])
            pts10 = pts3 @ basis + rng.normal(0, 0.35, size=(len(t), 10))
            xs.append(pts10)
            ys.append(np.full(len(t), cls, dtype=int))
        return np.vstack(xs), np.concatenate(ys)

    # Кластеры в 12D
    centers = rng.normal(0, 2.2, size=(4, 12))
    labels = rng.integers(0, 4, size=180)
    x = centers[labels] + rng.normal(0, 0.95, size=(180, 12))
    return x, labels


def _pca_numpy(x: np.ndarray, n_comp: int):
    xc = x - x.mean(axis=0, keepdims=True)
    u, s, _vt = np.linalg.svd(xc, full_matrices=False)
    var = (s ** 2) / max(1, len(x) - 1)
    ratios = var / max(1e-12, float(var.sum()))
    k = min(n_comp, u.shape[1])
    proj = u[:, :max(2, k)] * s[:max(2, k)]
    return proj[:, :2], ratios[:k]


def _tsne_numpy(x: np.ndarray, perplexity: float, lr: float,
                n_iter: int) -> tuple[np.ndarray, np.ndarray]:
    """Компактный векторизованный t-SNE на NumPy (PCA-инициализация + импульс)."""
    n = len(x)
    xc = (x - x.mean(axis=0)) / max(1e-9, float(x.std()))
    diff = xc[:, None, :] - xc[None, :, :]
    d2 = np.sum(diff * diff, axis=2)

    target_h = np.log(max(2.0, min(perplexity, n - 1.5)))
    p_cond = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        di = np.delete(d2[i], i)
        beta = 1.0
        lo, hi = -np.inf, np.inf
        pi = np.zeros(n - 1, dtype=np.float64)
        for _ in range(30):
            e = np.exp(-di * beta)
            s_e = float(e.sum())
            if s_e < 1e-30:
                e = np.ones_like(di)
                s_e = float(len(di))
            pi = e / s_e
            h = np.log(s_e) + beta * float(np.dot(di, pi))
            h_diff = h - target_h
            if abs(h_diff) < 1e-4:
                break
            if h_diff > 0:
                lo = beta
                beta = beta * 2.0 if not np.isfinite(hi) else 0.5 * (beta + hi)
            else:
                hi = beta
                beta = beta * 0.5 if not np.isfinite(lo) else 0.5 * (beta + lo)
        row = np.insert(pi, i, 0.0)
        p_cond[i] = row

    p_mat = (p_cond + p_cond.T) / (2.0 * n)
    p_mat = np.maximum(p_mat, 1e-12)

    # Инициализация первыми двумя главными компонентами
    y, _ = _pca_numpy(xc, 2)
    y = y / max(1e-9, float(np.std(y))) * 1e-2
    vel = np.zeros_like(y)
    kl_hist = []
    exag_steps = min(40, n_iter // 3)

    for it in range(n_iter):
        yd = y[:, None, :] - y[None, :, :]
        inv = 1.0 / (1.0 + np.sum(yd * yd, axis=2))
        np.fill_diagonal(inv, 0.0)
        q_sum = max(1e-12, float(inv.sum()))
        q_mat = np.maximum(inv / q_sum, 1e-12)

        p_eff = p_mat * 4.0 if it < exag_steps else p_mat
        pq = (p_eff - q_mat) * inv
        grad = 4.0 * (pq[:, :, None] * yd).sum(axis=1)

        mom = 0.5 if it < exag_steps else 0.8
        vel = mom * vel - (lr * 0.05) * grad
        y = y + vel
        y -= y.mean(axis=0, keepdims=True)

        if it >= exag_steps or it % 4 == 0:
            kl = float(np.sum(p_mat * np.log(p_mat / q_mat)))
            kl_hist.append(max(0.0, kl))

    return y, np.array(kl_hist, dtype=np.float64)


class PcaTsneExplorer(TunerBase):
    title = 'PCA / t-SNE Explorer'
    panels = 2
    filetypes = [('CSV таблицы', '*.csv *.tsv *.txt'), ('Все файлы', '*.*')]
    load_button_text = '📂 Загрузить CSV (последний стлб = класс)'
    save_button_text = '💾 Сохранить график PNG'

    choices = [
        ('dataset', 'Датасет', [
            'Мини-цифры 8x8 (64D)',
            'Кластеры в 12D',
            'Спирали в 10D',
        ], 'Мини-цифры 8x8 (64D)'),
        ('method', 'Метод', ['PCA', 't-SNE'], 't-SNE'),
    ]
    sliders = [
        ('n_components', 'PCA комп.', 2, 10, 6, 1),
        ('perplexity', 'perplexity', 5, 50, 20, 1),
        ('learning_rate', 'learning_rate', 10, 300, 100, 10),
        ('n_iter', 'Итерации t-SNE', 50, 250, 125, 25),
    ]

    def __init__(self, root):
        self.x_hd = np.zeros((0, 4), dtype=np.float64)
        self.labels = np.zeros(0, dtype=int)
        self._custom_csv = False
        self._ds_name = ''
        super().__init__(root)
        self.load_demo()

    def _build_extra_buttons(self, left: ttk.Frame, row: int) -> int:
        ttk.Button(left, text='🎲 Перегенерировать датасет',
                   command=self.load_demo).grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=(0, 8))
        return row + 1

    def load_demo(self):
        self._custom_csv = False
        self._ds_name = self.get('dataset')
        self.x_hd, self.labels = _make_hd_dataset(self._ds_name)
        self.root.title(
            f'{self.title} — {self._ds_name} ({self.x_hd.shape[0]}x{self.x_hd.shape[1]})')
        self.update()

    def load_path(self, p: str) -> bool:
        arr, _ = load_csv_numeric(p)
        if arr is None or arr.shape[0] < 6 or arr.shape[1] < 2:
            messagebox.showerror(
                'Ошибка CSV', f'Нужно >=6 строк и >=2 числовых колонок:\n{p}')
            return False
        arr = arr[:300]
        if arr.shape[1] >= 3:
            self.x_hd = arr[:, :-1]
            raw_lbl = arr[:, -1]
            _, inv = np.unique(np.round(raw_lbl, 4), return_inverse=True)
            self.labels = inv if len(np.unique(inv)) <= 12 else np.zeros(len(arr), dtype=int)
        else:
            self.x_hd = arr
            self.labels = np.zeros(len(arr), dtype=int)
        self._custom_csv = True
        self.path = p
        self.root.title(
            f'{self.title} — {Path(p).name} ({self.x_hd.shape[0]}x{self.x_hd.shape[1]})')
        self.update()
        return True

    def has_data(self) -> bool:
        return len(self.x_hd) >= 4

    def update(self):
        if not self._custom_csv and self.get('dataset') != self._ds_name:
            self._ds_name = self.get('dataset')
            self.x_hd, self.labels = _make_hd_dataset(self._ds_name)

        if len(self.x_hd) < 4:
            return

        method = self.get('method')
        n_comp = min(self.get('n_components'), self.x_hd.shape[1])
        perp = float(self.get('perplexity'))
        lr = float(self.get('learning_rate'))
        n_it = self.get('n_iter')

        if method == 'PCA':
            emb, ratios = _pca_numpy(self.x_hd, n_comp)
            cum_var = float(ratios[:2].sum()) * 100.0

            c2 = PlotCanvas(width=self.panel_width, height=310)
            ks = np.arange(1, len(ratios) + 1, dtype=np.float64)
            cum = np.cumsum(ratios) * 100.0
            c2.set_limits(0.7, max(2.3, len(ratios) + 0.3), 0.0, 105.0)
            c2.draw_axes(xlabel='Компонента PC_k', ylabel='Дисперсия (%)')
            c2.plot_line(ks, ratios * 100.0, color=(255, 195, 55),
                         thickness=2, label='Доля PC_k %')
            c2.scatter(ks, ratios * 100.0, color=(255, 195, 55), radius=4)
            c2.plot_line(ks, cum, color=(80, 235, 110),
                         thickness=2, label='Накопленная %')
            c2.scatter(ks, cum, color=(80, 235, 110), radius=4)
            p2 = c2.finish(f'Дисперсия PCA (PC1+PC2 = {cum_var:.1f}%)')
            info = (f'PCA ({self.x_hd.shape[1]}D → 2D)  |  '
                    f'PC1={ratios[0]*100:.1f}%, PC2={ratios[1]*100:.1f}% '
                    f'(сумма 2D = {cum_var:.1f}%)')
        else:
            emb, kl_hist = _tsne_numpy(self.x_hd, perp, lr, n_it)
            final_kl = float(kl_hist[-1]) if len(kl_hist) else 0.0

            c2 = PlotCanvas(width=self.panel_width, height=310)
            xs_it = np.linspace(1, n_it, max(2, len(kl_hist)))
            ys_kl = kl_hist if len(kl_hist) >= 2 else np.array([1.0, 0.5])
            c2.set_limits(1, n_it, max(0.0, float(ys_kl.min()) * 0.9),
                          float(ys_kl.max()) * 1.08 + 0.05)
            c2.draw_axes(xlabel='Итерация', ylabel='KL-дивергенция')
            c2.plot_line(xs_it, ys_kl, color=(235, 135, 225), thickness=2,
                         label=f'KL={final_kl:.3f}')
            p2 = c2.finish(f'Сходимость t-SNE (KL = {final_kl:.3f})')
            info = (f't-SNE ({self.x_hd.shape[1]}D → 2D)  |  '
                    f'perplexity={perp:.0f}, lr={lr:.0f}, iter={n_it}  |  '
                    f'KL={final_kl:.3f}')

        xmin, ymin = emb.min(axis=0)
        xmax, ymax = emb.max(axis=0)
        px = max(0.1, (xmax - xmin) * 0.1)
        py = max(0.1, (ymax - ymin) * 0.1)

        c1 = PlotCanvas(width=self.panel_width, height=310)
        c1.set_limits(xmin - px, xmax + px, ymin - py, ymax + py)
        c1.draw_axes(xlabel='Ось 1', ylabel='Ось 2')
        for cls in sorted(set(self.labels)):
            m = self.labels == cls
            col = PALETTE_BGR[int(cls) % len(PALETTE_BGR)]
            c1.scatter(emb[m, 0], emb[m, 1], color=col, radius=4,
                       label=f'Класс {cls}' if cls < 6 else None)
        p1 = c1.finish(f'2D-проекция {method} ({len(self.x_hd)}x{self.x_hd.shape[1]}D)')

        self.result = np.hstack([p1, p2])
        self.render_panels([p1, p2])
        self.info.configure(text=info)

    def code_lines(self):
        if self.get('method') == 'PCA':
            k = self.get('n_components')
            return [
                'Значения при выходе (PCA Explorer):',
                '-' * 56,
                f'  n_components = {k}',
                '-' * 56,
                'Готовый код:',
                '  from sklearn.decomposition import PCA',
                f'  X_proj = PCA(n_components={k}).fit_transform(X)',
            ]
        perp = self.get('perplexity')
        lr = self.get('learning_rate')
        nit = self.get('n_iter')
        return [
            'Значения при выходе (t-SNE Explorer):',
            '-' * 56,
            f'  perplexity    = {perp}',
            f'  learning_rate = {lr}',
            f'  max_iter      = {nit}',
            '-' * 56,
            'Готовый код:',
            '  from sklearn.manifold import TSNE',
            (f'  X_2d = TSNE(n_components=2, perplexity={perp}, '
             f'learning_rate={lr}, max_iter={nit}, random_state=42).fit_transform(X)'),
        ]


if __name__ == '__main__':
    root = tk.Tk()
    PcaTsneExplorer(root)
    root.mainloop()
