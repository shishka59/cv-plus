"""Curve Fit Starter — аппроксимация данных моделями (curve_fit), остатки и готовый код."""
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

try:
    from _tuner import PlotCanvas, TunerBase, load_csv_numeric
except ImportError:
    from extra._tuner import PlotCanvas, TunerBase, load_csv_numeric


_MODELS = {
    'linear: a*x + b': (
        2,
        lambda x, p: p[0] * x + p[1],
        'def model(x, a, b):\n      return a * x + b',
        ('a', 'b'),
    ),
    'poly2: a*x² + b*x + c': (
        3,
        lambda x, p: p[0] * x ** 2 + p[1] * x + p[2],
        'def model(x, a, b, c):\n      return a * x**2 + b * x + c',
        ('a', 'b', 'c'),
    ),
    'exp: a*exp(b*x) + c': (
        3,
        lambda x, p: p[0] * np.exp(np.clip(p[1] * x, -35.0, 35.0)) + p[2],
        'def model(x, a, b, c):\n      return a * np.exp(b * x) + c',
        ('a', 'b', 'c'),
    ),
    'log: a*ln(x) + b': (
        2,
        lambda x, p: p[0] * np.log(np.maximum(1e-6, x)) + p[1],
        'def model(x, a, b):\n      return a * np.log(x) + b',
        ('a', 'b'),
    ),
    'sine: a*sin(b*x + c)': (
        3,
        lambda x, p: p[0] * np.sin(p[1] * x + p[2]),
        'def model(x, a, b, c):\n      return a * np.sin(b * x + c)',
        ('a', 'b', 'c'),
    ),
    'gaussian: a*exp(-((x-b)/c)²)': (
        3,
        lambda x, p: p[0] * np.exp(-((x - p[1]) / np.where(np.abs(p[2]) < 1e-4, 1e-4, p[2])) ** 2),
        'def model(x, a, b, c):\n      return a * np.exp(-((x - b) / c) ** 2)',
        ('a', 'b', 'c'),
    ),
}


def _fit_curve(fn, x: np.ndarray, y: np.ndarray,
               p0: np.ndarray, bound: float) -> np.ndarray:
    """Аппроксимация через scipy.optimize.curve_fit или встроенный Левенберг–Марквардт."""
    lo = np.full_like(p0, -bound, dtype=np.float64)
    hi = np.full_like(p0, bound, dtype=np.float64)
    p_init = np.clip(p0.astype(np.float64), lo + 1e-6, hi - 1e-6)

    try:
        from scipy.optimize import curve_fit  # type: ignore
        popt, _ = curve_fit(
            lambda xv, *params: fn(xv, np.asarray(params)),
            x, y, p0=p_init, bounds=(lo, hi), maxfev=4000)
        return np.asarray(popt, dtype=np.float64)
    except Exception:
        pass

    # Чистый NumPy Левенберг–Марквардт с проекцией на bounds
    p = p_init.copy()
    lam = 1e-2
    r = y - fn(x, p)
    cost = float(np.dot(r, r))
    m = len(p)

    for _ in range(90):
        jac = np.empty((len(x), m), dtype=np.float64)
        for j in range(m):
            eps = max(1e-6, 1e-5 * abs(p[j]))
            p_plus = p.copy()
            p_plus[j] += eps
            jac[:, j] = (fn(x, p_plus) - (y - r)) / eps

        jtj = jac.T @ jac
        jtr = jac.T @ r
        diag = np.maximum(1e-6, np.diag(jtj))
        try:
            step = np.linalg.solve(jtj + lam * np.diag(diag), jtr)
        except np.linalg.LinAlgError:
            break

        cand = np.clip(p + step, lo, hi)
        r_cand = y - fn(x, cand)
        cost_cand = float(np.dot(r_cand, r_cand))
        if np.isfinite(cost_cand) and cost_cand < cost:
            if abs(cost - cost_cand) < 1e-10 * (1.0 + cost):
                p = cand
                break
            p, r, cost = cand, r_cand, cost_cand
            lam = max(1e-7, lam * 0.4)
        else:
            lam = min(1e7, lam * 4.0)
    return p


class CurveFitStarter(TunerBase):
    title = 'Curve Fit Starter'
    panels = 2
    filetypes = [('CSV / TSV таблицы', '*.csv *.tsv *.txt'), ('Все файлы', '*.*')]
    load_button_text = '📂 Загрузить CSV (x, y)'
    save_button_text = '💾 Сохранить график PNG'

    choices = [
        ('model', 'Модель', list(_MODELS.keys()), 'exp: a*exp(b*x) + c'),
    ]
    sliders = [
        ('p0_a', 'p0: a', -15.0, 15.0, 2.0, 0.2),
        ('p0_b', 'p0: b', -6.0, 6.0, 0.5, 0.1),
        ('p0_c', 'p0: c', -15.0, 15.0, 0.5, 0.2),
        ('bounds', 'bounds (±B)', 1.0, 200.0, 30.0, 1.0),
        ('demo_noise', 'Демо-шум', 0.02, 1.20, 0.22, 0.02),
    ]

    def __init__(self, root):
        self.x_data = np.array([], dtype=np.float64)
        self.y_data = np.array([], dtype=np.float64)
        self.popt = np.array([1.0, 1.0, 0.0])
        self._is_custom_csv = False
        super().__init__(root)
        self.generate_demo()

    def _build_extra_buttons(self, left: ttk.Frame, row: int) -> int:
        ttk.Button(left, text='🧪 Демо-данные под модель',
                   command=self.generate_demo).grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=(0, 8))
        return row + 1

    def generate_demo(self):
        self._is_custom_csv = False
        rng = np.random.default_rng(2026)
        m_key = self.get('model')
        _, fn, _, _ = _MODELS[m_key]
        if m_key.startswith('log'):
            x = np.linspace(0.3, 8.0, 55)
            true_p = np.array([2.4, -0.8, 0.0])
        elif m_key.startswith('exp'):
            x = np.linspace(0.0, 4.0, 55)
            true_p = np.array([1.6, 0.65, 0.9])
        elif m_key.startswith('sine'):
            x = np.linspace(0.0, 6.5, 65)
            true_p = np.array([2.8, 1.5, 0.4])
        elif m_key.startswith('gaussian'):
            x = np.linspace(-3.0, 5.0, 60)
            true_p = np.array([3.6, 1.1, 1.3])
        elif m_key.startswith('poly2'):
            x = np.linspace(-3.0, 3.5, 55)
            true_p = np.array([0.75, -1.2, 1.5])
        else:
            x = np.linspace(-2.0, 6.0, 50)
            true_p = np.array([1.7, -0.9, 0.0])

        noise = self.get('demo_noise')
        self.x_data = x
        self.y_data = fn(x, true_p) + rng.normal(0.0, noise, size=x.shape)
        self.root.title(f'{self.title} — Демо ({len(x)} точек)')
        self.update()

    def load_path(self, p: str) -> bool:
        arr, headers = load_csv_numeric(p)
        if arr is None or arr.shape[0] < 3:
            messagebox.showerror('Ошибка CSV',
                                 f'Нужно минимум 3 числовые строки:\n{p}')
            return False
        if arr.shape[1] == 1:
            self.x_data = np.arange(len(arr), dtype=np.float64)
            self.y_data = arr[:, 0]
        else:
            order = np.argsort(arr[:, 0])
            self.x_data = arr[order, 0]
            self.y_data = arr[order, 1]
        self._is_custom_csv = True
        self.path = p
        self.root.title(f'{self.title} — {Path(p).name} ({len(self.x_data)} тчк)')
        self.update()
        return True

    def has_data(self) -> bool:
        return len(self.x_data) >= 3

    def update(self):
        if len(self.x_data) < 3:
            return
        m_key = self.get('model')
        n_par, fn, _, p_names = _MODELS[m_key]

        p0_full = np.array([self.get('p0_a'), self.get('p0_b'),
                            self.get('p0_c')], dtype=np.float64)[:n_par]
        bnd = float(self.get('bounds'))
        x_use = (np.maximum(1e-4, self.x_data)
                 if m_key.startswith('log') else self.x_data)

        self.popt = _fit_curve(fn, x_use, self.y_data, p0_full, bnd)
        y_hat = fn(x_use, self.popt)
        residuals = self.y_data - y_hat
        rmse = float(np.sqrt(np.mean(residuals ** 2)))
        ss_tot = float(np.sum((self.y_data - self.y_data.mean()) ** 2))
        if ss_tot < 1e-12:
            r2 = 1.0 if rmse < 1e-7 else 0.0
        else:
            r2 = max(-99.0, 1.0 - float(np.sum(residuals ** 2)) / ss_tot)

        x_grid = np.linspace(float(x_use.min()), float(x_use.max()), 220)
        y_p0 = fn(x_grid, np.clip(p0_full, -bnd, bnd))
        y_fit_grid = fn(x_grid, self.popt)

        all_y = np.concatenate([self.y_data, y_fit_grid])
        ypad = max(0.2, (float(all_y.max()) - float(all_y.min())) * 0.12)

        c1 = PlotCanvas(width=self.panel_width, height=300)
        c1.set_limits(float(x_use.min()), float(x_use.max()),
                      float(all_y.min()) - ypad, float(all_y.max()) + ypad)
        c1.draw_axes(xlabel='x', ylabel='y')
        c1.scatter(x_use, self.y_data, color=(255, 195, 70), radius=3,
                   label='Данные')
        if np.all(np.isfinite(y_p0)):
            c1.plot_line(x_grid, np.clip(y_p0, all_y.min() - 3 * ypad,
                                         all_y.max() + 3 * ypad),
                         color=(135, 145, 170), thickness=1, dashed=True,
                         label='Начальное p0')
        c1.plot_line(x_grid, y_fit_grid, color=(80, 235, 110), thickness=2,
                     label='curve_fit')
        p1 = c1.finish(f'Аппроксимация (R²={r2:.4f}, RMSE={rmse:.3f})')

        rmax = max(0.05, float(np.max(np.abs(residuals))) * 1.2)
        c2 = PlotCanvas(width=self.panel_width, height=300)
        c2.set_limits(float(x_use.min()), float(x_use.max()), -rmax, rmax)
        c2.draw_axes(xlabel='x', ylabel='y - y_fit')
        c2.hline(0.0, color=(150, 160, 180), thickness=1)
        c2.hline(rmse, color=(80, 120, 200), thickness=1)
        c2.hline(-rmse, color=(80, 120, 200), thickness=1)
        c2.scatter(x_use, residuals, color=(95, 125, 255), radius=3,
                   label='Остатки')
        p2 = c2.finish(f'Остатки (±1σ = ±{rmse:.3f})')

        self.result = np.hstack([p1, p2])
        self.render_panels([p1, p2])

        par_txt = ', '.join(
            f'{nm}={val:.4f}' for nm, val in zip(p_names, self.popt))
        self.info.configure(
            text=f'{m_key}  |  {par_txt}  |  R²={r2:.4f}, RMSE={rmse:.4f}')

    def code_lines(self):
        m_key = self.get('model')
        n_par, _, fn_src, p_names = _MODELS[m_key]
        p0_vals = [self.get('p0_a'), self.get('p0_b'), self.get('p0_c')][:n_par]
        bnd = self.get('bounds')
        popt_str = ', '.join(f'{v:.6f}' for v in self.popt)
        return [
            'Значения при выходе (Curve Fit Starter):',
            '-' * 56,
            f'  model  = {m_key!r}',
            f'  p0     = {p0_vals}',
            f'  bounds = (-{bnd}, {bnd})',
            f'  popt   = [{popt_str}]  # ({", ".join(p_names)})',
            '-' * 56,
            'Готовый код:',
            '  from scipy.optimize import curve_fit',
            f'  {fn_src}',
            f'  popt, pcov = curve_fit(model, x, y, p0={p0_vals}, bounds=(-{bnd}, {bnd}))',
        ]


if __name__ == '__main__':
    root = tk.Tk()
    CurveFitStarter(root)
    root.mainloop()
