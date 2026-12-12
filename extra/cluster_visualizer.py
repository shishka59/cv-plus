"""Cluster Visualizer (2D) — интерактивная кластеризация KMeans / DBSCAN / Agglomerative."""
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

try:
    from _tuner import PALETTE_BGR, PlotCanvas, TunerBase, load_csv_numeric
except ImportError:
    from extra._tuner import PALETTE_BGR, PlotCanvas, TunerBase, load_csv_numeric


def _make_dataset(kind: str, n: int, noise: float, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == 'Two Moons':
        n1 = n // 2
        n2 = n - n1
        a1 = np.linspace(0, np.pi, n1)
        a2 = np.linspace(0, np.pi, n2)
        x1 = np.column_stack([np.cos(a1), np.sin(a1)])
        x2 = np.column_stack([1.0 - np.cos(a2), 0.45 - np.sin(a2)])
        pts = np.vstack([x1, x2]) + rng.normal(0, noise, size=(n, 2))
    elif kind == 'Concentric Circles':
        n1 = n // 2
        n2 = n - n1
        a1 = rng.uniform(0, 2 * np.pi, n1)
        a2 = rng.uniform(0, 2 * np.pi, n2)
        x1 = 0.45 * np.column_stack([np.cos(a1), np.sin(a1)])
        x2 = 1.15 * np.column_stack([np.cos(a2), np.sin(a2)])
        pts = np.vstack([x1, x2]) + rng.normal(0, noise * 0.7, size=(n, 2))
    elif kind == 'Anisotropic':
        centers = np.array([[-1.4, -0.8], [0.2, 1.3], [1.6, -0.5]])
        idx = rng.integers(0, len(centers), size=n)
        raw = centers[idx] + rng.normal(0, noise * 2.2 + 0.15, size=(n, 2))
        rot = np.array([[0.65, -0.60], [-0.35, 0.85]])
        pts = raw @ rot
    else:  # Blobs
        centers = np.array([[-1.4, -1.1], [-1.1, 1.3], [1.3, 1.1], [1.4, -1.2]])
        idx = rng.integers(0, len(centers), size=n)
        pts = centers[idx] + rng.normal(0, noise * 2.4 + 0.15, size=(n, 2))
    return pts


def _kmeans_numpy(x: np.ndarray, k: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(x)
    k = max(1, min(k, n))
    best_labels = np.zeros(n, dtype=int)
    best_centers = x[:k].copy()
    best_inertia = float('inf')

    for _ in range(4):
        # K-Means++ инициализация
        centers = np.empty((k, x.shape[1]), dtype=np.float64)
        centers[0] = x[rng.integers(0, n)]
        for c_i in range(1, k):
            d2 = np.min(((x[:, None, :] - centers[None, :c_i, :]) ** 2).sum(axis=2),
                        axis=1)
            tot = float(d2.sum())
            probs = d2 / tot if tot > 1e-12 else np.full(n, 1.0 / n)
            centers[c_i] = x[rng.choice(n, p=probs)]

        labels = np.zeros(n, dtype=int)
        for _it in range(35):
            dists = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            new_labels = np.argmin(dists, axis=1)
            if np.array_equal(new_labels, labels) and _it > 0:
                break
            labels = new_labels
            for c_i in range(k):
                pts_c = x[labels == c_i]
                if len(pts_c) > 0:
                    centers[c_i] = pts_c.mean(axis=0)

        inertia = float(np.sum((x - centers[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels
            best_centers = centers
    return best_labels, best_centers


def _dbscan_numpy(x: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    n = len(x)
    diff = x[:, None, :] - x[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=2))
    adj = dist <= eps
    core = adj.sum(axis=1) >= min_samples
    labels = np.full(n, -1, dtype=int)
    cid = 0
    for i in range(n):
        if not core[i] or labels[i] != -1:
            continue
        labels[i] = cid
        stack = [i]
        while stack:
            u = stack.pop()
            neighbors = np.where(adj[u])[0]
            for v in neighbors:
                if labels[v] == -1:
                    labels[v] = cid
                    if core[v]:
                        stack.append(int(v))
        cid += 1
    return labels


def _agglomerative_numpy(x: np.ndarray, k: int) -> np.ndarray:
    n = len(x)
    k = max(1, min(k, n))
    diff = x[:, None, :] - x[None, :, :]
    dmat = np.sqrt(np.sum(diff * diff, axis=2))
    np.fill_diagonal(dmat, np.inf)
    clusters = [[i] for i in range(n)]
    sizes = np.ones(n, dtype=np.float64)
    active = np.ones(n, dtype=bool)

    for _ in range(n - k):
        idx_flat = int(np.argmin(dmat))
        a, b = divmod(idx_flat, n)
        if not np.isfinite(dmat[a, b]):
            break
        wa, wb = sizes[a], sizes[b]
        new_d = (wa * dmat[a] + wb * dmat[b]) / (wa + wb)
        dmat[a, :] = new_d
        dmat[:, a] = new_d
        dmat[a, a] = np.inf
        dmat[b, :] = np.inf
        dmat[:, b] = np.inf
        clusters[a].extend(clusters[b])
        sizes[a] = wa + wb
        active[b] = False

    labels = np.zeros(n, dtype=int)
    for cid, grp in enumerate([clusters[i] for i in np.where(active)[0]]):
        for pt_idx in grp:
            labels[pt_idx] = cid
    return labels


def _silhouette_score(x: np.ndarray, labels: np.ndarray) -> float:
    valid = labels >= 0
    xv = x[valid]
    lv = labels[valid]
    uniq = np.unique(lv)
    if len(uniq) < 2 or len(xv) <= len(uniq):
        return 0.0
    diff = xv[:, None, :] - xv[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=2))
    s_vals = np.zeros(len(xv), dtype=np.float64)
    for i in range(len(xv)):
        same = (lv == lv[i])
        same[i] = False
        a_i = float(dist[i, same].mean()) if same.any() else 0.0
        b_i = min(
            float(dist[i, lv == c].mean())
            for c in uniq if c != lv[i]
        )
        denom = max(a_i, b_i)
        s_vals[i] = (b_i - a_i) / denom if denom > 1e-12 else 0.0
    return float(s_vals.mean())


class ClusterVisualizer(TunerBase):
    title = 'Cluster Visualizer (2D)'
    panels = 2
    filetypes = [('CSV таблицы', '*.csv *.tsv *.txt'), ('Все файлы', '*.*')]
    load_button_text = '📂 Загрузить CSV (2D)'
    save_button_text = '💾 Сохранить график PNG'

    choices = [
        ('dataset', 'Датасет',
         ['Blobs', 'Two Moons', 'Concentric Circles', 'Anisotropic'],
         'Two Moons'),
        ('algo', 'Алгоритм', ['KMeans', 'DBSCAN', 'Agglomerative'], 'DBSCAN'),
    ]
    sliders = [
        ('n_clusters', 'n_clusters', 2, 10, 3, 1),
        ('eps', 'DBSCAN eps', 0.05, 1.50, 0.25, 0.02),
        ('min_samples', 'min_samples', 2, 25, 5, 1),
        ('n_points', 'Точек (демо)', 80, 400, 220, 20),
        ('noise', 'Шум (демо)', 0.02, 0.40, 0.09, 0.02),
    ]

    def __init__(self, root):
        self.points = np.zeros((0, 2), dtype=np.float64)
        self._custom_csv = False
        self._last_ds_sig = None
        super().__init__(root)
        self.regenerate_demo()

    def _build_extra_buttons(self, left: ttk.Frame, row: int) -> int:
        ttk.Button(left, text='🎲 Сгенерировать демо заново',
                   command=self.regenerate_demo).grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=(0, 8))
        return row + 1

    def regenerate_demo(self):
        self._custom_csv = False
        self._last_ds_sig = (self.get('dataset'), self.get('n_points'),
                             self.get('noise'))
        self.points = _make_dataset(*self._last_ds_sig)
        self.root.title(f'{self.title} — {self.get("dataset")}')
        self.update()

    def load_path(self, p: str) -> bool:
        arr, _ = load_csv_numeric(p)
        if arr is None or arr.shape[0] < 5 or arr.shape[1] < 2:
            messagebox.showerror('Ошибка CSV',
                                 f'Нужна таблица минимум с 2 колонками:\n{p}')
            return False
        pts = arr[:600, :2].astype(np.float64)
        std = np.maximum(1e-9, pts.std(axis=0))
        self.points = (pts - pts.mean(axis=0)) / std
        self._custom_csv = True
        self.path = p
        self.root.title(f'{self.title} — {Path(p).name} ({len(pts)} тчк)')
        self.update()
        return True

    def has_data(self) -> bool:
        return len(self.points) >= 4

    def update(self):
        if not self._custom_csv:
            sig = (self.get('dataset'), self.get('n_points'), self.get('noise'))
            if sig != self._last_ds_sig:
                self._last_ds_sig = sig
                self.points = _make_dataset(*sig)

        if len(self.points) < 4:
            return

        x = self.points
        algo = self.get('algo')
        k = self.get('n_clusters')
        eps = self.get('eps')
        ms = self.get('min_samples')
        centers = None

        try:
            import sklearn.cluster as skc  # type: ignore
            if algo == 'KMeans':
                mdl = skc.KMeans(n_clusters=k, n_init=5, random_state=42)
                labels = mdl.fit_predict(x)
                centers = mdl.cluster_centers_
            elif algo == 'DBSCAN':
                labels = skc.DBSCAN(eps=eps, min_samples=ms).fit_predict(x)
            else:
                labels = skc.AgglomerativeClustering(n_clusters=k).fit_predict(x)
        except Exception:
            if algo == 'KMeans':
                labels, centers = _kmeans_numpy(x, k)
            elif algo == 'DBSCAN':
                labels = _dbscan_numpy(x, eps, ms)
            else:
                labels = _agglomerative_numpy(x, k)

        sil = _silhouette_score(x, labels)
        n_found = len(set(labels) - {-1})
        n_noise = int((labels == -1).sum())

        xmin, ymin = x.min(axis=0)
        xmax, ymax = x.max(axis=0)
        px = max(0.15, (xmax - xmin) * 0.1)
        py = max(0.15, (ymax - ymin) * 0.1)

        c1 = PlotCanvas(width=self.panel_width, height=310)
        c1.set_limits(xmin - px, xmax + px, ymin - py, ymax + py)
        c1.draw_axes(xlabel='x₁', ylabel='x₂')
        c1.scatter(x[:, 0], x[:, 1], color=(185, 195, 215), radius=4)
        p1 = c1.finish(f'Исходные точки (N={len(x)})')

        c2 = PlotCanvas(width=self.panel_width, height=310)
        c2.set_limits(xmin - px, xmax + px, ymin - py, ymax + py)
        c2.draw_axes(xlabel='x₁', ylabel='x₂')
        if n_noise > 0:
            nm = labels == -1
            c2.scatter(x[nm, 0], x[nm, 1], color=(105, 110, 120),
                       radius=3, label=f'Шум ({n_noise})')
        for cid in sorted(set(labels) - {-1}):
            cm = labels == cid
            col = PALETTE_BGR[cid % len(PALETTE_BGR)]
            c2.scatter(x[cm, 0], x[cm, 1], color=col, radius=4,
                       label=f'Кластер {cid}' if cid < 5 else None)
        if centers is not None:
            c2.scatter(centers[:, 0], centers[:, 1],
                       color=(255, 255, 255), radius=7)
        p2 = c2.finish(
            f'{algo}: кластеров={n_found}, Silhouette={sil:.3f}')

        self.result = np.hstack([p1, p2])
        self.render_panels([p1, p2])
        self.info.configure(
            text=f'{algo}  |  кластеров: {n_found}, шум: {n_noise} тчк  |  '
                 f'Silhouette = {sil:.3f}')

    def code_lines(self):
        algo = self.get('algo')
        if algo == 'KMeans':
            imp = 'from sklearn.cluster import KMeans'
            call = f'labels = KMeans(n_clusters={self.get("n_clusters")}, random_state=42).fit_predict(X)'
        elif algo == 'DBSCAN':
            imp = 'from sklearn.cluster import DBSCAN'
            call = f'labels = DBSCAN(eps={self.get("eps")}, min_samples={self.get("min_samples")}).fit_predict(X)'
        else:
            imp = 'from sklearn.cluster import AgglomerativeClustering'
            call = f'labels = AgglomerativeClustering(n_clusters={self.get("n_clusters")}).fit_predict(X)'
        return [
            'Значения при выходе (Cluster Visualizer):',
            '-' * 56,
            f'  algorithm   = {algo!r}',
            f'  n_clusters  = {self.get("n_clusters")}',
            f'  eps         = {self.get("eps")}',
            f'  min_samples = {self.get("min_samples")}',
            '-' * 56,
            'Готовый код:',
            f'  {imp}',
            f'  {call}',
        ]


if __name__ == '__main__':
    root = tk.Tk()
    ClusterVisualizer(root)
    root.mainloop()
