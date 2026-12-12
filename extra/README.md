# `extra/` — коллекция из 26 интерактивных подборщиков параметров

Все утилиты построены в том же стиле, что `hsv_picker.py` и `canny.py`:
**небольшой Tkinter-интерфейс, ползунки с живым предпросмотром «до / после» и печать готового Python-кода в консоль при закрытии окна**.

Общий каркас `TunerBase`, векторный холст графиков `PlotCanvas` и хелперы чтения/сохранения изображений, WAV и CSV находятся в `_tuner.py` (с прямой интеграцией корневого `../_common.py`). Все 26 инструментов работают «из коробки» только на `opencv-python` + `numpy` + `Pillow` + `tkinter`, а при наличии `scipy`, `soundfile` или `scikit-learn` автоматически задействуют их.

## Быстрый запуск каталога

```bash
python3 extra/launcher.py
```

Или запуск любой утилиты напрямую:

```bash
python3 extra/threshold_picker.py
```

---

## Полный список утилит (26 шт.)

### 🥇 Топ-5 OpenCV
| Файл | Назначение |
|---|---|
| `threshold_picker.py` | Бинаризация: Global, Otsu, Triangle, Adaptive Mean / Gaussian (`thresh`, `blockSize`, `C`) |
| `blur_tuner.py` | Сглаживание: Gaussian, Median, Bilateral, Box + карта удалённых деталей x4 |
| `morphology_tuner.py` | Морфология: `erode`, `dilate`, `open`, `close`, `gradient`, `tophat`, `blackhat` (`rect`/`ellipse`/`cross`) |
| `hough_tuner.py` | Поиск прямых `HoughLinesP` и окружностей `HoughCircles` с предпросмотром Canny |
| `contour_filter.py` | Фильтр контуров по площади, периметру, округлости, `RETR_*` и `CHAIN_*` |

### 🖼️ Расширенный CV
| Файл | Назначение |
|---|---|
| `color_space_explorer.py` | Исследование отдельных каналов `BGR`, `RGB`, `HSV`, `LAB`, `YCrCb`, `HLS`, `XYZ` + `normalize` |
| `clahe_tuner.py` | Локальное выравнивание гистограммы `createCLAHE` (`LAB`, `HSV`, `Grayscale`) |
| `perspective_warp_picker.py` | Интерактивный выбор 4 углов мышью и расчёт матрицы `getPerspectiveTransform` |
| `template_match_tuner.py` | Поиск по шаблону (`matchTemplate`) с выделением шаблона мышью и тепловой картой отклика |
| `feature_detector_comparator.py` | Сравнение ключевых точек `ORB`, `SIFT`, `AKAZE`, `BRISK` (совместимо с OpenCV 4 и 5) |
| `bg_subtraction_tuner.py` | Вычитание фона `MOG2` / `KNN` на видео, камере или одиночном фото (виртуальный фон) |
| `stereo_sgbm_tuner.py` | Настройка карты диспаритета `StereoSGBM` (включая встроенную демо-стереопару) |
| `optical_flow_tuner.py` | Плотный оптический поток Фарнебака (`calcOpticalFlowFarneback`) на двух кадрах или видео |
| `histogram_viewer.py` | Гистограмма каналов + кумулятивная кривая `CDF` и подсветка диапазона на снимке |

### 🎥 Видео и камера
| Файл | Назначение |
|---|---|
| `camera_exposure_tuner.py` | Настройка `CAP_PROP_EXPOSURE`, `GAIN`, `BRIGHTNESS`, `CONTRAST` + зебра пересветов |
| `video_codec_comparator.py` | Перекодирование клипа кодеками `MJPG`, `XVID`, `mp4v`, `avc1` со сравнением КБ, кбит/с и PSNR |
| `framerate_resolution_picker.py` | Сравнение реально измеренного FPS с `cap.get(CAP_PROP_FPS)` и проверка разрешения |

### 🔊 Звук
| Файл | Назначение |
|---|---|
| `butterworth_filter_tuner.py` | Фильтр Баттерворта (`lowpass`/`highpass`/`bandpass`/`bandstop`): осциллограмма + спектр до/после |
| `fft_window_comparator.py` | Сравнение спектральной утечки окон `Hann`, `Hamming`, `Blackman`, `Bartlett`, `Kaiser`, `Rectangular` |
| `eq_compressor_tuner.py` | 5-полосный эквалайзер + динамический компрессор с кривой Gain Reduction |

### 📈 Сигналы и данные
| Файл | Назначение |
|---|---|
| `curve_fit_starter.py` | Нелинейная аппроксимация CSV (`linear`, `poly2`, `exp`, `log`, `sine`, `gaussian`) + график остатков |
| `peak_finder_tuner.py` | Подбор параметров `find_peaks`: `height`, `threshold`, `distance`, `prominence`, `width` |
| `fft_analyzer.py` | Спектрограмма STFT + интерактивный частотный срез в выбранный момент времени |

### 🤖 ML и данные
| Файл | Назначение |
|---|---|
| `cluster_visualizer.py` | 2D-кластеризация `KMeans`, `DBSCAN`, `Agglomerative` с расчётом Silhouette score |
| `classifier_threshold_picker.py` | Подбор порога вероятности классификатора: ROC-кривая (AUC) + матрица ошибок в реальном времени |
| `pca_tsne_explorer.py` | 2D-проекция многомерных данных методами `PCA` и `t-SNE` |
