# Исправление опечаток и сегментация одежды

Проверяем, как ручная разметка и синтетические данные влияют на качество моделей. Для каждой задачи сравниваем четыре варианта обучения на пяти фолдах и отдельном тесте.

## Ноутбуки

Графики и примеры предсказаний можно посмотреть без запуска кода.

| Задача | Данные и разметка | Синтетика | Обучение и оценка |
|---|---|---|---|
| Опечатки в RuSpellGold | [Анализ текстов](notebooks/text/text_EDA.ipynb) | [Генерация опечаток](notebooks/text/text_synthetic.ipynb) | [BiLSTM](notebooks/text/text_training.ipynb) |
| Одежда на фото | [Анализ масок](notebooks/fashion/fashion_EDA.ipynb) | [Создание сцен](notebooks/fashion/fashion_synthetic.ipynb) | [YOLO26n-seg](notebooks/fashion/fashion_training.ipynb) |

## Лучшие результаты на тесте

- [Текст](notebooks/text/text_training.ipynb) — на исходных строках лучший микро-F1 у BiLSTM без пополнения (29,69 %). После перестановки букв лучший результат у R+H+S (17,46 %).
- [Фото](notebooks/fashion/fashion_training.ipynb) — сочетание ручной разметки и синтетики повысило mAP50–95 по маскам с 44,98 % до 48,59 %.

## Запуск

Нужен Python 3.11 или новее. В корне проекта создайте окружение и выберите его как ядро Jupyter.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Текст.** Скрипт скачает [датасет, разметку и синтетику](https://huggingface.co/datasets/Monyzik/framework-coursework-text).

```bash
python scripts/install_dependencies.py text
python scripts/download_data.py text
```

Выполните [ноутбук BiLSTM](notebooks/text/text_training.ipynb). Он обучает сеть с нуля на четырёх вариантах данных по 30 эпох. Для каждого варианта есть один запуск на общей выборке и пять на фолдах. Отдельно проверяем раннюю остановку на базовом варианте R.

Веса сохраняются в `data/text-bilstm`, метрики и графики — в `data/text-bilstm/results`. Если локальные веса, данные и настройки сохранились, при повторном запуске ноутбук пропускает обучение.

**Фото.** Скачайте с [Kaggle](https://www.kaggle.com/competitions/imaterialist-fashion-2020-fgvc7/data) папку `train` и файл `train.csv`. Положите их в один каталог. В команде укажите путь к папке `train`. Скрипт загрузит [остальные данные](https://huggingface.co/datasets/Monyzik/fashion-dataset).

```bash
python scripts/install_dependencies.py fashion
python scripts/download_data.py fashion --from-hub --kaggle-train /path/to/kaggle/train
```

По умолчанию ноутбук YOLO строит графики по [сохранённым метрикам](data/fashion-training-results/) без повторного обучения.

<details>
<summary>Как повторить все 24 запуска на GPU</summary>

В ячейке настроек ноутбука YOLO замените значения этих переменных. Для результатов выберите новую папку.

```python
RUNS = OUTPUT / "runs-full"
PREPARE = TRAIN = EVALUATE = True
RUN_PARTITIONS = PARTITIONS
RUN_VARIANTS = VARIANTS
```

Выполните все ячейки. Каждый вариант обучается на пяти фолдах и на всей обучающей выборке.

</details>

## Инструменты

- Разметка и загрузка данных — Label Studio, Hugging Face Hub.
- Анализ — Jupyter, pandas, NumPy, SciPy, scikit-learn, Matplotlib, RapidFuzz, psutil.
- Нейросети — PyTorch, BiLSTM и YOLO26n-seg.
- Изображения и сегментация — Pillow, torchvision, Ultralytics YOLO, pytorch-fid.

[Зависимости](pyproject.toml) · [Правила разметки](https://docs.google.com/document/d/1lx5aaPe3wv-ph6kmOpC8_nrCsd7wjaRdiBpKLUwXsyA/edit) · [Задание](https://docs.google.com/document/d/11FImvh4eHeRWtcnD9d7clp5odWMGEvZi_blaD6-a8go/edit)
