# Обогащение данных: текст и одежда

Проверяем, как ручные примеры и синтетика влияют на исправление опечаток и сегментацию одежды. Выберите строку в таблице и открывайте ноутбуки слева направо. Для чтения сохранённых графиков и результатов достаточно открыть `.ipynb`.

| Задача | 1. Данные и ручная разметка | 2. Создание и анализ синтетики | 3. Обучение и оценка |
|---|---|---|---|
| Опечатки в RuSpellGold | [Корпус и согласие аннотаторов](notebooks/text/text_EDA.ipynb) | [Как внесены опечатки, перплексия и t-SNE](notebooks/text/text_synthetic.ipynb) | [Пять вариантов и результаты](notebooks/text/text_training.ipynb) |
| Одежда, Fashion 4.1.0 | [Фото, маски и согласие аннотаторов](notebooks/fashion/fashion_EDA.ipynb) | [Текущая синтетика и проверка качества](https://huggingface.co/datasets/Monyzik/fashion-dataset/tree/training-ready-2026-12-13) | [Подготовка выборок и YOLO26n-seg](notebooks/fashion/fashion_training.ipynb) |

**R** — исходные данные, **H** — ручные примеры, **S** — синтетика. Сравниваем R, R+H, R+S, R+H+S и R+S_eq. В последнем варианте добавляем столько синтетических примеров, сколько ручных в R+H.

## Запуск

Нужен Python 3.11 или новее. Откройте корень проекта в редакторе с поддержкой Jupyter, например в PyCharm. При первом запуске на macOS или Linux создайте окружение в терминале:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Для имеющегося окружения достаточно активации. Выполните команды для своей задачи и выберите это же окружение как ядро ноутбука. Если зависимости и данные уже установлены, сразу переходите к таблице ноутбуков.

**Текст.** Загрузчик получает корпус, готовые разбиения, разметку Habr и синтетику. После загрузки нажмите «Выполнить все ячейки» в выбранном ноутбуке. Ноутбук обучения сохраняет таблицы в `data/ruspellgold/experiments/`.

```bash
python scripts/install_dependencies.py text
python scripts/download_data.py text
```

**Одежда.** Учебная серия использует релиз `training-ready-2026-12-13` с исправленными группами съёмок. Получите папку JPEG `train` и таблицу `train.csv` из [набора Kaggle](https://www.kaggle.com/competitions/imaterialist-fashion-2020-fgvc7/data). Для запуска используйте этот репозиторий или [комплект курсовой на Hugging Face](https://huggingface.co/datasets/Monyzik/fashion-dataset/resolve/training-ready-2026-12-13/training/coursework.zip).

Загрузчик восстанавливает разметку R из `train.csv`, копирует нужные JPEG и получает H и S. Укажите `--kaggle-annotations /path/to/train.csv`, если таблица лежит отдельно. Архив той же ревизии можно передать через `--synthetic-archive`.

```bash
python scripts/install_dependencies.py fashion
python scripts/download_data.py fashion --from-hub \
  --kaggle-train /path/to/kaggle/train
```

В [ноутбуке обучения](notebooks/fashion/fashion_training.ipynb) включите `PREPARE`, `TRAIN` и `EVALUATE`. Для первой проверки CUDA и сохранения метрик задайте `RUN_PARTITIONS = ("fold-1",)`, `RUN_VARIANTS = ("R+H+S",)`, `EPOCHS = 1`, `BATCH = 8`, `DEVICE = "0"` и `RUNS = OUTPUT / "runs-smoke"`. Для серии восстановите `EPOCHS = 20` и `RUNS = OUTPUT / "runs"`. Сначала выполните все варианты на пяти фолдах. После фиксации настроек используйте общее разбиение с 546 реальными тестовыми фото. Ноутбук сохраняет `best.pt`, параметры и метрики каждого прогона.

[Подготовительный ноутбук на Hugging Face](https://huggingface.co/datasets/Monyzik/fashion-dataset/blob/training-ready-2026-12-13/training/prepare.ipynb) также собирает одну конфигурацию и выводит команду для пробной эпохи YOLO.

[Данные по тексту](https://huggingface.co/datasets/Monyzik/framework-coursework-text) · [Манифесты Fashion](https://huggingface.co/datasets/Monyzik/fashion-dataset) · [Правила разметки](https://docs.google.com/document/d/1lx5aaPe3wv-ph6kmOpC8_nrCsd7wjaRdiBpKLUwXsyA/edit) · [Требования курсовой](https://docs.google.com/document/d/11FImvh4eHeRWtcnD9d7clp5odWMGEvZi_blaD6-a8go/edit)
