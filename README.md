# Обогащение данных: текст и одежда

Проверяем, как ручные примеры и синтетика влияют на исправление опечаток и сегментацию одежды. Выберите строку в таблице и открывайте ноутбуки слева направо. Для чтения сохранённых графиков и результатов достаточно открыть `.ipynb`.

| Задача | 1. Данные и ручная разметка | 2. Создание и анализ синтетики | 3. Обучение и оценка |
|---|---|---|---|
| Опечатки в RuSpellGold | [Корпус и согласие аннотаторов](notebooks/text/text_EDA.ipynb) | [Как внесены опечатки, перплексия и t-SNE](notebooks/text/text_synthetic.ipynb) | [Пять вариантов и результаты](notebooks/text/text_training.ipynb) |
| Одежда, Fashion 4.1.0 | [Фото, маски и согласие аннотаторов](notebooks/fashion/fashion_EDA.ipynb) | [Сцены, маски, FID и t-SNE](notebooks/fashion/fashion_synthetic.ipynb) | [Подготовка выборок и YOLO26n-seg](notebooks/fashion/fashion_training.ipynb) |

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

**Одежда.** Для обучения на GPU начните с [подготовительного ноутбука на Hugging Face](https://huggingface.co/datasets/Monyzik/fashion-dataset/blob/675492a42174b973a4f69dacba44f1e31f0cb6e0/training/prepare.ipynb). Он собирает выбранное разбиение и выводит команду для YOLO26n-seg. В комплекте 195 ручных фотографий с исправленной разметкой и 4 094 синтетические сцены с людьми. Для 5 458 исходных фото и 1 364 аугментаций потребуются папка JPEG и таблица из официального [набора Kaggle](https://www.kaggle.com/competitions/imaterialist-fashion-2020-fgvc7/data).

Для ноутбуков этого репозитория скачайте метаданные и синтетику. Если у вас уже есть полный локальный архив, его можно передать через `--synthetic-archive` вместо `--from-hub`.

```bash
python scripts/install_dependencies.py fashion
python scripts/download_data.py fashion --from-hub \
  --kaggle-train /path/to/kaggle/train
```

В каждом из пяти фолдов и в общем разбиении 559 кадров закреплены за обучением. В их числе вся пилотная выборка и подтверждённые группы связанных снимков. Общий тест содержит 546 реальных фото. Подготовка данных и обучение включаются отдельно в третьем ноутбуке. Полную серию запускает Юля на GPU.

[Данные по тексту](https://huggingface.co/datasets/Monyzik/framework-coursework-text) · [Манифесты Fashion](https://huggingface.co/datasets/Monyzik/fashion-dataset) · [Правила разметки](https://docs.google.com/document/d/1lx5aaPe3wv-ph6kmOpC8_nrCsd7wjaRdiBpKLUwXsyA/edit) · [Требования курсовой](https://docs.google.com/document/d/11FImvh4eHeRWtcnD9d7clp5odWMGEvZi_blaD6-a8go/edit)
