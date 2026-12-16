# ДЗ 2. Персональные рекомендации статей Дзена

**Студент** — Останин Андрей Михайлович

**Датасет** — [Дзен](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1), тексты статей и бинарные оценки пользователей. В исходном train 75 910 пользователей, 104 503 статьи и 42 185 503 оценки. Для локальных экспериментов берём 5 000 пользователей с наименьшими значениями SHA-256 от строки `seed|userId` при `seed = 42`. В подвыборке 102 234 статьи с оценками и 2 813 723 взаимодействия в train, из них 384 020 положительных. Каталог включает все статьи из метаданных.

**Задача** — собрать персональный top-10 **новых** статей. Сравниваем TF-IDF и LightGCN, проверяем фильтр релевантности и CatBoost. Главная метрика — NDCG@10, дополнительная — Recall@10. [Условие ДЗ](https://docs.google.com/document/d/1_gL7obhUxAD09bunubvA9k6y0zs4KZ-N4aznk_OrVWw/edit?tab=t.0).

## Результаты на test

| Модель | NDCG@10 | Recall@10 |
|---|---|---|
| Popular (baseline) | 0.003004 | 0.002300 |
| TF-IDF + CatBoost | 0.024523 | **0.016881** |
| TF-IDF + фильтр + CatBoost | 0.022858 | 0.015126 |
| LightGCN только в поиске + CatBoost | 0.021807 | 0.014479 |
| LightGCN только в поиске + фильтр + CatBoost | 0.024164 | 0.015882 |
| LightGCN в поиске и признаках + CatBoost | 0.021604 | 0.014478 |
| **LightGCN в поиске и признаках + фильтр + CatBoost** | **0.025965** | 0.016880 |

В оценку вошли 4 977 пользователей с 76 963 целями. Все варианты с LightGCN объединяют соседей по графу и по тексту. Варианты с фильтром используют порог 0.55 при обучении и выдаче. Для всех вариантов CatBoost веса объединения списков одинаковы и выбраны на val.

На 3 983 пользователях с целями вне пилотной выборки граф дал прирост NDCG@10 в 14.1% к тексту при включённом фильтре. Без фильтра граф уступил тексту. [График сравнения](comparison.png).

Параметры, подбор и выводы — в [`experiments.ipynb`](experiments.ipynb). Для просмотра без Jupyter доступна [PDF-версия](experiments.pdf).

## Структура

| Путь | Что это |
|---|---|
| `experiments.ipynb` | Основной ноутбук с подготовкой данных, EDA, обучением, сравнением и выводами |
| `experiments.pdf` | Выполненный ноутбук с графиками и таблицами |
| `models/data.py` | Потоковое чтение архива и воспроизводимое разбиение |
| `models/graph.py` | Обучение LightGCN на положительных рёбрах и тройках BPR |
| `models/retrieval.py` | TF-IDF, ближайшие соседи и объединение списков |
| `models/relevance.py` | Разметка по полному тексту и LSA, признаки пар и фильтр |
| `models/ranking.py` | Примеры по явным оценкам, CatBoost и персональный top-10 |
| `models/evaluation.py` | Recall и NDCG по пользователям и группам, парный bootstrap |
| `test_protocol.py` | Проверки разбиения, поиска соседей, выдачи и метрик |

## Запуск

1. Скачайте архив в `hw2/data/` или задайте переменную `ZEN_ARCHIVE` с путём к уже скачанному архиву. Распаковывать его не нужно.
2. Из папки `hw2/` выполните `python -m pip install -r requirements.txt` в окружении Python 3.12 и запустите `experiments.ipynb` целиком. В Jupyter выберите ядро этого окружения.

### Загрузка данных

```bash
mkdir -p data
curl -fLsS --retry 2 'https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1' -o data/zen_dataset.tar.gz
shasum -a 256 data/zen_dataset.tar.gz
```

Контрольная сумма SHA-256 использованного архива — `fccb1606c88648bfb991a92d15f94fa0fd789ccb0e1f74111f14915c28dcfeb3`.

В файле `user_ratings.gz` хранятся `trainRatings` и `testRatings`, в `item_meta.gz` — заголовки и тексты статей. Времени событий нет. Внутри пользователя сортируем взаимодействия по SHA-256 от `seed|userId|itemId`. Примерно 60% train отводим под историю, по 20% — под обучение аттрактивности и val. Исходные тестовые оценки читаем после формирования выдачи всех моделей.

### Запуск из терминала на macOS и Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python - <<'PY'
import nbformat
from nbclient import NotebookClient
path = "experiments.ipynb"
book = nbformat.read(path, as_version=4)
NotebookClient(book, timeout=900, kernel_name="python3").execute()
nbformat.validate(book)
nbformat.write(book, path)
PY
```
