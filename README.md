# MLOps Lab 1: Synthetic Transport/Metro Classification

**Автор:** Пащенко Микола Ігорович 
**Група:** ТР-51мп
**Дата:** 20.05.2026  
**Варіант:** 11

## Опис проекту

Проект реалізує MLOps workflow для задачі класифікації стану метро на основі
синтетичного транспортного датасету. Дані генеруються локально, модельні
експерименти логуються в MLflow, а датасет і найкраща модель версіонуються
через DVC.

Задача класифікації має три класи:

- `0` - normal traffic
- `1` - crowded
- `2` - delayed

Для варіанту 11 використовуються такі моделі:

- основна модель: `DecisionTreeClassifier`
- альтернативні моделі: `RandomForestClassifier`, `KNeighborsClassifier`

## Структура проекту

```text
Lab1_MLOps/
├── data/
│   ├── raw/                  # згенерований Synthetic Transport/Metro Dataset
│   ├── processed/            # місце для підготовлених даних
│   └── external/             # місце для зовнішніх джерел даних
├── models/                   # збережена модель та таблиця результатів
├── notebooks/                # місце для EDA та експериментальних notebook-файлів
├── src/                      # місце для майбутніх модулів проекту
├── tests/                    # місце для тестів
├── create_dataset.py         # генерація синтетичного metro dataset
├── pipeline.py               # фабрика sklearn Pipeline
├── train.py                  # запуск MLflow експериментів
├── train_pipeline.py         # тренування та збереження найкращого pipeline
├── requirements.txt          # зафіксовані залежності
└── README.md                 # документація проекту
```

## Швидкий старт

### Встановлення

```powershell
git clone [url-репозиторію]
cd Lab1_MLOps
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### Отримання даних

Якщо дані вже збережені в DVC remote:

```powershell
dvc pull
```

Якщо потрібно створити датасет заново:

```powershell
python create_dataset.py
dvc add data/raw/metro_transport.csv
```

### Тренування

Запуск усіх експериментів:

```powershell
python train.py
```

Тренування та збереження найкращого pipeline:

```powershell
python train_pipeline.py
dvc add models/pipeline.pkl
```

Перегляд результатів у MLflow:

```powershell
mlflow ui
```

Після запуску відкрити `http://127.0.0.1:5000`.

## Опис датасету

Датасет `data/raw/metro_transport.csv` містить 1500 записів і 10 колонок.
Ознаки описують роботу метро: годину, день тижня, вихідний день, температуру,
опади, кількість станцій, пасажиропотік, інциденти та інтервал між потягами.

Цільова змінна:

- `status = 0` - нормальний стан руху
- `status = 1` - перевантаженість
- `status = 2` - затримка

Розподіл класів у поточній версії датасету:

| Class | Meaning | Rows |
|-------|---------|------|
| 0 | normal traffic | 949 |
| 1 | crowded | 267 |
| 2 | delayed | 284 |

## Результати

### Експерименти

| Run | Model | Parameters | Accuracy | Macro F1 | Notes |
|-----|-------|------------|----------|----------|-------|
| 1 | Random Forest | `n_estimators=200`, `max_depth=None`, `min_samples_leaf=1` | 0.8600 | 0.8162 | Найкращий результат |
| 2 | KNN | `n_neighbors=5`, `weights=uniform` | 0.8400 | 0.7873 | Альтернативна модель |
| 3 | Random Forest | `n_estimators=100`, `max_depth=5`, `min_samples_leaf=2` | 0.8400 | 0.7834 | Альтернативна модель |
| 4 | Decision Tree | `max_depth=3`, `min_samples_leaf=5` | 0.8333 | 0.7799 | Основна модель |
| 5 | KNN | `n_neighbors=9`, `weights=distance` | 0.8233 | 0.7679 | Альтернативна модель |
| 6 | Decision Tree | `max_depth=5`, `min_samples_leaf=3` | 0.8067 | 0.7548 | Основна модель |
| 7 | Decision Tree | `max_depth=None`, `min_samples_leaf=1` | 0.7700 | 0.6986 | Основна модель |

Повна таблиця результатів збережена у `models/experiment_results.csv`.

### Найкраща модель

- **Модель:** Random Forest Classifier
- **Параметри:** `n_estimators=200`, `max_depth=None`, `min_samples_leaf=1`
- **Accuracy:** 0.8600
- **Macro F1:** 0.8162
- **Run ID:** `8ae1896283824a749010bd5ad3f3a3d9`
- **Файл моделі:** `models/pipeline.pkl`

## Використання моделі

```python
import pickle
import pandas as pd

with open("models/pipeline.pkl", "rb") as model_file:
    model = pickle.load(model_file)

sample = pd.DataFrame(
    [
        {
            "hour": 8,
            "day_of_week": 1,
            "is_weekend": 0,
            "temperature_c": 12.5,
            "rain_mm": 1.2,
            "station_count": 15,
            "passenger_count": 760,
            "incident_count": 0,
            "train_interval_min": 6.8,
        }
    ]
)

prediction = model.predict(sample)
print(prediction)
```

## DVC

Датасет та найкраща модель додані під DVC:

```powershell
dvc add data/raw/metro_transport.csv
dvc add models/pipeline.pkl
git add data/raw/metro_transport.csv.dvc models/pipeline.pkl.dvc .gitignore
git commit -m "Track dataset and trained model with DVC"
dvc push
```

Перевірка стану DVC:

```powershell
dvc status
```

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError` під час запуску скриптів | Активувати `.venv` і виконати `pip install -r requirements.txt` |
| MLflow UI не відкривається | Перевірити, що команда `mlflow ui` запущена з кореня проекту |
| Немає файлу `data/raw/metro_transport.csv` | Виконати `python create_dataset.py` або `dvc pull` |
| Немає файлу `models/pipeline.pkl` | Виконати `python train_pipeline.py` або `dvc pull` |
| DVC показує змінені дані | Виконати `dvc status`, потім за потреби `dvc add ...` і `dvc push` |
