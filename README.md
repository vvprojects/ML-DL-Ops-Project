# ДЗ1 — ML-пайплайн и Docker

Проект прогнозирует `price` объявлений Inside Airbnb London по данным из `prepared/listings.csv` в Yandex Object Storage. Модель — `HistGradientBoostingRegressor` из scikit-learn.

1. **Репозиторий.** Настройки S3 описаны ниже. Локальные секреты, CSV и артефакты обучения исключены из Git.
2. **Обучение.** `01_training_hw.ipynb` читает данные из S3, показывает статистику снимков и мартовских признаков, обучает бустинг с One-Hot по шагам и сравнивает его с прогнозом по медиане.
3. **Pipeline.** `02_pipeline.ipynb` сравнивает два кодирования по июньской MAE, сохраняет предобработку и выбранную модель вместе в `models/model.pkl`, загружает его и сравнивает прогнозы до и после сериализации.
4. **Docker Batch.** `Dockerfile.train` запускает `train_pipeline.py`, который выполняет тот же процесс и пишет модель в общий Docker volume.
5. **Docker API.** `Dockerfile.api` запускает FastAPI из `api/app.py`. Compose ждёт успешного завершения обучения. API загружает готовую модель из того же volume при старте.

## Данные и выбор модели

- **21 марта 2026 · train.** Обучаем оба варианта pipeline. Числовые пропуски заполняем медианами, категориальные — значением `missing`. Масштабирование деревьям бустинга не требуется.
- **19 июня 2026 · validation.** Сравниваем One-Hot и нативные категории бустинга по MAE. В нативном варианте целочисленные коды используются как метки категорий, а незнакомые категории обрабатываются как пропуски.
- **17 сентября 2026 · test.** Считаем MAE, RMSE и R² для выбранного на июне варианта. Модель сохраняется с весами, полученными при обучении на марте.

Удаляем точные дубликаты записей и строки без конечной положительной цены. `snapshot_date` определяет выборку. Дата и `listing_id` исключены из признаков. Каждое объявление закрепляем за первым снимком, в котором встретился его listing_id. Март используем для обучения, в июне оставляем новые относительно марта ID, а в сентябре — новые относительно марта и июня. Дату и ID исключаем из признаков.

## Настройка доступа к S3

Установите Python 3.11+ и зависимости:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install jupyter ipykernel  # только если запускаете ноутбуки
```

Задайте credentials в окружении (не добавляйте реальные значения в Git):

```bash
export AWS_ACCESS_KEY_ID='…'
export AWS_SECRET_ACCESS_KEY='…'
export S3_BUCKET='mlops26-course-bucket'
export S3_KEY='prepared/listings.csv'
export S3_ENDPOINT_URL='https://storage.yandexcloud.net'
export AWS_DEFAULT_REGION='ru-central1'
```

`.env` Compose загружает автоматически. Для локального Python/ноутбука экспортируйте переменные в текущую оболочку до запуска; `.env` сам по себе Python не загружает. `.env` исключён из Git. Откройте ноутбук из корня репозитория и выполняйте ячейки сверху вниз.

## Обучение из Python

```bash
python train_pipeline.py
```

Скрипт читает CSV непосредственно из S3 и сохраняет обученный Pipeline в `models/model.pkl`. Выводит размеры выборок, метрики кандидатов на июне и метрики выбранной модели на сентябре. Ручное скачивание CSV не требуется.

## Docker Compose: обучение и API

Скопируйте `.env.example` в `.env`, заполните две S3 переменные доступа и выполните:

```bash
docker compose up --build
```

Compose сначала запускает сервис `train`. При его успешном завершении `api` стартует с тем же volume, загружает созданную модель и слушает порт 8000. Чтобы остановить и удалить контейнеры с сохранением модели, выполните `docker compose down`. Для удаления модели вместе с volume выполните:

```bash
docker compose down -v
```

Пример запроса: отправьте признаки одной или нескольких строк 
все исходные признаки, кроме target `price` и исключённых `listing_id`/`snapshot_date`, ожидаются в запросе

Сделать это можно в поднятом сваггере `GET http://localhost:8000/predict`.


{"instances":
[{"latitude":51.5111,"longitude":-0.19825,"accommodates":2,"bathrooms":1,"bedrooms":1,"beds":1,"minimum_nights":4,"neighbourhood_cleansed":"Kensington and Chelsea","property_type":"Entire rental unit","room_type":"Entire home/apt"}]
}

Ответ:
...

Число в примере иллюстративное; фактическое предсказание зависит от обученного артефакта. Проверка готовности API: `GET http://localhost:8000/health`.
