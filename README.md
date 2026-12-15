# mlops-course-project
Индивидуальный проект по курсу ML/DL Ops.

ДЗ1. ML-пайплайн и Docker
- Подготовка репозитория
- Обучение модели
- Воспроизводимость: sklearn Pipeline
- Docker Batch
- Docker API и Docker Compose

## Cтруктура репозитория

- '01_training.ipynb' - обучение модели и оценка ее качества
- '02_pipeline.ipynb' - cоздание, обучение, сохранение и загрузка Pipeline
- 'train.py' - скрипт для автоматизированного обучения модели
- 'app.py' - FastAPI-приложение для получения предсказаний модели
- 'Dockerfile' - инструкция для сборки Docker-образа
- 'Dockerfile.api' - инструкция для сборки Docker-образа API
- 'compose.yaml' - конфигурация сервисов Docker Compose
- 'requirements.txt' - зависимости проекта

## Настройка окружения

Версия Python 3.13.3

Для установки зависимостей нужно создать и активировать виртуальное окружение, затем выполнить команду:
```bash
pip install -r requirements.txt
```

## Источник данных

В данном проекте используется датасет Inside Airbnb London, размещенный в Yandex Cloud.

Параметры подключения:
- Регион: "ru-central1"
- Endpoint URL: "https://storage.yandexcloud.net"
- Bucket: "mlops26-course-bucket"
- Object key: "prepared/listings.csv"

Данные загружаются из S3 с помощью библиотеки 'boto3'.
При возникновении ошибок предусмотрена возможность чтения локальной копии 'data/listings.csv' при наличии таковой.

## Настройка подключения к S3

Для подключения к S3 нужно создать файл .env и указать cледующие переменные окружения:

```dotenv
ACCESS_KEY_ID=...
SECRET_ACCESS_KEY=...
S3_REGION="ru-central1"
S3_ENDPOINT_URL="https://storage.yandexcloud.net"
S3_BUCKET="mlops26-course-bucket"
S3_KEY="prepared/listings.csv"
```

Файл `.env` добавлен в `.gitignore` и не хранится в Git-репозитории.

При запуске Docker-контейнера параметры подключения к S3 передаются через 'env_file' в 'compose.yaml'

## Работа с Jupyter Notebook

Для работы с Jupyter Notebook используется Visual Studio Code c расширениями Python и Jupyter.

Перед запуском ноутбука необходимо выбрать ядро из созданного виртуального окружения.

## ML-задача

Предсказание стоимости аренды жилья (задача регрессии).

Целевая переменная - 'price'.

Для решения задачи используется модель RandomForestRegressor.

Данные разделены на выборки по датам:

- Обучающая (train) - 21 марта 2026 года.
- Валидационная (validation) - 19 июня 2026 года.
- Тестовая (test) - 17 сентября 2026 года.

В ноутбуке '01_training.ipynb' реализованы загрузка данных, анализ данных, предобработка признаков, обучение модели, подбор гиперпараметров и оценка качества модели.

## Pipeline

В ноутбуке '02_pipeline.ipynb' объединены предобработка признаков и модель в единый sklearn Pipeline c использованием ColumnTransformer.

Обученный Pipeline сохраняется с помощью pickle в 'artifacts/model.pkl'. Файл 'model.pkl' создается при запуске ноутбука и не хранится в Git-репозитории.

После загрузки сохраненного Pipeline, повторное обучение не требуется.

## Docker Batch

Реализован скрипт 'train.py' для автоматизации обучения. Скрипт выполняет следующие действия:
- загрузка данных из S3;
- удаление полных дубликатов;
- разделение данных на обучающую и тестовую выборки;
- предобработка признаков и обучение Pipeline;
- расчет метрик MSE, RMSE, R2 на тестовой выборке;
- сохранение обученного Pipeline в 'model.pkl';
- cохранение метрик в 'metrics.json'.

Для сборки Docker-образа и запуска обучения нужно выполнить команду в терминале:
```bash
docker compose up --build
```

Cервис train выполняет обучение модели и при успешном выполнении завершается с кодом 0.

Результаты обучения сохраняются в директории '/artifacts', подключенной к именованному volume 'model-data'.

## Docker API и Docker Compose

В файле 'app.py' реализовано FastAPI-приложение для получения предсказаний обученной модели.

Для сборки Docker-образа используется отдельный 'Dockerfile.api'.

В файле 'compose.yaml' определены два сервиса:
- 'train' - загрузка данных из S3, обучение, сохранение Pipeline
- 'api' - загрузка сохраненного Pipeline и получение предсказаний без повторного обучения.

Оба из перечисленных сервисов используют именованный volume 'model-data'. Сервис 'api' использует volume только в режиме чтения.

Сервис 'api' запускается только после успешного завершения 'train'.

При запуске API сохраненный Pipeline загружается из '/artifacts/model.pkl'

### Запуск

Для сборки Docker-образов и запуска обоих сервисов нужно выполнить следующую команду:
```bash
docker compose up --build
```

После завершения обучения сервис 'train' останавливается с кодом 0, а сервис 'api' продолжает работу и принимает запросы.

### Эндпоинты

- 'GET /health' - проверка состояния API
- 'POST /predict' - получение предсказания стоимости жилья

Проверка состояния API

```bash
curl http://localhost:8000/health
```

В ответе

```json
{"status":"ok","model_loaded":true}
```

### Пример запроса для получения предсказания

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "latitude": 51.5532342602,
    "longitude": -0.1408877224,
    "accommodates": 3,
    "bathrooms": 1.0,
    "bedrooms": 2.0,
    "beds": 2.0,
    "minimum_nights": 2.0,
    "neighbourhood_cleansed": "Camden",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
  }'
```

В ответе

```json
{"price":154.45015490749233}
```

Документация Swagger UI доступна по адресу: http://localhost:8000/docs

### Остановка

Для остановки сервисов нужно нажать 'Сtrl+C' и затем выполнить команду

```bash
docker compose down
```

При остановке и удалении контейнеров именованный volume 'model-data' сохраняется.