# mlops-course-project
Индивидуальный проект по курсу ML/DL Ops.

ДЗ1. ML-пайплайн и Docker
- Подготовка репозитория
- Обучение модели
- Воспроизводимость: sklearn Pipeline
- Docker Batch
- Docker API и Docker Compose

## Настройка окружения

Версия Python 3.13.3

Для установки зависимостей нужно создать и активировать виртуальное окружение, затем выполнить команду:
```
pip install -r requirements.txt
```

## Источник данных

В данном проекте используется датасет, размещенный в Yandex Cloud.

Параметры подключения:
- Регион: "ru-central1"
- Endpoint url: "https://storage.yandexcloud.net"
- Bucket: "mlops26-course-bucket"
- Object key: "prepared/train.csv"

Данные загружаются из S3 с помощью библиотеки 'boto3'.
При возникновении ошибок предусмотрена возможность чтения локальной копии 'data/train.csv'

## Настройка подключения к S3:

Для подключения к S3 нужно создать файл .env и указать ключи доступа:
```
SECRET_ACCESS_KEY=...
ACCESS_KEY_ID=...
```

## Работа с Jupyter Notebook

Для работы с Jupyter Notebook используется Visual Studio Code c расширениями Python и Jupyter.

Перед запуском ноутбука необходимо выбрать ядро из созданного виртуального окружения.

## ML-задача

Предсказание стоимости аренды жилья (задача регрессии).

Целевая переменная - 'price'.

Для решения задачи используется модель RandomForestRegressor.