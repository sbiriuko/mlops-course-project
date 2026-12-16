import argparse
import json
import os
from pathlib import Path
import pickle

import boto3
import pandas as pd
from botocore.config import Config
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, root_mean_squared_error, r2_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


def read_s3_csv():
    required = [
        "SECRET_ACCESS_KEY",
        "ACCESS_KEY_ID",
        "S3_REGION",
        "S3_ENDPOINT_URL",
        "S3_BUCKET",
        "S3_KEY"
    ]
    missing = [key for key in required if not os.getenv(key) or os.environ[key] == "REPLACE_ME"]
    if missing:
        raise ValueError("Заполните .env: " + ", ".join(missing))
    client = boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
        aws_access_key_id=os.environ["ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["SECRET_ACCESS_KEY"],
        region_name=os.environ["S3_REGION"],
        config=Config(connect_timeout=10, read_timeout=30, retries={"max_attempts": 2})
    )
    response = client.get_object(Bucket=os.environ["S3_BUCKET"], Key=os.environ["S3_KEY"])
    with response["Body"] as body:
        return pd.read_csv(body)


def prepare_data(df):
    # Удаление полных дубликатов
    df = df.drop_duplicates().reset_index(drop=True)

    # Разделение данных на train/test
    train = df[df['snapshot_date'] == '2026-03-21']
    test = df[df['snapshot_date'] == '2026-09-17']

    # Выделение признаков для обучения и целевых переменных
    X_train = train.drop(columns=['listing_id', 'snapshot_date', 'price'])
    y_train = train['price']
    X_test = test.drop(columns=['listing_id', 'snapshot_date', 'price'])
    y_test = test['price']

    return X_train, X_test, y_train, y_test


def make_pipeline(X_train, params):
    # Определение числовых и категориальных признаков
    num_cols = X_train.select_dtypes(include='number').columns.to_list()
    cat_cols = X_train.select_dtypes(exclude='number').columns.to_list()

    # Предобработка признаков
    preprocessor = ColumnTransformer([
        ('num', SimpleImputer(strategy='median'), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ], remainder='drop')

    # Инициализация модели
    model = RandomForestRegressor(**params)

    # Создание Pipeline
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
    ]) 

    return pipeline


def save_model(pipeline, model_path):
    with model_path.open('wb') as file:
        pickle.dump(pipeline, file)    


def main():
    parser = argparse.ArgumentParser(description="Скачать CSV из S3 и обучить простой Pipeline")
    parser.add_argument("--output-dir", default="/artifacts")
    args = parser.parse_args()

    # Загрузка данных
    df = read_s3_csv()

    # Подготовка данных
    X_train, X_test, y_train, y_test = prepare_data(df)

    # Гиперпараметры модели
    params = {
        'n_estimators': 200,
        'max_depth': 20,
        'min_samples_leaf': 1,
        'min_samples_split': 2,
        'random_state': 42,
        'n_jobs': -1
    }

    # Создание Pipeline
    pipeline = make_pipeline(X_train, params)
    
    # Обучение Pipeline
    pipeline.fit(X_train, y_train)

    # Получение предсказаний на тестовой выборке
    y_preds = pipeline.predict(X_test)

    # Расчет метрик MSE, RMSE, R2
    mse_test = mean_squared_error(y_test, y_preds)
    rmse_test = root_mean_squared_error(y_test, y_preds)
    r2_test = r2_score(y_test, y_preds)

    # Cоздание директории artifacts
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    # Cохранение обученного Pipeline
    save_model(pipeline, output / 'model.pkl')

    # Cохранение метрик
    report = {
        "mse": float(mse_test),
        "rmse": float(rmse_test),
        "r2": float(r2_test),
        "train_rows": len(X_train),
        "test_rows": len(X_test)
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    print(f"Модель сохранена: {output / 'model.pkl'}")


if __name__ == "__main__":
    main()