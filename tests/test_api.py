from fastapi.testclient import TestClient

import app
from train import save_model

def test_predict(trained_pipeline, tmp_path, monkeypatch):
    # Cохранение Pipeline
    model_path = tmp_path / 'model.pkl'
    save_model(trained_pipeline, model_path)

    # Подмена пути к модели
    monkeypatch.setattr(app, 'MODEL_PATH', model_path)

    # Подготовка данных
    data = {
        'latitude': 51.51,
        'longitude': -0.12,
        'accommodates': 2,
        'bathrooms': 1.0,
        'bedrooms': 1.0,
        'beds': 1.0,
        'minimum_nights': 1.0,
        'neighbourhood_cleansed': 'Croydon',
        'property_type': 'Entire rental unit',
        'room_type': 'Entire home/apt'
    }

    # Отправление запроса к API
    with TestClient(app.app) as client:
        response = client.post('/predict', json=data)

    # Проверка ответа
    assert response.status_code == 200
    assert 'price' in response.json()
    assert isinstance(response.json()['price'], float)
