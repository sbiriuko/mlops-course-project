import numpy as np
import pickle

from train import prepare_data, save_model


def test_pipeline(trained_pipeline, sample_data):
    _, X_test, _, _ = prepare_data(sample_data)

    # Преобразование тестовой выборки
    X_test_transformed = trained_pipeline.named_steps['preprocessor'].transform(X_test)

    # Проверка размеров после преобразования
    assert X_test_transformed.shape == (2, 13)

    # Проверка отсутствия пропусков 
    assert not np.isnan(X_test_transformed).any()

    # Получение предсказаний
    y_preds = trained_pipeline.predict(X_test)

    # Проверка количества полученных предсказаний
    assert len(y_preds) == len(X_test)


def test_save_load_model(trained_pipeline, sample_data, tmp_path):
    _, X_test, _, _ = prepare_data(sample_data)

    # Получение предсказаний перед сохранением модели
    y_preds = trained_pipeline.predict(X_test)

    # Cохранение Pipeline
    model_path = tmp_path / 'model.pkl'
    save_model(trained_pipeline, model_path)

    # Проверка наличия файла
    assert model_path.exists()

    # Загрузка Pipeline
    with model_path.open('rb') as file:
        loaded_pipeline = pickle.load(file)

    # Получение предсказаний после загрузки модели
    y_preds_loaded = loaded_pipeline.predict(X_test)

    # Проверка совпадений предсказаний
    assert np.allclose(y_preds, y_preds_loaded)
