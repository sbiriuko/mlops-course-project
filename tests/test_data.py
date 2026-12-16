from train import prepare_data


def test_prepare_data(sample_data):
    X_train, X_test, y_train, y_test = prepare_data(sample_data)

    # Проверка размеров выборок
    assert X_train.shape == (3, 10)
    assert X_test.shape == (2, 10)
    assert y_train.shape == (3,)
    assert y_test.shape == (2,)

    # Проверка отсутствия колонок
    excluded_cols = ['listing_id', 'snapshot_date', 'price']

    for col in excluded_cols:
        assert col not in X_train.columns
        assert col not in X_test.columns

    # Проверка значений в таргет
    assert y_train.tolist() == [100.0, 200.0, 150.0]
    assert y_test.tolist() == [180.0, 130.0]

