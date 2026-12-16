import pandas as pd
import numpy as np
import pytest

from train import prepare_data, make_pipeline


@pytest.fixture
def sample_data():
    df = pd.DataFrame({
        'listing_id': [1, 2, 3, 4, 5, 6],
        'snapshot_date': ['2026-03-21', '2026-03-21', '2026-03-21', '2026-06-19', '2026-09-17', '2026-09-17'],
        'latitude': [51.51, 51.52, 51.53, 51.54, 51.55, 51.56],
        'longitude': [-0.12, -0.13, -0.14, -0.15, -0.16, -0.17],
        'accommodates': [2, 4, 3, 2, 4, 2],
        'bathrooms': [1.0, 2.0, np.nan, 1.0, 2.0, np.nan],
        'bedrooms': [1.0, 2.0, 1.0, 1.0, 2.0, 1.0],
        'beds': [1.0, 3.0, 2.0, 1.0, 2.0, 1.0],
        'minimum_nights': [1.0, 2.0, 3.0, 1.0, 2.0, 1.0],
        'neighbourhood_cleansed': ['Croydon', 'Croydon', 'Haringey', 'Haringey', 'Kingston upon Thames', 'Newham'],
        'property_type': ['Entire rental unit', 'Entire home'] * 3,
        'room_type': ['Entire home/apt', 'Private room'] * 3,
        'price': [100.0, 200.0, 150.0, 120.0, 180.0, 130.0]
    })

    # Добавление одного полного дубликата
    df = pd.concat([df, df.loc[[0]]], ignore_index=True)

    return df


@pytest.fixture
def trained_pipeline(sample_data):
    X_train, _, y_train, _ = prepare_data(sample_data)

    params = {
        'n_estimators': 5,
        'max_depth': 3,
        'random_state': 42
    }

    pipeline = make_pipeline(X_train, params)
    pipeline.fit(X_train, y_train)

    return pipeline