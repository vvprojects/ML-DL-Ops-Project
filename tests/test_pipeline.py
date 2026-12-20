from io import BytesIO
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from train_pipeline import prepare_data, read_s3_csv, split_snapshot_rows


def test_csv_from_s3(listings):
    body = BytesIO(listings.to_csv(index=False).encode())
    with patch("train_pipeline.boto3.client") as client:
        client.return_value.get_object.return_value = {"Body": body}
        actual = read_s3_csv("example", "prepared/listings.csv")

    pd.testing.assert_frame_equal(actual, listings)
    assert body.closed


def test_coordinates(listings):
    for column, limit in [("latitude", 90), ("longitude", 180)]:
        invalid = ~listings[column].between(-limit, limit)
        ids = listings.loc[invalid, "listing_id"].tolist()
        assert not ids, f"{column} вне диапазона у listing_id {ids}"


def test_feature_schema(listings):
    X, y = prepare_data(listings)
    assert set(X.columns) == {
        "latitude", "longitude", "accommodates", "bathrooms", "bedrooms",
        "beds", "minimum_nights", "neighbourhood_cleansed", "property_type", "room_type",
    }
    pd.testing.assert_series_equal(y, listings["price"].astype(float))


def test_invalid_prices(listings):
    listings["price"] = listings["price"].astype(float)
    listings.loc[:3, "price"] = [-5, 0, np.nan, np.inf]
    X, y = prepare_data(listings)
    assert X.index.tolist() == list(listings.index[4:])
    assert X.index.equals(y.index)
    assert y.tolist() == listings["price"].iloc[4:].tolist()


def test_first_month_only(listings):
    parts = split_snapshot_rows(listings)
    expected = {"train": (3, [101, 102, 103, 104]),
                "validation": (6, [105, 106]), "test": (9, [107, 108])}
    seen = set()
    for name, (month, ids) in expected.items():
        part = parts[name]
        assert pd.to_datetime(part.snapshot_date).dt.month.eq(month).all()
        overlap = seen.intersection(part.listing_id)
        assert not overlap, f"Повторные listing_id в {name}: {overlap}"
        assert sorted(part.listing_id) == ids
        seen.update(ids)


def test_unexpected_month(listings):
    listings.loc[0, "snapshot_date"] = "2026-12-01"
    with pytest.raises(ValueError, match="Expected March"):
        split_snapshot_rows(listings)
