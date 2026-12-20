from io import BytesIO
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from train_pipeline import prepare_data, read_s3_csv, split_snapshot_rows


def test_read_s3_csv():
    body = BytesIO(b"listing_id,price\n1,120\n")
    with patch("train_pipeline.boto3.client") as client:
        client.return_value.get_object.return_value = {"Body": body}
        frame = read_s3_csv("bucket", "data.csv")
        client.return_value.get_object.assert_called_once_with(Bucket="bucket", Key="data.csv")
    assert frame.to_dict("records") == [{"listing_id": 1, "price": 120}]


def test_prepare_data():
    frame = pd.DataFrame({
        "listing_id": [1, 2, 3, 4, 5],
        "snapshot_date": ["2026-03-01"] * 5,
        "beds": [1, 2, 3, 4, 5],
        "price": [0, 120, -1, np.nan, np.inf],
    })
    X, y = prepare_data(frame)

    assert X.to_dict("records") == [{"beds": 2}]
    assert y.tolist() == [120]
    assert X.index.equals(y.index)


def test_first_snapshot_per_listing():
    frame = pd.DataFrame({
        "snapshot_date": ["2026-09-01"] * 4 + ["2026-03-01"] * 3 + ["2026-06-01"] * 3,
        "listing_id": [1, 3, 5, 6, 1, 2, 2, 1, 3, 4],
        "price": [100] * 10,
    })
    splits = split_snapshot_rows(frame)

    assert sorted(splits["train"].listing_id) == [1, 2]
    assert sorted(splits["validation"].listing_id) == [3, 4]
    assert sorted(splits["test"].listing_id) == [5, 6]


def test_missing_listing_id():
    frame = pd.DataFrame({"listing_id": [np.nan], "snapshot_date": ["2026-03-01"], "price": [100]})
    with pytest.raises(ValueError, match="Missing listing_id"):
        split_snapshot_rows(frame)
