import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from src.data_loader import load_and_split_data
from src.features import build_preprocessor


def _sample_df(rows: int = 12) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customerID": [f"CUST-{i}" for i in range(rows)],
            "TotalCharges": [str(100.0 * i) for i in range(rows)],
            "SeniorCitizen": [i % 2 for i in range(rows)],
            "tenure": [float(i + 1) for i in range(rows)],
            "Contract": (["Month-to-month", "One year", "Two year"] * 4)[:rows],
            "InternetService": (["DSL", "Fiber optic", "No"] * 4)[:rows],
            "MonthlyCharges": [50.0 + i * 2.5 for i in range(rows)],
        }
    )


def test_data_loader(tmp_path):
    df = _sample_df(12)
    df.loc[0, "MonthlyCharges"] = np.nan
    csv_path = tmp_path / "test.csv"
    df.to_csv(csv_path, index=False)

    config = {
        "data": {
            "path": str(csv_path),
            "target_col": "MonthlyCharges",
            "drop_cols": ["customerID", "TotalCharges"],
            "test_size": 0.25,
            "random_state": 42,
        }
    }

    X_train, X_test, y_train, y_test = load_and_split_data(config)
    assert "customerID" not in X_train.columns
    assert len(X_train) + len(X_test) == 11


def test_pipeline_handles_nans_and_unseen():
    train_df = _sample_df(10)
    train_df.loc[0, "tenure"] = np.nan

    test_df = _sample_df(3)
    test_df.loc[0, "Contract"] = "Five year"  # unseen category

    pipe = Pipeline(
        [
            (
                "prep",
                build_preprocessor(
                    ["SeniorCitizen", "tenure"], ["Contract", "InternetService"], True
                ),
            ),
            ("model", LinearRegression()),
        ]
    )

    pipe.fit(train_df, train_df["MonthlyCharges"])
    preds = pipe.predict(test_df)

    assert len(preds) == 3
    assert not np.isnan(preds).any()
