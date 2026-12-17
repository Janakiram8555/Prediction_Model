import mlflow.sklearn
import pandas as pd


class ModelPredictor:
    def __init__(self, config: dict):
        model_name = config["mlflow"]["registered_model_name"]
        self.model = mlflow.sklearn.load_model(f"models:/{model_name}@Champion")
        self.required_cols = (
            config["data"]["numerical_cols"] + config["data"]["categorical_cols"]
        )

    def predict(self, input_data: pd.DataFrame) -> list[float]:
        missing = [c for c in self.required_cols if c not in input_data.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")

        preds = self.model.predict(input_data[self.required_cols])
        return [float(val) for val in preds]
