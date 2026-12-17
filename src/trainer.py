import mlflow
import mlflow.sklearn
import numpy as np
import xgboost as xgb
import yaml
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from src.data_loader import load_and_split_data
from src.features import build_preprocessor


class ModelTrainer:
    def __init__(self, config: dict):
        self.data_cfg = config["data"]
        self.mlflow_cfg = config["mlflow"]
        self.model_cfg = config.get("models", {})
        mlflow.set_experiment(self.mlflow_cfg["experiment_name"])
        self.client = MlflowClient()

    def _build_pipelines(self) -> dict[str, Pipeline]:
        num_cols = self.data_cfg["numerical_cols"]
        cat_cols = self.data_cfg["categorical_cols"]

        scaled = build_preprocessor(num_cols, cat_cols, scale_num=True)
        unscaled = build_preprocessor(num_cols, cat_cols, scale_num=False)

        return {
            "linear_regression": Pipeline(
                [("prep", scaled), ("model", LinearRegression())]
            ),
            "svr": Pipeline(
                [("prep", scaled), ("model", SVR(**self.model_cfg.get("svr", {})))]
            ),
            "decision_tree": Pipeline(
                [
                    ("prep", unscaled),
                    (
                        "model",
                        DecisionTreeRegressor(
                            **self.model_cfg.get("decision_tree", {})
                        ),
                    ),
                ]
            ),
            "random_forest": Pipeline(
                [
                    ("prep", unscaled),
                    (
                        "model",
                        RandomForestRegressor(
                            **self.model_cfg.get("random_forest", {})
                        ),
                    ),
                ]
            ),
            "xgboost": Pipeline(
                [
                    ("prep", unscaled),
                    ("model", xgb.XGBRegressor(**self.model_cfg.get("xgboost", {}))),
                ]
            ),
        }

    def train_and_evaluate(self, X_train, X_test, y_train, y_test) -> str:
        best_r2 = -float("inf")
        best_run_id = ""

        for name, pipeline in self._build_pipelines().items():
            with mlflow.start_run(run_name=name) as run:
                pipeline.fit(X_train, y_train)
                preds = pipeline.predict(X_test)

                metrics = {
                    "r2": r2_score(y_test, preds),
                    "mae": mean_absolute_error(y_test, preds),
                    "rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
                }

                mlflow.log_params(pipeline.named_steps["model"].get_params())
                mlflow.log_metrics(metrics)
                mlflow.sklearn.log_model(
                    sk_model=pipeline,
                    artifact_path="model",
                    input_example=X_train.head(2),
                    serialization_format="cloudpickle",
                )

                print(
                    f"{name:<18} | R2: {metrics['r2']:.4f} | RMSE: {metrics['rmse']:.4f}"
                )

                if metrics["r2"] > best_r2:
                    best_r2 = metrics["r2"]
                    best_run_id = run.info.run_id

        reg_name = self.mlflow_cfg["registered_model_name"]
        mv = mlflow.register_model(f"runs:/{best_run_id}/model", reg_name)
        self.client.set_registered_model_alias(reg_name, "Champion", mv.version)

        print(f"Registered '{reg_name}' v{mv.version} as @Champion (R2: {best_r2:.4f})")
        return best_run_id


if __name__ == "__main__":
    with open("config/config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    X_train, X_test, y_train, y_test = load_and_split_data(config)
    trainer = ModelTrainer(config)
    trainer.train_and_evaluate(X_train, X_test, y_train, y_test)

# import mlflow
# import mlflow.sklearn
# import numpy as np
# import xgboost as xgb
# import yaml

# from mlflow.tracking import MlflowClient
# from sklearn.ensemble import RandomForestRegressor
# from sklearn.linear_model import LinearRegression
# from sklearn.tree import DecisionTreeRegressor
# from sklearn.svm import SVR
# from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
# from sklearn.pipeline import Pipeline

# from src.data_loader import load_and_split_data
# from src.features import build_preprocessor

# class ModelTrainer:
#     # def __init__(self,config:dict):
#     #     self.data_cfg=config["data"]
#     #     self.mlflow_cfg=config["mlflow"]
#     #     self.model_cfg=config.get("model",{})
#     #     mlflow.set_experiment(self.mlflow_cfg["expriment_name"])
#     #     self.client=MlflowClient

#     def __init__(self, config: dict):
#         self.data_cfg = config["data"]
#         self.mlflow_cfg = config["mlflow"]
#         self.model_cfg = config.get("models", {})
#         mlflow.set_experiment(self.mlflow_cfg["experiment_name"])
#         self.client = MlflowClient()

#     def build_pipeline(self):
#         num_cols=self.data_cfg["numerical_cols"]
#         cat_cols=self.data_cfg["categorical_cols"]

#         scaled=build_preprocessor(num_cols,cat_cols,scale_num=True)
#         unscaled=build_preprocessor(num_cols,cat_cols,scale_num=False)

#         return {
#             "liner_regression":Pipeline([("pred",scaled),("model",LinearRegression())]),
#             "svr": Pipeline([("prep", scaled), ("model", SVR(**self.model_cfg.get("svr", {})))]),
#             "decision_tree": Pipeline([("prep", unscaled), ("model", DecisionTreeRegressor(**self.model_cfg.get("decision_tree", {})))]),
#             "random_forest": Pipeline([("prep", unscaled), ("model", RandomForestRegressor(**self.model_cfg.get("random_forest", {})))]),
#             "xgboost": Pipeline([("prep", unscaled), ("model", xgb.XGBRegressor(**self.model_cfg.get("xgboost", {})))]),
#         }

#     def train_and_evalution(self,x_train,x_test,y_train,y_test):
#         best_r2=-float("inf")
#         best_run_id=""
#         for name,Pipeline in self.build_pipeline().items():
#             with mlflow.start_run(run_name=name)as run:

#                 mlflow.log_metrics(metrics)
#                 mlflow.sklearn.log_model(Pipeline   , name="model")

#                 Pipeline.fit(x_train,y_train)
#                 pred=Pipeline.predict(x_test)

#                 metrics={
#                     "r2":r2_score(y_test,pred),
#                     "mae":mean_absolute_error(y_test,pred),
#                     "rmse":float(np.sqrt(mean_squared_error(y_test,pred)))

#                 }
#                 print(f"{name:<18} | R2: {metrics['r2']:.4f} | RMSE: {metrics['rmse']:.4f}")

#                 if metrics["r2"] > best_r2:
#                     best_r2 = metrics["r2"]
#                     best_run_id = run.info.run_id

#             reg_name = self.mlflow_cfg["registered_model_name"]
#             mv = mlflow.register_model(f"runs:/{best_run_id}/model", reg_name)
#             self.client.set_registered_model_alias(reg_name, "Champion", mv.version)

#             print(f"Registered '{reg_name}' v{mv.version} as @Champion (R2: {best_r2:.4f})")
#         return best_run_id

# if __name__=="__main__":
#     with open("config/config.yaml", "r", encoding="utf-8") as f:
#         config = yaml.safe_load(f)
#     X_train, X_test, y_train, y_test = load_and_split_data(config)
#     trainer = ModelTrainer(config)
#     trainer.train_and_evalution(X_train, X_test, y_train, y_test)
