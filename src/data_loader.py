# import re

# import pandas as pd
# from sklearn.model_selection import train_test_split


# def load_and_split_data(config: dict):
#     cfg = config["data"]
#     df = pd.read_csv(cfg["path"])

#     df = df.drop(columns=cfg.get("drop_cols", []), errors="ignore")
#     df = df.dropna(subset=[cfg["target_col"]])

#     X = df.drop(columns=[cfg["target_col"]])
#     y = df[cfg["target_col"]]

#     return train_test_split(
#         X, y, test_size=cfg["test_size"], random_state=cfg["random_state"]
#     )


import pandas as pd
from sklearn.model_selection import train_test_split


def load_and_split_data(config: dict):
    cfg = config["data"]
    df = pd.read_csv(cfg["path"])

    df = df.drop(columns=cfg.get("drop_cols", []), errors="ignore")
    df = df.dropna(subset=[cfg["target_col"]])

    x = df.drop(columns=[cfg["target_col"]])
    y = df[cfg["target_col"]]
    print(config)
    return train_test_split(
        x, y, test_size=cfg["test_size"], random_state=cfg["random_state"]
    )
