# from sklearn import pipeline
# from sklearn.compose import ColumnTransformer
# from sklearn.impute import SimpleImputer
# from sklearn.pipeline import Pipeline
# from sklearn.preprocessing import OneHotEncoder, StandardScaler


# def build_preprocessor(
#     num_cols: list[str], cat_cols: list[str], scale_num: bool = False
# ) -> ColumnTransformer:
#     num_steps = [("imputer", SimpleImputer(strategy="mean"))]
#     if scale_num:
#         num_steps.append(("scaler", StandardScaler()))

#     cat_steps = [
#         ("imputer", SimpleImputer(strategy="most_frequent")),
#         ("onehot", OneHotEncoder(handle_unknown="ignore")),
#     ]

#     return ColumnTransformer(
#         transformers=[
#             ("num", Pipeline(num_steps), num_cols),
#             ("cat", Pipeline(cat_steps), cat_cols),
#         ]
#     )

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(
    num_cols: list[str], cat_cols: list[str], scale_num: bool = False
):
    num_steps = [("imputer", SimpleImputer(strategy="mean"))]
    if scale_num:
        num_steps.append(("Scaler", StandardScaler()))

    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("cat", Pipeline(cat_steps), cat_cols),
        ]
    )
