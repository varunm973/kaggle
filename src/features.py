from typing import Dict, List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_feature_transformer(config: Dict) -> ColumnTransformer:
    categorical_features = config["features"]["categorical"]
    numeric_features = config["features"]["numeric"]

    categorical_pipeline = Pipeline(
        steps=[("one_hot", OneHotEncoder(handle_unknown="ignore"))]
    )

    numeric_pipeline = Pipeline(steps=[("scale", StandardScaler())])

    return ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipeline, categorical_features),
            ("numeric", numeric_pipeline, numeric_features),
        ]
    )


def build_features(df: pd.DataFrame, config: Dict) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    target_column = config["data"]["target_column"]
    feature_columns = config["features"]["categorical"] + config["features"]["numeric"]

    X = df[feature_columns].copy()
    y = df[target_column].copy()

    return X, y, feature_columns
