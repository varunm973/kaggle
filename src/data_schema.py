from dataclasses import dataclass
from typing import List, Tuple

import pandas as pd


@dataclass(frozen=True)
class ICUDataSchema:
    required_columns: List[str]
    target_column: str
    critical_columns: List[str]

    def missing_columns(self, df: pd.DataFrame) -> List[str]:
        expected_columns = set(self.required_columns + [self.target_column])
        return sorted([col for col in expected_columns if col not in df.columns])

    def validate_dataframe(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        missing = self.missing_columns(df)
        return len(missing) == 0, missing

    def validate_critical_dataframe(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        missing = [col for col in self.critical_columns if col not in df.columns]
        return len(missing) == 0, sorted(missing)


def default_schema() -> ICUDataSchema:
    return ICUDataSchema(
        required_columns=[
            "age",
            "gender",
            "heart_rate",
            "mean_arterial_pressure",
            "lactate",
            "creatinine",
            "sofa_score",
            "ventilation_status",
            "vasopressor",
            "icu_stay_hours",
        ],
        target_column="adverse_outcome",
        critical_columns=[
            "age",
            "heart_rate",
            "mean_arterial_pressure",
            "lactate",
            "creatinine",
            "sofa_score",
            "icu_stay_hours",
            "adverse_outcome",
        ],
    )
