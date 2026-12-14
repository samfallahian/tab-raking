from __future__ import annotations

import pandas as pd
import pytest

from tabraking.data.metadata import DatasetMetadata, load_metadata


@pytest.fixture
def adult_metadata() -> DatasetMetadata:
    return load_metadata("metadata/adult.yaml")


@pytest.fixture
def adult_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [39, 50, 38, 53, 28, 37, 49, 52],
            "workclass": [
                "State-gov",
                "Self-emp-not-inc",
                "Private",
                "Private",
                pd.NA,
                "Private",
                "Never-worked",
                "Private",
            ],
            "fnlwgt": [77516, 83311, 215646, 234721, 338409, 284582, 160187, 209642],
            "education": [
                "Bachelors",
                "Bachelors",
                "HS-grad",
                "11th",
                "Bachelors",
                "Masters",
                "9th",
                "HS-grad",
            ],
            "education-num": [13, 13, 9, 7, 13, 14, 5, 9],
            "marital-status": [
                "Never-married",
                "Married-civ-spouse",
                "Divorced",
                "Married-civ-spouse",
                "Married-civ-spouse",
                "Married-civ-spouse",
                "Never-married",
                "Married-civ-spouse",
            ],
            "occupation": [
                "Adm-clerical",
                "Exec-managerial",
                "Handlers-cleaners",
                "Handlers-cleaners",
                pd.NA,
                "Exec-managerial",
                pd.NA,
                "Exec-managerial",
            ],
            "relationship": [
                "Not-in-family",
                "Husband",
                "Not-in-family",
                "Husband",
                "Wife",
                "Wife",
                "Own-child",
                "Husband",
            ],
            "race": ["White", "White", "White", "Black", "Black", "White", "Black", "White"],
            "sex": ["Male", "Male", "Male", "Male", "Female", "Female", "Male", "Male"],
            "capital-gain": [2174, 0, 0, 0, 0, 0, 0, 0],
            "capital-loss": [0, 0, 0, 0, 0, 0, 0, 0],
            "hours-per-week": [40, 13, 40, 40, 40, 40, 16, 45],
            "native-country": [
                "United-States",
                "United-States",
                "United-States",
                "United-States",
                "Cuba",
                "United-States",
                pd.NA,
                "United-States",
            ],
            "income": ["<=50K", "<=50K", "<=50K", "<=50K", "<=50K", ">50K", "<=50K", ">50K"],
        }
    )
