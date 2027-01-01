"""Configuration shared by the reproducible tabular benchmarks."""

from pathlib import Path

BENCHMARK = Path(__file__).resolve().parent
ROOT = BENCHMARK.parents[1]
RESULTS = BENCHMARK / "results"

NAMES = {
    "adult": "Adult",
    "bank_marketing": "Bank Marketing",
    "california_housing": "California Housing",
    "creditcard_fraud": "Credit Card Fraud",
    "heart_disease": "Heart Disease",
    "magic_gamma": "MAGIC Gamma",
    "online_shoppers": "Online Shoppers",
}
STUDY = [k for k in NAMES if k != "heart_disease"]
