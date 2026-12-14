# Evaluation

Each report includes row counts, an aggregate score, and the diagnostics below. Compare runs using the same holdout, evaluation seed, candidate size, and detection settings. Small holdouts make detector AUC and individual association estimates noisy.

| Report field | Interpretation |
| --- | --- |
| `columns` | Numeric and date fidelity uses the Kolmogorov–Smirnov statistic, with Wasserstein distance and tail diagnostics. Discrete fidelity uses total variation and also reports Jensen–Shannon distance. The fidelity score for each column weights distribution similarity at 80% and missing-rate similarity at 20%. |
| `associations` | Reports both association matrices and their mean absolute difference. Numeric pairs use absolute Pearson correlation, discrete pairs use bias-corrected Cramér's V, and mixed pairs use the correlation ratio. Retention is the mean share of real strength preserved per pair where real association exceeds 0.2. Per-pair credit is capped at its real strength. |
| `detection` | Cross-validated logistic regression and histogram gradient boosting detect whether a row is real or synthetic. AUC close to 0.5 means low distinguishability. The boosted detector can reveal interactions that the linear detector misses. |
| `utility` | Fits a predictor on synthetic rows and compares it with the same type of predictor fit on a portion of the real reference. Both are scored on the remaining real reference rows. The relative score uses balanced accuracy for classification or the reciprocal error ratio for regression RMSE. Values near 1 indicate similar performance. Review class prevalence and recall when the target is imbalanced. |
| `constraints` | Counts rows that fail schema and row-level checks. |
| `privacy` | Counts exact matches to the reference and reports the fraction of candidate rows that share their full values with another candidate row. These are screening signals with no formal privacy guarantee. |

`aggregate.overall_quality` averages the available univariate, association, linear detection, and constraint scores. Use `--detection-repeats 20` to report the mean and standard deviation of repeated linear-detector AUCs and a second aggregate based on mean AUC. The headline aggregate still uses the first draw. Association metrics use up to 20,000 rows per dataset. Detection uses equal counts from each dataset, up to the combined cap set by `--max-detection-rows`.

## Reference benchmark

The eight recipes below were run with 5,000 generated rows per dataset, seed 17 for the split, generation, and evaluation, and 20 linear detector draws. Overall quality uses the repeated mean AUC. All runs scored 1.000 on constraint validity.

| Dataset | Overall | Retention | Linear AUC (mean ± SD) | Boosted AUC | Holdout rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adult | 0.9915 | 97.2% | 0.501 ± 0.006 | 0.553 | 3,256 |
| Bank Marketing | 0.9860 | 87.2% | 0.501 ± 0.010 | 0.566 | 1,116 |
| California Housing | 0.9775 | 87.1% | 0.485 ± 0.010 | 0.691 | 2,064 |
| Claims | 0.9597 | 76.8% | 0.494 ± 0.036 | 0.511 | 279 |
| Credit Card Fraud | 0.9897 | 42.3% | 0.503 ± 0.005 | 0.980 | 28,480 |
| Heart Disease | 0.9386 | 62.4% | 0.533 ± 0.064 | 0.579 | 45 |
| MAGIC Gamma | 0.9841 | 95.3% | 0.489 ± 0.014 | 0.589 | 1,902 |
| Online Shoppers | 0.9844 | 79.7% | 0.500 ± 0.013 | 0.556 | 1,233 |

Credit Card Fraud illustrates the value of reading retention and boosted AUC alongside the aggregate. Its association report uses 20,000 real rows and detection uses 5,000 per class. Heart Disease has a 45-row holdout, which limits the precision of its estimates.

With the specified source CSVs available, generate with any recipe under `configs/` and evaluate with `--detection-repeats 20`. The other settings in the quick start already use these seeds.

## Python

Run from the repository root after installation.

```python
import numpy as np

from tabraking import evaluate_data, generate_raking, load_metadata
from tabraking.data.csv_loader import load_csv_dataset

metadata = load_metadata("examples/stations.metadata.yaml")
frame = load_csv_dataset("examples/stations.csv", metadata)
indices = np.random.default_rng(17).permutation(len(frame))
n_holdout = len(frame) // 5
holdout = frame.iloc[indices[:n_holdout]]
fit = frame.iloc[indices[n_holdout:]]

sample, generation = generate_raking(fit, metadata.schema, rows=500, seed=17)
report = evaluate_data(holdout, sample, metadata.schema, seed=17)
print(report.to_dict()["aggregate"])
```
