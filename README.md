# Insurance Risk Analytics

Analyze insurance premiums and claims, compare claim occurrence across provinces, and evaluate a claim-amount model against a training-mean baseline on later months.

The original [EDA notebook](notebooks/01_eda.ipynb) reports a **104.84% loss ratio** after excluding 552 of 1,000,098 records for missingness. That figure comes from the saved notebook. The pipeline below reports its own data quality checks and evaluation metrics.

## Run

Use Python 3.11 or newer. Place your copy of the pipe-delimited dataset at `data/MachineLearningRating_v3.txt`. The dataset is excluded from version control.

```sh
python -m pip install -r requirements.txt
python -m src --data data/MachineLearningRating_v3.txt --output reports/analysis.json
python -m unittest discover -s tests
```

The report contains portfolio totals and loss ratios, an exploratory policy-level chi-square test, and out-of-time model metrics. Tests use synthetic records. See the [hypothesis testing](notebooks/02_hypothesis_testing.ipynb) and [modeling](notebooks/03_modeling.ipynb) notebooks for interactive runs.
