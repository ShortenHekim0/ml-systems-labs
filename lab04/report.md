# Lab 4: Data pipeline and quality

## 1. Goal

The goal of this lab was to build a reproducible data pipeline for the UCI Adult dataset that does not leak information from the test set. I also wanted to check the quality of the data (schema, ranges, missing values, duplicates and label noise), test two derived features with a LogisticRegression baseline, and document the result with a SHA256 hash, a configuration file and a data card.

## 2. Method

### 2.1 Problem definition

The task is to predict whether a person earns more than 50K US dollars per year. The inputs are the 14 features of the UCI Adult dataset: age, workclass, fnlwgt, education, education-num, marital-status, occupation, relationship, race, sex, capital-gain, capital-loss, hours-per-week and native-country. The output is one binary label, income above 50K or not.

I use accuracy and F1 as success metrics. Accuracy is easy to read, but only about one quarter of the people earn more than 50K, so a model that always says "no" would already look good. F1 on the positive class (income above 50K) shows whether the model really finds the high-income group. Both are measured on the test set only.

There are two constraints. First, no leakage: the data is split before any cleaning, and every statistic (medians, modes, clipping limits, scaling, one-hot categories) is fitted on the training set only. Second, the pipeline must be reproducible: one command, a fixed seed 42, a configuration file and a hash of the processed data. The data is from 1994 and the model is only used for learning in this course, not for real decisions about people.

### 2.2 Pipeline

The whole pipeline runs with one command (`python lab04/src/run_pipeline.py`) and is controlled by `config.yaml`.

1. Ingestion: `fetch_openml(name='adult', version=2, as_frame=True)`. The raw data is only read and counted.
2. Validation: schema, types, ranges, allowed categories, missing values ('?' or NaN) and exact duplicates are checked and reported. No rows are dropped.
3. Split: 70/30 stratified on income with seed 42, before any cleaning.
4. Cleaning: imputation (mode for categorical, median for numeric) and clipping to the 1st/99th percentile are fitted on the train set only. Exact duplicates are dropped from train only, the test set is untouched. The fitted transformer is saved in `results/preprocessor.joblib`.
5. Derived features: `capital_net` = capital-gain - capital-loss and `hours_per_age` = hours-per-week / (age - 16). They are computed row by row after cleaning, so they use no information from the test set.
6. Baseline: LogisticRegression (one-hot encoding and scaling are fitted inside the model pipeline on train only), accuracy and F1 on the test set.
7. Label-quality checks and SHA256 hash of the processed dataset, stored with the configuration in `results/run_manifest.yaml`.

Package versions are in `results/versions.txt`. PyYAML is not pinned in the lab manual, it is installed together with mlflow.

## 3. Results

### 3.1 Ingestion and validation

| Item | Value |
|---|---|
| Rows | 48842 |
| Columns | 15 |
| Checks run | 29 |
| Violations (schema, types, ranges, allowed categories) | 0 |
| Rows dropped during validation | 0 |

Missing values are only in three columns:

| Column | Missing | Share |
|---|---|---|
| workclass | 2799 | 5.73% |
| occupation | 2809 | 5.75% |
| native-country | 857 | 1.76% |

In the OpenML copy all of them are NaN, none is stored as the text '?'. The pipeline treats both as missing. In total 6465 cells are missing. The full raw data also contains 52 exact duplicate rows. They are reported in the validation step and not dropped there.

### 3.2 Split and cleaning

| Part | Rows |
|---|---|
| Train after split | 34189 |
| Train after dropping exact duplicates | 34161 |
| Test (untouched) | 14653 |

28 exact duplicate rows were dropped from the train set only. The share of income above 50K is 0.2393 in train, 0.2394 in train after dropping the duplicates and 0.2393 in test, so the stratified split kept the class balance. 4452 missing cells were imputed in train and 2013 in test, using only the train mode.

Imputation values and clipping limits fitted on the train set:

| Column | Train median | Clip low (1st percentile) | Clip high (99th percentile) |
|---|---|---|---|
| age | 37 | 17 | 74 |
| fnlwgt | 178282 | 27036.4 | 509629 |
| education-num | 10 | 3 | 16 |
| capital-gain | 0 | 0 | 15024 |
| capital-loss | 0 | 0 | 1980 |
| hours-per-week | 40 | 8 | 80 |

### 3.3 Derived features

LogisticRegression, test set, seed 42:

| Features | Accuracy | F1 |
|---|---|---|
| Without derived features | 0.8542 | 0.6610 |
| With capital_net | 0.8540 | 0.6604 |
| With hours_per_age | 0.8575 | 0.6689 |
| With both | 0.8577 | 0.6694 |

### 3.4 Label-quality check

Duplicate-conflict audit on the full raw data: 111 rows share all 14 feature values with another row. Of these, 5 feature groups (10 rows) have conflicting income labels. That is about 0.02 percent of all rows.

Impossible-value scan on the full raw data (`results/impossible_values_scan.csv`):

| Check | Rows affected |
|---|---|
| education and education-num do not match | 0 |
| age outside 17-90, hours-per-week outside 1-99, fnlwgt not positive | 0 |
| capital-gain and capital-loss both above 0 | 0 |
| relationship Husband but sex Female | 1 |
| relationship Wife but sex Male | 3 |

So 4 rows have a relationship that does not fit the sex. They are reported and kept, nothing was dropped silently.

Check of 50 random rows (seed 42, `results/sample_50_rows.csv`) against the data dictionary: the same rules found no impossible value in the 50 rows. Ages are between 18 and 67, hours per week between 4 and 84 and every education matches its education-num. A few rows are unusual but possible, for example one person who works only 4 hours per week and some people with missing workclass or occupation. <<CONFIRM: I looked through all 50 rows myself and this matches what I saw>>

### 3.5 Processed dataset hash

SHA256 of the processed train and test files combined:

`0836b965fa43a79a9738bdb912c5ed54ff3af58e4f7370801f30898b649eca3c`

The train file (34161 rows) has the hash `c991e74ae76b44db6cb1cc9b5c40fa7c6ea71e180e39d3973ff1a92e8d812731` and the test file (14653 rows) has the hash `b415bade009d21e937a4250b10ef60b6563b00bee713ab34c84801e5278a7c7b`. The hash is stored together with the configuration in `results/run_manifest.yaml`. <<CONFIRM: I ran the pipeline a second time and got the same hash>>

## 4. Conclusions

1. Splitting before cleaning is what keeps the test set clean. The medians, modes, clipping limits and scaling all come from the train set only. If I had computed them on all 48842 rows, information from the test set would have flowed into the model and the test scores would look better than they should.
2. The two derived features behave very differently. `capital_net` gave no gain (F1 0.6604 against 0.6610), probably because LogisticRegression is linear and `capital_net` is a linear mix of two columns it already has. `hours_per_age` is a ratio, which a linear model cannot build by itself, and it raised F1 from 0.6610 to 0.6689. The gains are small and come from one split and one seed, so I would not call them certain.
3. The Adult data passed all schema and range checks and has very little label noise (5 conflicting groups, 10 rows). The main quality problem is missing values in three categorical columns (about 6 percent in workclass and occupation, 1.8 percent in native-country), plus 52 exact duplicates and 4 rows where relationship and sex do not fit. None of these was dropped silently, they are reported. The configuration file, the fixed seed and the SHA256 hash let anybody check that the same pipeline gives the same processed data.
