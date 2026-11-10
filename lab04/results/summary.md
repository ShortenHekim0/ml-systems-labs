# Lab 4 pipeline summary

## Ingestion

| item | value |
|---|---|
| row count | 48842 |
| column count | 15 |

## Validation report

| check | column | rule | violations | detail |
|---|---|---|---|---|
| schema | (all) | all 15 columns present | 0 | none |
| type | age | integer valued | 0 | dtype=int64 |
| type | fnlwgt | integer valued | 0 | dtype=int64 |
| type | education-num | integer valued | 0 | dtype=int64 |
| type | capital-gain | integer valued | 0 | dtype=int64 |
| type | capital-loss | integer valued | 0 | dtype=int64 |
| type | hours-per-week | integer valued | 0 | dtype=int64 |
| type | workclass | category | 0 | dtype=category, levels=8 |
| allowed categories | workclass | value in allowed list or '?' | 0 | none |
| type | education | category | 0 | dtype=category, levels=16 |
| allowed categories | education | value in allowed list or '?' | 0 | none |
| type | marital-status | category | 0 | dtype=category, levels=7 |
| allowed categories | marital-status | value in allowed list or '?' | 0 | none |
| type | occupation | category | 0 | dtype=category, levels=14 |
| allowed categories | occupation | value in allowed list or '?' | 0 | none |
| type | relationship | category | 0 | dtype=category, levels=6 |
| allowed categories | relationship | value in allowed list or '?' | 0 | none |
| type | race | category | 0 | dtype=category, levels=5 |
| allowed categories | race | value in allowed list or '?' | 0 | none |
| type | sex | category | 0 | dtype=category, levels=2 |
| allowed categories | sex | value in allowed list or '?' | 0 | none |
| type | native-country | category | 0 | dtype=category, levels=41 |
| type | income | category | 0 | dtype=category, levels=2 |
| allowed categories | income | value in allowed list or '?' | 0 | none |
| range | age | 17 to 90 | 0 | observed min=17, max=90 |
| range | hours-per-week | 1 to 99 | 0 | observed min=1, max=99 |
| range | capital-gain | 0 to 99999 | 0 | observed min=0, max=99999 |
| range | capital-loss | 0 to 4356 | 0 | observed min=0, max=4356 |
| duplicates | (all) | exact duplicate rows (reported, not dropped here) | 52 | kept in validation step |

## Missing values ('?' or NaN)

| column | nan_count | question_mark_count | missing_total | missing_pct |
|---|---|---|---|---|
| workclass | 2799 | 0 | 2799 | 5.731 |
| occupation | 2809 | 0 | 2809 | 5.751 |
| native-country | 857 | 0 | 857 | 1.755 |

## Split and cleaning

| part | rows | share_positive | missing_cells_imputed |
|---|---|---|---|
| train (before duplicate drop) | 34189 | 0.2393 | 4452 |
| train (after duplicate drop) | 34161 | 0.2394 | 4452 |
| test | 14653 | 0.2393 | 2013 |

Exact duplicates dropped from train: 28

| column | train_median | clip_low_p1 | clip_high_p99 |
|---|---|---|---|
| age | 37.0 | 17.0 | 74.0 |
| fnlwgt | 178282.0 | 27036.4 | 509629.0 |
| education-num | 10.0 | 3.0 | 16.0 |
| capital-gain | 0.0 | 0.0 | 15024.0 |
| capital-loss | 0.0 | 0.0 | 1980.0 |
| hours-per-week | 40.0 | 8.0 | 80.0 |

| column | train_mode |
|---|---|
| workclass | Private |
| education | HS-grad |
| marital-status | Married-civ-spouse |
| occupation | Prof-specialty |
| relationship | Husband |
| race | White |
| sex | Male |
| native-country | United-States |

## LogisticRegression with and without derived features

| features | accuracy | f1 |
|---|---|---|
| without derived features | 0.8542 | 0.661 |
| with capital_net | 0.854 | 0.6604 |
| with hours_per_age | 0.8575 | 0.6689 |
| with both | 0.8577 | 0.6694 |

## Label-quality audit

Duplicate-conflict audit (full raw data):

| item | value |
|---|---|
| rows_total | 48842 |
| rows_sharing_features_with_another_row | 111 |
| conflicting_feature_groups | 5 |
| rows_in_conflicting_groups | 10 |

Impossible-value scan (automatic part):

| check | rows_affected_all_rows | rows_affected_sample_50 |
|---|---|---|
| education and education-num do not match | 0 | 0 |
| relationship Husband but sex Female | 1 | 0 |
| relationship Wife but sex Male | 3 | 0 |
| age outside 17-90 | 0 | 0 |
| hours-per-week outside 1-99 | 0 | 0 |
| capital-gain and capital-loss both above 0 (suspicious) | 0 | 0 |
| fnlwgt not positive | 0 | 0 |

The 50 random rows for the manual check are in `results/sample_50_rows.csv`.

## Processed dataset hash

| file | rows | sha256 |
|---|---|---|
| adult_train.csv | 34161 | c991e74ae76b44db6cb1cc9b5c40fa7c6ea71e180e39d3973ff1a92e8d812731 |
| adult_test.csv | 14653 | b415bade009d21e937a4250b10ef60b6563b00bee713ab34c84801e5278a7c7b |
| combined | 48814 | 0836b965fa43a79a9738bdb912c5ed54ff3af58e4f7370801f30898b649eca3c |
