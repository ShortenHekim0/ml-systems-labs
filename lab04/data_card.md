# Data card: UCI Adult (Census Income)

## Source

The UCI Adult dataset, also called Census Income, was extracted by Barry Becker from the 1994 US Census database and donated to the UCI Machine Learning Repository in 1996 by Barry Becker and Ronny Kohavi. The prediction task is to decide whether a person earns more than 50K US dollars per year.

I loaded it through OpenML with scikit-learn: `fetch_openml(name='adult', version=2, as_frame=True)`. Date of access: November 2026.

Reference: Becker, B. and Kohavi, R. (1996). Adult. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20

## License

Creative Commons Attribution 4.0 International (CC BY 4.0), as stated on the UCI repository page of the dataset. The data can be shared and adapted for any purpose if credit is given.

## Size

- Raw: 48842 rows, 15 columns (14 features and the income label).
- Processed: 17 columns (14 features, the income label and the derived features `capital_net` and `hours_per_age`).
- Processed train: 34161 rows (28 exact duplicates were dropped from the 34189 train rows). Processed test: 14653 rows.
- Processed SHA256 (train and test combined): `0836b965fa43a79a9738bdb912c5ed54ff3af58e4f7370801f30898b649eca3c`

## Known biases

- Old data: it comes from 1994 and from the United States, so it does not describe people or wages today. The 50K threshold is not adjusted for inflation.
- Selection: only "reasonably clean" records were kept. The extraction rule needed an age above 16, a positive income, a positive weight and more than zero working hours, so people without income or work hours are missing.
- Label imbalance: about one quarter of the people (23.9 percent) have an income above 50K, in train and in test.
- Group imbalance: the majority of the rows are men, White and born in the United States. <<FILL: exact shares of sex, race and native-country from the data>> Models can be less reliable for small groups.
- Historical inequality: income differs between groups such as men and women in this data. A model trained on it can learn and repeat that pattern.
- Missing values: only workclass, occupation and native-country have missing values. They may not be missing at random, so imputing them with the most frequent value can hide this. In the raw data 5.7 percent of workclass, 5.8 percent of occupation and 1.8 percent of native-country are missing.
- Capped values: capital-gain reaches the maximum 99999, which looks like a cap and not a real amount.

## Privacy concerns

The data is public and has no names or ID numbers, but it comes from census survey records about real people. Columns such as age, sex, race, native-country, occupation, marital-status and education are quasi-identifiers: together, and with other data, they could point to a single person, especially in small groups. Race, sex and income are also sensitive information. Using a model from this data to make real decisions about people (credit, hiring) would be risky and unfair. In this course the data is only used for learning.

## Reproducibility

Run `python lab04/src/run_pipeline.py` from the repository root. The configuration is in `lab04/config.yaml`. The description of the run and the hash are in `lab04/results/run_manifest.yaml`.
