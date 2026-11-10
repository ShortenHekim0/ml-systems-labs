import json
import platform
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.model_selection import train_test_split

import pipeline_lib as pl
from pipeline_lib import RESULTS, ROOT, log, md_table


def main():
    cfg = pl.load_config()
    pl.setup_logging()
    pl.set_seeds(cfg["seed"])
    target = cfg["target"]
    token = cfg["cleaning"]["missing_token"]
    num_cols = cfg["schema"]["integer_columns"]
    cat_cols = [c for c in cfg["schema"]["category_columns"] if c != target]
    feature_cols = num_cols + cat_cols
    summary = []

    # ---- 2. ingestion
    raw = pl.ingest(cfg)
    df = pl.standardize(raw, target)
    rows_before = len(df)
    summary.append("## Ingestion\n\n" + md_table(pd.DataFrame(
        [dict(item="row count", value=raw.shape[0]), dict(item="column count", value=raw.shape[1])])))

    # ---- 3. validation (nothing is dropped)
    validation, missing = pl.validate(df, cfg)
    validation.to_csv(RESULTS / "validation_report.csv", index=False)
    missing.to_csv(RESULTS / "missing_report.csv", index=False)
    if len(df) != rows_before:
        raise RuntimeError("Validation must not drop rows")
    n_viol = int(validation["violations"].sum() - validation.loc[validation["check"] == "duplicates", "violations"].sum())
    log.info("VALIDATION: %d checks run, %d violations (excluding duplicates), 0 rows dropped",
             len(validation), n_viol)
    summary.append("## Validation report\n\n" + md_table(validation))
    summary.append("## Missing values ('?' or NaN)\n\n" + md_table(missing[missing["missing_total"] > 0]))

    # ---- 4. split first, then clean
    train_raw, test_raw = train_test_split(
        df, test_size=cfg["split"]["test_size"], stratify=df[target], random_state=cfg["seed"])
    log.info("SPLIT: train=%d test=%d (stratified on %s, before cleaning)", len(train_raw), len(test_raw), target)

    cleaner = pl.TabularCleaner(
        numeric_cols=num_cols, categorical_cols=cat_cols,
        lower_pct=cfg["cleaning"]["clip_lower_percentile"],
        upper_pct=cfg["cleaning"]["clip_upper_percentile"], missing_token=token)
    cleaner.fit(train_raw[feature_cols])  # train only
    joblib.dump(cleaner, RESULTS / "preprocessor.joblib")
    reloaded = joblib.load(RESULTS / "preprocessor.joblib")

    train_clean = cleaner.transform(train_raw[feature_cols])
    test_clean = cleaner.transform(test_raw[feature_cols])
    if not reloaded.transform(test_raw[feature_cols]).equals(test_clean):
        raise RuntimeError("Saved preprocessor does not reproduce the transform")
    train_clean[target] = train_raw[target].astype(object)
    test_clean[target] = test_raw[target].astype(object)

    n_train_before = len(train_clean)
    train_clean = train_clean.drop_duplicates(keep="first").reset_index(drop=True)
    dup_removed = n_train_before - len(train_clean)
    test_clean = test_clean.reset_index(drop=True)
    if len(test_clean) != len(test_raw):
        raise RuntimeError("Test set must stay untouched")
    log.info("CLEANING: exact duplicates dropped from train only = %d, test rows untouched = %d",
             dup_removed, len(test_clean))

    miss_train = int(sum(pl.missing_mask(train_raw[c], token).sum() for c in cat_cols + num_cols))
    miss_test = int(sum(pl.missing_mask(test_raw[c], token).sum() for c in cat_cols + num_cols))
    bounds = pd.DataFrame({
        "column": num_cols,
        "train_median": [cleaner.medians_[c] for c in num_cols],
        "clip_low_p1": [cleaner.lower_[c] for c in num_cols],
        "clip_high_p99": [cleaner.upper_[c] for c in num_cols],
    })
    modes = pd.DataFrame({"column": cat_cols, "train_mode": [cleaner.modes_[c] for c in cat_cols]})
    bounds.to_csv(RESULTS / "clip_bounds.csv", index=False)
    pos = cfg["positive_label"]
    split_tbl = pd.DataFrame([
        dict(part="train (before duplicate drop)", rows=n_train_before,
             share_positive=round(float((train_raw[target] == pos).mean()), 4), missing_cells_imputed=miss_train),
        dict(part="train (after duplicate drop)", rows=len(train_clean),
             share_positive=round(float((train_clean[target] == pos).mean()), 4), missing_cells_imputed=miss_train),
        dict(part="test", rows=len(test_clean),
             share_positive=round(float((test_clean[target] == pos).mean()), 4), missing_cells_imputed=miss_test),
    ])
    summary.append("## Split and cleaning\n\n" + md_table(split_tbl)
                   + f"\n\nExact duplicates dropped from train: {dup_removed}\n\n"
                   + md_table(bounds.round(3)) + "\n\n" + md_table(modes))

    # ---- 5. derived features and baseline
    train_final = pl.derive_features(train_clean)
    test_final = pl.derive_features(test_clean)
    comparison = pl.evaluate_feature_sets(train_final, test_final, cfg, num_cols, cat_cols)
    comparison.to_csv(RESULTS / "feature_comparison.csv", index=False)
    for r in comparison.itertuples(index=False):
        log.info("BASELINE: %s -> accuracy=%.4f f1=%.4f", r.features, r.accuracy, r.f1)
    summary.append("## LogisticRegression with and without derived features\n\n" + md_table(comparison))

    # ---- 6. label quality
    n = cfg["audit"]["sample_size"]
    sample = df.sample(n=n, random_state=cfg["seed"])
    sample.to_csv(RESULTS / "sample_50_rows.csv", index=True)
    scan_all = pl.impossible_value_scan(df, cfg)
    scan_sample = pl.impossible_value_scan(sample, cfg)
    scan = scan_all.merge(scan_sample, on="check", suffixes=("_all_rows", "_sample_50"))
    scan.to_csv(RESULTS / "impossible_values_scan.csv", index=False)
    conflict_summary, conflict_rows = pl.duplicate_conflict_audit(df, feature_cols, target)
    conflict_rows.head(100).to_csv(RESULTS / "duplicate_conflicts_sample.csv", index=True)
    pd.Series(conflict_summary).to_csv(RESULTS / "duplicate_conflict_audit.csv", header=["value"])
    log.info("LABEL AUDIT: %s", conflict_summary)
    summary.append("## Label-quality audit\n\nDuplicate-conflict audit (full raw data):\n\n"
                   + md_table(pd.DataFrame({"item": list(conflict_summary), "value": list(conflict_summary.values())}))
                   + "\n\nImpossible-value scan (automatic part):\n\n" + md_table(scan)
                   + "\n\nThe 50 random rows for the manual check are in `results/sample_50_rows.csv`.")

    # ---- 7. processed dataset hash and manifest
    out_dir = ROOT / cfg["paths"]["processed_dir"]
    train_path, test_path = out_dir / "adult_train.csv", out_dir / "adult_test.csv"
    pl.write_processed_csv(train_final, train_path)
    pl.write_processed_csv(test_final, test_path)
    h_train, h_test = pl.sha256_file(train_path), pl.sha256_file(test_path)
    import hashlib
    h_all = hashlib.sha256((h_train + h_test).encode("utf-8")).hexdigest()
    log.info("PROCESSED SHA256 (train+test combined): %s", h_all)

    manifest = {
        "config": cfg,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "PyYAML": yaml.__version__,
        },
        "ingestion": {"rows": int(raw.shape[0]), "columns": int(raw.shape[1])},
        "processed_dataset": {
            "train_file": "data/processed/adult_train.csv", "train_rows": int(len(train_final)),
            "train_sha256": h_train,
            "test_file": "data/processed/adult_test.csv", "test_rows": int(len(test_final)),
            "test_sha256": h_test,
            "columns": list(train_final.columns),
            "combined_sha256": h_all,
        },
    }
    with open(RESULTS / "run_manifest.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(json.loads(json.dumps(manifest, default=lambda o: o.item() if hasattr(o, "item") else str(o))),
                       f, sort_keys=False)
    summary.append("## Processed dataset hash\n\n" + md_table(pd.DataFrame([
        dict(file="adult_train.csv", rows=len(train_final), sha256=h_train),
        dict(file="adult_test.csv", rows=len(test_final), sha256=h_test),
        dict(file="combined", rows=len(train_final) + len(test_final), sha256=h_all)])))

    (RESULTS / "summary.md").write_text("# Lab 4 pipeline summary\n\n" + "\n\n".join(summary) + "\n", encoding="utf-8")
    log.info("DONE. Results are in lab04/results (see summary.md and run_manifest.yaml)")


if __name__ == "__main__":
    sys.exit(main())
