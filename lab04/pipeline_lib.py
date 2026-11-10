import hashlib
import logging
import random
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

LAB_DIR = Path(__file__).resolve().parents[1]
ROOT = LAB_DIR.parent
RESULTS = LAB_DIR / "results"
CONFIG_PATH = LAB_DIR / "config.yaml"

log = logging.getLogger("lab04")

EDUCATION_NUM = {
    "Preschool": 1, "1st-4th": 2, "5th-6th": 3, "7th-8th": 4, "9th": 5,
    "10th": 6, "11th": 7, "12th": 8, "HS-grad": 9, "Some-college": 10,
    "Assoc-voc": 11, "Assoc-acdm": 12, "Bachelors": 13, "Masters": 14,
    "Prof-school": 15, "Doctorate": 16,
}


# ---------------------------------------------------------------- setup
def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logging():
    RESULTS.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(RESULTS / "pipeline_log.txt", mode="w", encoding="utf-8"),
        ],
        force=True,
    )


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for row in df.astype(object).itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- step 2: ingestion
def ingest(cfg):
    """Read the raw data. Nothing is modified here."""
    ds = cfg["dataset"]
    raw = fetch_openml(name=ds["name"], version=ds["version"], as_frame=True).frame
    rows, cols = raw.shape
    log.info("INGESTION: row count = %d, column count = %d", rows, cols)
    if rows == ds["expected_rows"] and cols == ds["expected_columns"]:
        log.info("INGESTION: matches expected (%d rows, %d columns)", ds["expected_rows"], ds["expected_columns"])
    else:
        log.warning(
            "INGESTION: expected %d rows and %d columns, got %d and %d",
            ds["expected_rows"], ds["expected_columns"], rows, cols,
        )
    return raw


def standardize(raw, target):
    """Return a copy in which the label column is called `income` (raw stays untouched)."""
    df = raw.copy()
    if "class" in df.columns and target not in df.columns:
        df = df.rename(columns={"class": target})
    return df


def missing_mask(series, token):
    return series.isna() | (series.astype(object) == token)


# ---------------------------------------------------------------- step 3: validation
def validate(df, cfg):
    sch, rng, allowed = cfg["schema"], cfg["ranges"], cfg["allowed_categories"]
    token = cfg["cleaning"]["missing_token"]
    n = len(df)
    rows = []

    expected_cols = sch["integer_columns"] + sch["category_columns"]
    absent = [c for c in expected_cols if c not in df.columns]
    rows.append(dict(check="schema", column="(all)", rule="all 15 columns present",
                     violations=len(absent), detail=", ".join(absent) or "none"))

    for c in sch["integer_columns"]:
        if c not in df.columns:
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        unparsable = int(s.isna().sum() - df[c].isna().sum())
        non_integral = int(((s.dropna() % 1) != 0).sum())
        rows.append(dict(check="type", column=c, rule="integer valued",
                         violations=unparsable + non_integral, detail=f"dtype={df[c].dtype}"))

    for c in sch["category_columns"]:
        if c not in df.columns:
            continue
        s = df[c]
        ok = isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object
        rows.append(dict(check="type", column=c, rule="category", violations=0 if ok else n,
                         detail=f"dtype={s.dtype}, levels={s.nunique()}"))
        if c in allowed:
            allowed_set = set(allowed[c]) | {token}
            vals = s.dropna().astype(object)
            bad = vals[~vals.isin(allowed_set)]
            examples = ", ".join(sorted(map(str, bad.unique()))[:10]) or "none"
            rows.append(dict(check="allowed categories", column=c,
                             rule=f"value in allowed list or '{token}'",
                             violations=int(len(bad)), detail=examples))

    for c, (lo, hi) in rng.items():
        if c not in df.columns:
            continue
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        bad = int(((s < lo) | (s > hi)).sum())
        rows.append(dict(check="range", column=c, rule=f"{lo} to {hi}", violations=bad,
                         detail=f"observed min={s.min()}, max={s.max()}"))

    rows.append(dict(check="duplicates", column="(all)",
                     rule="exact duplicate rows (reported, not dropped here)",
                     violations=int(df.duplicated().sum()), detail="kept in validation step"))

    miss = []
    for c in df.columns:
        n_nan = int(df[c].isna().sum())
        n_tok = int((df[c].astype(object) == token).sum())
        miss.append(dict(column=c, nan_count=n_nan, question_mark_count=n_tok,
                         missing_total=n_nan + n_tok,
                         missing_pct=round(100.0 * (n_nan + n_tok) / n, 3)))
    return pd.DataFrame(rows), pd.DataFrame(miss)


# ---------------------------------------------------------------- step 4: cleaning
class TabularCleaner(BaseEstimator, TransformerMixin):
    """Imputation (median / mode) and percentile clipping. Statistics come from train only."""

    def __init__(self, numeric_cols, categorical_cols, lower_pct=1, upper_pct=99, missing_token="?"):
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols
        self.lower_pct = lower_pct
        self.upper_pct = upper_pct
        self.missing_token = missing_token

    def _prepare(self, X):
        X = X.copy()
        for c in self.numeric_cols:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype("float64")
        for c in self.categorical_cols:
            col = X[c].astype(object)
            X[c] = col.where(col != self.missing_token, np.nan)
        return X

    def fit(self, X, y=None):
        X = self._prepare(X)
        num = X[self.numeric_cols]
        self.medians_ = num.median().to_dict()
        self.lower_ = num.quantile(self.lower_pct / 100.0).to_dict()
        self.upper_ = num.quantile(self.upper_pct / 100.0).to_dict()
        self.modes_ = {c: X[c].mode(dropna=True).iloc[0] for c in self.categorical_cols}
        return self

    def transform(self, X):
        X = self._prepare(X)
        for c in self.numeric_cols:
            X[c] = X[c].fillna(self.medians_[c]).clip(self.lower_[c], self.upper_[c])
        for c in self.categorical_cols:
            X[c] = X[c].fillna(self.modes_[c]).astype(object)
        return X


# ---------------------------------------------------------------- step 5: features and baseline
def derive_features(df):
    out = df.copy()
    out["capital_net"] = out["capital-gain"] - out["capital-loss"]
    denom = out["age"] - 16
    if (denom <= 0).any():
        raise ValueError("age - 16 must be positive for hours_per_age")
    out["hours_per_age"] = out["hours-per-week"] / denom
    return out


def make_model(numeric_cols, categorical_cols, seed, max_iter):
    pre = ColumnTransformer([
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=max_iter, random_state=seed))])


def evaluate_feature_sets(train, test, cfg, num_cols, cat_cols):
    target, positive, seed = cfg["target"], cfg["positive_label"], cfg["seed"]
    y_train = (train[target] == positive).astype(int)
    y_test = (test[target] == positive).astype(int)
    variants = {
        "without derived features": [],
        "with capital_net": ["capital_net"],
        "with hours_per_age": ["hours_per_age"],
        "with both": ["capital_net", "hours_per_age"],
    }
    rows = []
    for name, extra in variants.items():
        set_seeds(seed)
        nums = num_cols + extra
        model = make_model(nums, cat_cols, seed, cfg["model"]["max_iter"])
        model.fit(train[nums + cat_cols], y_train)
        pred = model.predict(test[nums + cat_cols])
        rows.append(dict(features=name, accuracy=round(accuracy_score(y_test, pred), 4),
                         f1=round(f1_score(y_test, pred), 4)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- step 6: label quality
def impossible_value_scan(df, cfg):
    token = cfg["cleaning"]["missing_token"]
    edu = df["education"].astype(object)
    expected = edu.map(EDUCATION_NUM)
    actual = pd.to_numeric(df["education-num"], errors="coerce")
    rel = df["relationship"].astype(object)
    sex = df["sex"].astype(object)
    gain = pd.to_numeric(df["capital-gain"], errors="coerce")
    loss = pd.to_numeric(df["capital-loss"], errors="coerce")
    age = pd.to_numeric(df["age"], errors="coerce")
    hours = pd.to_numeric(df["hours-per-week"], errors="coerce")
    checks = {
        "education and education-num do not match": int((expected.notna() & (expected != actual)).sum()),
        "relationship Husband but sex Female": int(((rel == "Husband") & (sex == "Female")).sum()),
        "relationship Wife but sex Male": int(((rel == "Wife") & (sex == "Male")).sum()),
        "age outside 17-90": int(((age < 17) | (age > 90)).sum()),
        "hours-per-week outside 1-99": int(((hours < 1) | (hours > 99)).sum()),
        "capital-gain and capital-loss both above 0 (suspicious)": int(((gain > 0) & (loss > 0)).sum()),
        "fnlwgt not positive": int((pd.to_numeric(df["fnlwgt"], errors="coerce") <= 0).sum()),
    }
    return pd.DataFrame({"check": list(checks.keys()), "rows_affected": list(checks.values())})


def duplicate_conflict_audit(df, feature_cols, target):
    tmp = df.copy()
    for c in feature_cols:
        tmp[c] = tmp[c].astype(object).where(tmp[c].notna(), "<NA>").astype(str)
    tmp["_key"] = tmp[feature_cols].agg("|".join, axis=1)
    labels_per_key = tmp.groupby("_key")[target].nunique()
    conflict_keys = labels_per_key[labels_per_key > 1].index
    conflict_rows = tmp[tmp["_key"].isin(conflict_keys)].sort_values("_key")
    summary = dict(
        rows_total=int(len(df)),
        rows_sharing_features_with_another_row=int(tmp.duplicated("_key", keep=False).sum()),
        conflicting_feature_groups=int(len(conflict_keys)),
        rows_in_conflicting_groups=int(len(conflict_rows)),
    )
    return summary, conflict_rows.drop(columns="_key")


# ---------------------------------------------------------------- step 7: hashing
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_processed_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")
