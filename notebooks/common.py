"""Shared helpers for the CENG463 take-home midterm (classification part).

Dataset: UCI Bank Marketing, file bank-full.csv (Moro, Rita & Cortez, 2014).
Questions 1, 2, 4 and 5 import from this module so that every notebook uses
the same cleaning rules, the same fixed split and the same preprocessing.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (KBinsDiscretizer, OneHotEncoder, OrdinalEncoder,
                                   StandardScaler)

SEED = 42

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "bank-full.csv"
RESULTS = ROOT / "results"

TARGET = "y"
NUMERIC = ["age", "balance", "day", "campaign", "pdays", "previous"]
CATEGORICAL = ["job", "marital", "education", "default", "housing",
               "loan", "contact", "month", "poutcome"]
# 'duration' is only known after the call has ended, so it is excluded from
# every valid model. It is kept in the data frames only for the Q1(d) demo.
LEAKY = ["duration"]

TEST_SIZE = 0.15
VAL_SIZE = 0.15


def load_raw(path=DATA_PATH):
    """Read the original UCI file (semicolon-separated)."""
    return pd.read_csv(path, sep=";")


def clean(df_raw):
    """Row-wise recoding only. No statistic is learned from the data,
    so this step cannot leak information and is safe before splitting.

    - 'unknown' in categorical columns  -> NaN (missing)
    - pdays == -1 ('never contacted before') -> NaN (missing)
    - target 'yes'/'no' -> 1/0
    """
    df = df_raw.copy()
    for col in CATEGORICAL:
        values = df[col].astype(object)
        df[col] = values.where(values != "unknown", np.nan)
    df["pdays"] = df["pdays"].where(df["pdays"] != -1, np.nan)
    df[TARGET] = (df_raw[TARGET] == "yes").astype(int)
    return df


def split_data(df, seed=SEED, test_size=TEST_SIZE, val_size=VAL_SIZE,
               stratify=True):
    """Fixed train / validation / test split (70 / 15 / 15 by default).

    Returns X_train, X_val, X_test, y_train, y_val, y_test.
    X keeps the original row index of the CSV, which is used to save and
    reload the exact same partition in later notebooks.
    """
    X = df[NUMERIC + CATEGORICAL + LEAKY]
    y = df[TARGET]
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed,
        stratify=y if stratify else None)
    rel_val = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=rel_val, random_state=seed,
        stratify=y_dev if stratify else None)
    return X_train, X_val, X_test, y_train, y_val, y_test


def make_preprocessor(numeric=NUMERIC, categorical=CATEGORICAL, scale=True):
    """Leakage-safe preprocessing. It learns nothing until .fit() is called,
    so inside a Pipeline / cross-validation it is fitted on training rows only.

    numeric:     median imputation (+ missing-indicator columns) -> standard scaling
    categorical: constant 'missing' category -> one-hot (unseen categories ignored)
    scale=False skips scaling (tree models do not need it).
    """
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_steps = [
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    return ColumnTransformer([
        ("num", Pipeline(num_steps), list(numeric)),
        ("cat", Pipeline(cat_steps), list(categorical)),
    ])


# ---------------------------------------------------------------------------
# Shared validation protocol (Q2, Q4, Q5)
# ---------------------------------------------------------------------------
CV_FOLDS = 5


def make_cv(seed=SEED):
    """The same stratified 5-fold split of the training partition for every model."""
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)


def load_split(check=True):
    """Clean data + fixed split. With check=True the partition is compared with
    the row numbers saved by Q1 (results/q1_split_indices.csv)."""
    df = clean(load_raw())
    parts = split_data(df)
    saved = RESULTS / "q1_split_indices.csv"
    if check and saved.exists():
        ref = pd.read_csv(saved)
        for name, X in zip(["train", "validation", "test"], parts[:3]):
            expected = set(ref.loc[ref["partition"] == name, "row"])
            assert set(X.index) == expected, f"{name} partition differs from Q1"
    return df, parts


# ---------------------------------------------------------------------------
# Naive Bayes representation (Q2)
# ---------------------------------------------------------------------------
# CategoricalNB needs every feature as a small set of integer codes.
# Numeric columns are cut into quantile bins; categorical columns get ordinal codes.
# A category never seen during training gets code UNSEEN_CODE; CategoricalNB is told
# that every feature may have up to UNSEEN_CODE + 1 codes, so such a value receives
# only the smoothing mass instead of raising an error.
UNSEEN_CODE = 31


def make_nb_preprocessor(n_bins=5):
    num = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("bins", KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile",
                                  quantile_method="averaged_inverted_cdf")),
    ])
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value",
                                   unknown_value=UNSEEN_CODE)),
    ])
    return ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)])


# ---------------------------------------------------------------------------
# Model factories (one place, so Q4/Q5 rebuild exactly the Q2 models)
# ---------------------------------------------------------------------------
def make_logreg(C=1.0, class_weight=None):
    return Pipeline([("prep", make_preprocessor()),
                     ("model", LogisticRegression(C=C, class_weight=class_weight,
                                                  max_iter=5000))])


def make_categorical_nb(n_bins=5, alpha=1.0):
    return Pipeline([("prep", make_nb_preprocessor(n_bins)),
                     ("model", CategoricalNB(alpha=alpha, min_categories=UNSEEN_CODE + 1))])


def make_gaussian_nb(var_smoothing=1e-9):
    return Pipeline([("prep", make_preprocessor()),
                     ("model", GaussianNB(var_smoothing=var_smoothing))])


def make_knn(n_neighbors=5, weights="uniform", p=2):
    return Pipeline([("prep", make_preprocessor()),
                     ("model", KNeighborsClassifier(n_neighbors=n_neighbors,
                                                    weights=weights, p=p))])


class RandomOversampler(ClassifierMixin, BaseEstimator):
    """Training-only random oversampling.

    fit() duplicates randomly chosen minority-class rows until both classes are
    equally frequent, then fits a clone of `estimator`. Because resampling happens
    inside fit(), cross-validation resamples only the training folds and
    validation/test rows are never duplicated.
    """

    def __init__(self, estimator, random_state=SEED):
        self.estimator = estimator
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        classes, counts = np.unique(y, return_counts=True)
        minority = classes[np.argmin(counts)]
        rng = np.random.default_rng(self.random_state)
        extra = rng.choice(np.flatnonzero(y == minority),
                           size=counts.max() - counts.min(), replace=True)
        idx = np.concatenate([np.arange(len(y)), extra])
        X_res = X.iloc[idx] if hasattr(X, "iloc") else X[idx]
        self.estimator_ = clone(self.estimator).fit(X_res, y[idx])
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


# ---------------------------------------------------------------------------
# Tree models (Q4). Trees do not need scaling: make_preprocessor(scale=False).
# ---------------------------------------------------------------------------
class BalancedFit(ClassifierMixin, BaseEstimator):
    """Fits a Pipeline and, if balanced=True, passes class-balanced sample weights
    (every class gets the same total weight, computed from the rows given to fit())
    to its last step. Used for AdaBoost and gradient boosting, which have no
    class_weight argument; inside cross-validation the weights come from the
    training folds only."""

    def __init__(self, estimator, balanced=False):
        self.estimator = estimator
        self.balanced = balanced

    def fit(self, X, y):
        est = clone(self.estimator)
        if self.balanced:
            w = compute_sample_weight("balanced", np.asarray(y))
            est.fit(X, y, **{f"{est.steps[-1][0]}__sample_weight": w})
        else:
            est.fit(X, y)
        self.estimator_ = est
        self.classes_ = est.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


def make_tree(**params):
    return Pipeline([("prep", make_preprocessor(scale=False)),
                     ("model", DecisionTreeClassifier(random_state=SEED, **params))])


def make_forest(n_jobs=1, **params):
    return Pipeline([("prep", make_preprocessor(scale=False)),
                     ("model", RandomForestClassifier(random_state=SEED, n_jobs=n_jobs, **params))])


def make_adaboost(n_estimators=50, learning_rate=1.0, balanced=False):
    pipe = Pipeline([("prep", make_preprocessor(scale=False)),
                     ("model", AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1),
                                                  n_estimators=n_estimators,
                                                  learning_rate=learning_rate,
                                                  random_state=SEED))])
    return BalancedFit(pipe, balanced=balanced)


def make_gboost(n_estimators=100, learning_rate=0.1, max_depth=3, balanced=False):
    pipe = Pipeline([("prep", make_preprocessor(scale=False)),
                     ("model", GradientBoostingClassifier(n_estimators=n_estimators,
                                                          learning_rate=learning_rate,
                                                          max_depth=max_depth,
                                                          random_state=SEED))])
    return BalancedFit(pipe, balanced=balanced)
