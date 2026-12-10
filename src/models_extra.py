import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.preprocess import build_preprocessor

RANDOM_STATE = 42

SKEWED_NUMERIC_COLS = [
    "current_balance",
    "previous_month_end_balance",
    "average_monthly_balance_prevQ",
    "average_monthly_balance_prevQ2",
    "current_month_credit",
    "previous_month_credit",
    "current_month_debit",
    "previous_month_debit",
    "current_month_balance",
    "previous_month_balance",
]


def _signed_log1p_df(X: pd.DataFrame) -> pd.DataFrame:
    """Seçili çarpık sayısal sütunlara DataFrame sütun adlarını koruyarak sign(x)*log1p(abs(x)) uygular."""
    X_out = X.copy()
    vals = X_out[SKEWED_NUMERIC_COLS].to_numpy(dtype=float)
    X_out[SKEWED_NUMERIC_COLS] = np.sign(vals) * np.log1p(np.abs(vals))
    return X_out


def make_logreg_log(C=1.0, class_weight=None,
                    include_current_month=True, include_days_since=True):
    return Pipeline([
        ("log", FunctionTransformer(_signed_log1p_df, feature_names_out="one-to-one", validate=False)),
        ("prep", build_preprocessor(
            scale=True,
            include_current_month=include_current_month,
            include_days_since=include_days_since,
        )),
        ("clf", LogisticRegression(
            C=C,
            class_weight=class_weight,
            max_iter=2000,
            random_state=RANDOM_STATE,
        )),
    ])
