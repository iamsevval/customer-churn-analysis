from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocess import build_preprocessor

RANDOM_STATE = 42


def make_logreg(C=1.0, class_weight=None,
                include_current_month=True, include_days_since=True):
    return Pipeline([
        ("prep", build_preprocessor(
            scale=True,
            include_current_month=include_current_month,
            include_days_since=include_days_since,
        )),
        ("clf", LogisticRegression(
            C=C, class_weight=class_weight,
            max_iter=2000, random_state=RANDOM_STATE,
        )),
    ])


def make_hgb(include_current_month=True, include_days_since=True, **params):
    params.setdefault("early_stopping", True)
    params.setdefault("random_state", RANDOM_STATE)
    return Pipeline([
        ("prep", build_preprocessor(
            scale=False,
            include_current_month=include_current_month,
            include_days_since=include_days_since,
        )),
        ("clf", HistGradientBoostingClassifier(**params)),
    ])
