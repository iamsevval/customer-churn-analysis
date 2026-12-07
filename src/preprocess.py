import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Sütun tanımları  (data.py'de days_since_last_transaction türetildikten sonra)
# ---------------------------------------------------------------------------
# 13 sayısal sütun + türetilen days_since_last_transaction
NUMERIC_IND = ["days_since_last_transaction"]
NUMERIC = [
    "vintage",
    "age",
    "dependents",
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

CURRENT_MONTH = ["current_month_credit", "current_month_debit", "current_month_balance"]

LOW_CARD_CAT = ["gender", "occupation"]          # düşük kardinaliteli kategorikler
ORDINAL_CAT  = ["customer_nw_category"]          # sıralı kategorik
HIGH_CARD_CAT = ["city", "branch_code"]          # yüksek kardinaliteli; seyrek değerler gruplandırılır


# ---------------------------------------------------------------------------
# Özel Transformer: Seyrek kategorileri gruplama
# ---------------------------------------------------------------------------
class RareGrouper(BaseEstimator, TransformerMixin):
    """fit'te sıklıkları öğrenir, seyrek değerleri 'diger' yapar."""

    def __init__(self, min_count=50):
        self.min_count = min_count

    def fit(self, X, y=None):
        # NaN/nan stringleri 'missing' olarak normalize edilir
        X = pd.DataFrame(X).astype(str).replace("nan", "missing")
        self.frequent_values_ = {}
        for col in X.columns:
            counts = X[col].value_counts()
            self.frequent_values_[col] = set(counts[counts >= self.min_count].index)
        return self

    def transform(self, X):
        # NaN -> 'missing'; saklanmayan degerleri 'diger' yap; DataFrame dondur
        X = pd.DataFrame(X).astype(str).replace("nan", "missing").copy()
        for col in X.columns:
            mask = ~X[col].isin(self.frequent_values_.get(col, set()))
            X.loc[mask, col] = "diger"
        return X


# ---------------------------------------------------------------------------
# Pipeline oluşturucu
# ---------------------------------------------------------------------------
def build_preprocessor(
    include_current_month: bool = True,
    scale: bool = True,
    add_missing_indicators: bool = True,
    include_days_since: bool = True,
    rare_min_count: int = 50,
) -> ColumnTransformer:
    """
    Ortak ön-işleme pipeline'ını oluşturur.

    Parameters
    ----------
    include_current_month : bool
        False olduğunda CURRENT_MONTH sütunları NUMERIC listesinden çıkarılır.
        (Bazı modellerde bilgi sızıntısı riski varsa kullanın.)
    scale : bool
        True → sayısal sütunlara StandardScaler uygulanır.
        False → ağaç tabanlı modeller için ölçekleme atlanır.
    add_missing_indicators : bool
        True → sayısal imputer'a add_indicator=True eklenir; eksiklik göstergesi
        sütunları üretilir.
        Kategorik sütunlarda eksiklik ayrı bir kategori olarak kodlanır
        (SimpleImputer yerine 'missing' token'ı ile).
    include_days_since : bool
        False olduğunda days_since_last_transaction ve göstergesi çıkarılır.
    rare_min_count : int
        city ve branch_code için RareGrouper minimum frekans eşiği.

    Returns
    -------
    ColumnTransformer
    """
    numeric_cols = NUMERIC.copy()
    if not include_current_month:
        numeric_cols = [c for c in numeric_cols if c not in CURRENT_MONTH]

    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=False))
    ]
    if scale:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipe = Pipeline(numeric_steps)

    numeric_ind_steps = [
        ("imputer", SimpleImputer(
            strategy="median",
            add_indicator=add_missing_indicators
        ))
    ]
    if scale:
        numeric_ind_steps.append(("scaler", StandardScaler()))

    numeric_ind_pipe = Pipeline(numeric_ind_steps)

    # Kategorik eksiklikler: 'missing' token ile ayri kategori olusturulur
    low_card_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    # customer_nw_category: 1 → düşük, 2 → orta, 3 → yüksek varlık grubu
    ordinal_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            categories=[[1, 2, 3]],
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])

    high_card_pipe = Pipeline([
        ("rare",    RareGrouper(min_count=rare_min_count)),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    transformers = [
        ("numeric", numeric_pipe, numeric_cols),
        ("low_card", low_card_pipe, LOW_CARD_CAT),
        ("ordinal", ordinal_pipe, ORDINAL_CAT),
        ("high_card", high_card_pipe, HIGH_CARD_CAT),
    ]
    if include_days_since:
        transformers.insert(1, ("numeric_ind", numeric_ind_pipe, NUMERIC_IND))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
