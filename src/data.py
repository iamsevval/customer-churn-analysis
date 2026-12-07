from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "churn_prediction.csv"
RANDOM_STATE = 42


def load_data():
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=["customer_id"])
    df["last_transaction"] = pd.to_datetime(df["last_transaction"], errors="coerce")
    reference_date = pd.Timestamp("2019-12-31")
    df["days_since_last_transaction"] = (reference_date - df["last_transaction"]).dt.days
    df = df.drop(columns=["last_transaction"])
    return df


def split_data():
    df = load_data()
    y = df["churn"]
    X = df.drop(columns=["churn"])
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)


if __name__ == "__main__":
    df = load_data()
    print(df.shape)
    print("days_since_last_transaction NaN:", df["days_since_last_transaction"].isna().sum())

    X_train, X_test, y_train, y_test = split_data()
    print(X_train.shape, X_test.shape)
    print("churn oranı eğitim:", y_train.mean())
    print("churn oranı test:", y_test.mean())
