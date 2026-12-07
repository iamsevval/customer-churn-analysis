import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


# ---------------------------------------------------------------------------
# Out-of-Fold tahminleri
# ---------------------------------------------------------------------------
def get_oof_proba(pipeline, X_train, y_train) -> np.ndarray:
    """
    Çapraz doğrulama ile out-of-fold pozitif sınıf olasılıklarını döndürür.
    Eşik optimizasyonu ve CV özeti için kullanılır.
    """
    return cross_val_predict(
        pipeline, X_train, y_train, cv=CV, method="predict_proba", n_jobs=-1
    )[:, 1]


# ---------------------------------------------------------------------------
# En iyi karar eşiği (F1 bazlı)
# ---------------------------------------------------------------------------
def best_threshold(y_train, oof_proba) -> float:
    """
    OOF olasılıkları üzerinden F1'i maksimize eden karar eşiğini bulur.
    precision_recall_curve'ün son elemanı (precision=1, recall=0) atılır.
    """
    precision, recall, thresholds = precision_recall_curve(y_train, oof_proba)
    precision = precision[:-1]
    recall    = recall[:-1]

    denom = precision + recall
    f1_scores = np.where(denom > 0, 2 * precision * recall / denom, 0.0)

    best_idx = np.argmax(f1_scores)
    return float(thresholds[best_idx])


# ---------------------------------------------------------------------------
# Çapraz doğrulama özeti
# ---------------------------------------------------------------------------
def cv_summary(pipeline, X_train, y_train) -> dict:
    """
    5-katlı CV'den average_precision, recall ve F1 ortalaması ± std'yi döndürür.
    Not: recall ve F1 varsayılan 0,5 karar eşiğinde hesaplanır.
    """
    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=CV,
        scoring=["average_precision", "recall", "f1"],
        n_jobs=-1,
    )

    summary = {}
    for metric in ["average_precision", "recall", "f1"]:
        key = f"test_{metric}"
        summary[f"{metric}_mean"] = float(np.mean(scores[key]))
        summary[f"{metric}_std"]  = float(np.std(scores[key]))
    return summary


# ---------------------------------------------------------------------------
# Seçilen eşikte OOF ve kat bazlı özet
# ---------------------------------------------------------------------------
def threshold_summary(y_train, oof, thr: float) -> dict:
    """
    Verilen karar eşiği (thr) için havuzlanmış OOF ve kat bazlı metrik özetini döndürür.
    """
    y = np.asarray(y_train)
    oof_arr = np.asarray(oof)
    pred = (oof_arr >= thr).astype(int)

    cm = [[int(v) for v in row] for row in confusion_matrix(y, pred)]
    pooled = {
        "precision":        float(precision_score(y, pred, zero_division=0)),
        "recall":           float(recall_score(y, pred, zero_division=0)),
        "f1":               float(f1_score(y, pred, zero_division=0)),
        "confusion_matrix": cm,
    }

    fold_scores = {
        "precision":         [],
        "recall":            [],
        "f1":                [],
        "average_precision": [],
    }
    for _, idx in CV.split(np.zeros(len(y)), y):
        y_fold = y[idx]
        oof_fold = oof_arr[idx]
        pred_fold = (oof_fold >= thr).astype(int)
        fold_scores["precision"].append(float(precision_score(y_fold, pred_fold, zero_division=0)))
        fold_scores["recall"].append(float(recall_score(y_fold, pred_fold, zero_division=0)))
        fold_scores["f1"].append(float(f1_score(y_fold, pred_fold, zero_division=0)))
        fold_scores["average_precision"].append(float(average_precision_score(y_fold, oof_fold)))

    folds = {}
    for metric, vals in fold_scores.items():
        folds[f"{metric}_mean"] = float(np.mean(vals))
        folds[f"{metric}_std"]  = float(np.std(vals))

    return {
        "threshold": float(thr),
        "pooled":    pooled,
        "folds":     folds,
    }


# ---------------------------------------------------------------------------
# Test seti değerlendirmesi (TEK SEFER çağrılır)
# ---------------------------------------------------------------------------
def test_report(
    pipeline, X_test, y_test, threshold: float, n_boot: int = 1000, seed: int = 42
) -> dict:
    """
    Eğitilmiş pipeline'ı test seti üzerinde değerlendirir.
    Bu fonksiyon model geliştirme sırasında DEĞİL, yalnızca final değerlendirmede çağrılır.
    """
    proba = pipeline.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    y = np.asarray(y_test)

    cm = confusion_matrix(y, pred)
    tn, fp = int(cm[0, 0]), int(cm[0, 1])

    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        b = rng.integers(0, len(y), len(y))
        if y[b].sum() > 0:
            boots.append(average_precision_score(y[b], proba[b]))

    return {
        "pr_auc":           float(average_precision_score(y, proba)),
        "pr_auc_ci":        [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "precision":        float(precision_score(y, pred, zero_division=0)),
        "recall":           float(recall_score(y, pred, zero_division=0)),
        "f1":               float(f1_score(y, pred, zero_division=0)),
        "fpr":              fp / (fp + tn) if (fp + tn) else None,
        "confusion_matrix": cm.tolist(),
        "threshold":        float(threshold),
    }


def lift_table(y_true, proba, n_bins: int = 10) -> pd.DataFrame:
    d = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(proba)})
    d = d.sort_values("p", ascending=False).reset_index(drop=True)
    d["dilim"] = pd.qcut(d.index, n_bins, labels=range(1, n_bins + 1))
    g = d.groupby("dilim", observed=True).agg(n=("y", "size"), churn=("y", "sum"))
    g["churn_oranı"] = g["churn"] / g["n"]
    g["lift"] = g["churn_oranı"] / d["y"].mean()
    g["kümülatif_yakalama"] = g["churn"].cumsum() / d["y"].sum()
    return g


# ---------------------------------------------------------------------------
# Alt grup raporu (cinsiyet & yaş grubu)
# ---------------------------------------------------------------------------
AGE_BINS = [0, 30, 45, 60, 200]
AGE_LABELS = ["≤30", "31-45", "46-60", "60+"]


def _group_metrics(yt, yp):
    tp = int(((yt == 1) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())
    rec  = tp / (tp + fn) if (tp + fn) else np.nan
    prec = tp / (tp + fp) if (tp + fp) else np.nan
    f1   = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
    fpr  = fp / (fp + tn) if (fp + tn) else np.nan
    return rec, prec, f1, fpr


def subgroup_report(
    y_test,
    pred,
    gender: pd.Series,
    age: pd.Series,
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Cinsiyet ve yaş grupları için n, churn sayısı, duyarlılık, kesinlik, F1, FPR
    ve duyarlılık/F1 için bootstrap %95 güven aralığı döndürür.
    """
    y_true = np.asarray(y_test)
    y_pred = np.asarray(pred)
    g = pd.Series(np.asarray(gender, dtype=object)).fillna("Bilinmiyor").astype(str).to_numpy()
    ag = pd.cut(pd.Series(np.asarray(age)), bins=AGE_BINS, labels=AGE_LABELS)
    ag = ag.cat.add_categories("Bilinmiyor").fillna("Bilinmiyor").astype(str).to_numpy()

    rng = np.random.default_rng(seed)
    rows = []
    for group_col, labels in [("gender", g), ("age_group", ag)]:
        for val in pd.unique(labels):
            idx = np.where(labels == val)[0]
            yt, yp = y_true[idx], y_pred[idx]
            rec, prec, f1, fpr = _group_metrics(yt, yp)
            rec_b, f1_b = [], []
            for _ in range(n_boot):
                b = rng.choice(len(idx), len(idx), replace=True)
                r_, _, f_, _ = _group_metrics(yt[b], yp[b])
                rec_b.append(r_)
                f1_b.append(f_)
            rows.append({
                "group_col": group_col,
                "group_val": str(val),
                "n": int(len(idx)),
                "n_churn": int(yt.sum()),
                "recall": rec,
                "recall_ci_low": float(np.nanpercentile(rec_b, 2.5)),
                "recall_ci_high": float(np.nanpercentile(rec_b, 97.5)),
                "precision": prec,
                "f1": f1,
                "f1_ci_low": float(np.nanpercentile(f1_b, 2.5)),
                "f1_ci_high": float(np.nanpercentile(f1_b, 97.5)),
                "fpr": fpr,
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Sonuçları kaydet
# ---------------------------------------------------------------------------
def _to_builtin(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def save_results(
    name: str, results: dict, folder: str = "results", overwrite: bool = False
) -> Path:
    """
    Sonuçları results/{name}.json dosyasına yazar.

    Parameters
    ----------
    name     : model/deney adı (örn. "logreg", "gradient_boosting")
    results  : kayıt edilecek sözlük
    folder   : hedef klasör (varsayılan: "results")
    overwrite: False iken var olan dosyanın üzerine yazmayı engeller.
    """
    out_dir = Path(folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}.json"

    if out_path.exists() and not overwrite:
        raise FileExistsError(
            f"{out_path} zaten var. Test kümesi bir kez kullanılmalıdır; "
            "geliştirme sırasında overwrite=True verin."
        )

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=_to_builtin)

    print(f"[save_results] {out_path} yazıldı.")
    return out_path