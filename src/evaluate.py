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
    return cross_val_predict(pipeline, X_train, y_train, cv=CV, method="predict_proba")[:, 1]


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
def test_report(pipeline, X_test, y_test, threshold: float) -> dict:
    """
    Eğitilmiş pipeline'ı test seti üzerinde değerlendirir.
    Bu fonksiyon model geliştirme sırasında DEĞİL, yalnızca final değerlendirmede çağrılır.
    """
    proba = pipeline.predict_proba(X_test)[:, 1]
    pred  = (proba >= threshold).astype(int)

    pr_auc = float(average_precision_score(y_test, proba))
    prec   = float(precision_score(y_test, pred, zero_division=0))
    rec    = float(recall_score(y_test, pred))
    f1     = float(f1_score(y_test, pred))
    cm     = confusion_matrix(y_test, pred).tolist()

    return {
        "pr_auc":           pr_auc,
        "precision":        prec,
        "recall":           rec,
        "f1":               f1,
        "confusion_matrix": cm,
        "threshold":        threshold,
    }


# ---------------------------------------------------------------------------
# Alt grup raporu (cinsiyet & yaş grubu)
# ---------------------------------------------------------------------------
def subgroup_report(y_test, pred, gender: pd.Series, age: pd.Series) -> pd.DataFrame:
    """
    Cinsiyet ve yaş grupları için recall ve F1 hesaplar.
    Eksik cinsiyet değerleri "Bilinmiyor" olarak etiketlenir.
    """
    gender = gender.fillna("Bilinmiyor")
    age_group = pd.cut(
        age,
        bins=[0, 30, 45, 60, 200],
        labels=["≤30", "31-45", "46-60", "60+"],
    )
    age_group = age_group.cat.add_categories("Bilinmiyor").fillna("Bilinmiyor")

    df = pd.DataFrame({
        "y_true":    y_test.values,
        "y_pred":    pred,
        "gender":    gender.values,
        "age_group": age_group.values,
    })

    rows = []
    for group_col in ["gender", "age_group"]:
        for group_val, grp in df.groupby(group_col, observed=True):
            rows.append({
                "group_col":  group_col,
                "group_val":  str(group_val),
                "n":          len(grp),
                "recall":     float(recall_score(grp["y_true"], grp["y_pred"], zero_division=0)),
                "f1":         float(f1_score(grp["y_true"], grp["y_pred"], zero_division=0)),
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Sonuçları kaydet
# ---------------------------------------------------------------------------
def save_results(name: str, results: dict, folder: str = "results") -> Path:
    """
    Sonuçları results/{name}.json dosyasına yazar.

    Parameters
    ----------
    name   : model/deney adı (örn. "logreg", "gradient_boosting")
    results: kayıt edilecek sözlük
    folder : hedef klasör (varsayılan: "results")
    """
    out_dir = Path(folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}.json"

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"[save_results] {out_path} yazıldı.")
    return out_path