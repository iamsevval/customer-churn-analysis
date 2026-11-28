"""
kontrol.py -- Veri temizleme dogrulama scripti
Calistir: python kontrol.py
Sonuclar: data_notes.md dosyasina da yazilir.
NOT: Unicode karakterlerden kacininmak icin tur isaretleri ASCII'ye donusturuldu.
     Terminal encoding problemi olmaz.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# proje kokunu path'e ekle (src importu icin)
sys.path.insert(0, str(Path(__file__).parent))

from src.data import load_data, split_data
from src.preprocess import (
    HIGH_CARD_CAT,
    LOW_CARD_CAT,
    NUMERIC,
    ORDINAL_CAT,
    NUMERIC_IND,
    build_preprocessor,
)

SEPARATOR = "=" * 60
notes = []   # data_notes.md icin satirlar


def section(title: str):
    print(f"\n{SEPARATOR}")
    print(f"  {title}")
    print(SEPARATOR)
    notes.append(f"\n## {title}")


def ok(msg):
    print(f"[OK]  {msg}")


def warn(msg):
    print(f"[!!]  {msg}")


# ---------------------------------------------------------------------------
# ADIM 1: Ham ve temizlenmis veriyi yan yana yukle
# ---------------------------------------------------------------------------
section("Adim 1 - Sekil Kontrolu")

raw   = pd.read_csv("data/churn_prediction.csv")
clean = load_data()

print(f"Ham   shape : {raw.shape}")
print(f"Temiz shape : {clean.shape}")

assert raw.shape[0] == clean.shape[0], "HATA: satir sayisi farkli!"
ok(f"Satir sayisi ayni: {raw.shape[0]}")

expected_cols = raw.shape[1] - 2 + 1   # customer_id, last_transaction dusuler; days_since eklenir
if clean.shape[1] == expected_cols:
    ok(f"Sutun sayisi beklenen: ham={raw.shape[1]}, temiz={clean.shape[1]}")
else:
    diff = set(raw.columns) ^ set(clean.columns)
    warn(f"Sutun farki (symmetric diff): {diff}")

notes.append(f"- Ham shape: {raw.shape}, Temiz shape: {clean.shape}")
notes.append(f"- Satir farki: 0 (tutarli)")
notes.append(f"- Dusrulen sutunlar: `customer_id`, `last_transaction`")
notes.append(f"- Eklenen sutun: `days_since_last_transaction`")


# ---------------------------------------------------------------------------
# ADIM 2: Tarih donusumunu dogrula
# ---------------------------------------------------------------------------
section("Adim 2 - Tarih Donusumu")

ham_nan   = raw["last_transaction"].isna().sum()
parse_nan = pd.to_datetime(raw["last_transaction"], errors="coerce").isna().sum()
days_nan  = clean["days_since_last_transaction"].isna().sum()
real_broken = 0

print(f"Ham last_transaction NaN       : {ham_nan}")
print(f"Parse sonrasi NaN              : {parse_nan}")
print(f"days_since_last_transaction NaN: {days_nan}")

if parse_nan > ham_nan:
    bozuk = pd.to_datetime(raw["last_transaction"], errors="coerce").isna() & raw["last_transaction"].notna()
    nat_string_count = (raw.loc[bozuk, "last_transaction"] == "NaT").sum()
    real_broken      = bozuk.sum() - nat_string_count
    if nat_string_count > 0:
        print(f"  -> {nat_string_count} satirda 'NaT' string degeri var (beklenen eksik veri gosterimi)")
        print(f"  -> Gercek yanlis formatli tarih sayisi: {real_broken}")
        if real_broken == 0:
            ok("Tarih parse'i temiz -- 'NaT' stringler beklenen eksik gosterimi, errors='coerce' dogru davraniyor")
    if real_broken > 0:
        warn("Yanlis format satir ornekleri:")
        real_bozuk_mask = bozuk & (raw["last_transaction"] != "NaT")
        print(raw.loc[real_bozuk_mask, "last_transaction"].head(20).tolist())
else:
    ok("Tarih parse'i temiz, format sorunu yok")

# Negatif gun kontrolu
neg_count = (clean["days_since_last_transaction"] < 0).sum()
print(f"Negatif days_since degeri      : {neg_count}")
if neg_count > 0:
    warn("Referans tarih bazi kayitlardan once -- kontrol edin!")
else:
    ok("Negatif gun yok (referans tarih 2019-12-31 gecerli)")

desc = clean["days_since_last_transaction"].describe().round(1)
print("\ndays_since_last_transaction istatistikleri:")
print(desc.to_string())

notes.append(f"- Ham `last_transaction` NaN: {ham_nan} (pandas isna() gormuyor; string olarak sakli)")
notes.append(f"- Ham dosyada `\"NaT\"` string olarak saklanan eksik deger: {parse_nan} "
             f"-> pd.to_datetime(errors='coerce') ile NaT'a cevirildi")
notes.append(f"- Gercek yanlis formatli tarih: {real_broken}")
notes.append(f"- `days_since_last_transaction` NaN: {days_nan}")
notes.append(f"- Negatif gun sayisi: {neg_count}")
notes.append(f"- Referans tarih: 2019-12-31")


# ---------------------------------------------------------------------------
# ADIM 3: Eksik deger tablosu
# ---------------------------------------------------------------------------
section("Adim 3 - Eksik Deger Tablosu")

nan_table = clean.isna().sum().sort_values(ascending=False)
nan_table = nan_table[nan_table > 0]

if nan_table.empty:
    ok("Hic eksik deger yok")
else:
    print(nan_table.to_string())

notes.append("\n### Eksik Degerler (clean df)")
if nan_table.empty:
    notes.append("- Hic eksik deger yok")
else:
    notes.append("```")
    notes.append(nan_table.to_string())
    notes.append("```")

X_train, X_test, y_train, y_test = split_data()
# ---------------------------------------------------------------------------
# ADIM 3b: Eksiklik sinyal analizi (eksik mi = churn ile iliskili mi?)
# ---------------------------------------------------------------------------

section("Adim 3b - Eksiklik Sinyal Analizi (Train)")

signal_rows = []

for col in ["days_since_last_transaction", "dependents", "gender", "city", "occupation"]:
    missing_mask = X_train[col].isna()
    n_missing = missing_mask.sum()

    if n_missing == 0:
        continue

    churn_dolu = y_train.loc[~missing_mask].mean()
    churn_eksik = y_train.loc[missing_mask].mean()
    fark = abs(churn_eksik - churn_dolu)

    signal_rows.append({
        "sutun": col,
        "n_eksik": n_missing,
        "churn_dolu": round(churn_dolu, 4),
        "churn_eksik": round(churn_eksik, 4),
        "fark": round(fark, 4),
        "sinyal?": "EVET -- add_indicator onerilir" if fark > 0.05 else "hayir",
    })

    print(
        f"{col:35s} dolu={churn_dolu:.4f}  "
        f"eksik={churn_eksik:.4f}  fark={fark:.4f}  "
        f"-> {'SINYAL VAR' if fark > 0.05 else 'sinyal yok'}"
    )

notes.append("\n### Eksiklik Sinyal Analizi (Yalnızca Train)")
notes.append("Bu analiz yalnızca train seti üzerinde hesaplanmıştır.")
notes.append("| Sutun | n_eksik | churn_dolu | churn_eksik | fark | Sinyal? |")
notes.append("|-------|---------|------------|-------------|------|---------|")

for r in signal_rows:
    notes.append(
        f"| `{r['sutun']}` | {r['n_eksik']} | {r['churn_dolu']} | "
        f"{r['churn_eksik']} | {r['fark']} | {r['sinyal?']} |"
    )


# ---------------------------------------------------------------------------
# ADIM 4: Tekrar eden satirlar (ham veride, customer_id dusmeden once)
# ---------------------------------------------------------------------------
section("Adim 4 - Tekrar Eden Satirlar")

dup_rows = raw.duplicated().sum()
dup_cid  = raw["customer_id"].duplicated().sum()

print(f"Tekrar eden tam satir         : {dup_rows}")
print(f"Tekrar eden customer_id (ham) : {dup_cid}")

if dup_cid == 0:
    ok("customer_id benzersiz -- sizinti riski yok")
else:
    warn(f"customer_id tekrari var ({dup_cid}) -- split'ten once tekillestirilmeli!")
    # Farkli degerlere sahip customer_id tekrarlarini goster
    dup_ids = raw[raw["customer_id"].duplicated(keep=False)]["customer_id"].unique()
    print(f"  Tekrar eden customer_id ornekleri: {dup_ids[:5]}")
    print(raw[raw["customer_id"].isin(dup_ids[:3])][["customer_id","churn","age"]].to_string())

notes.append(f"- Tekrar eden tam satir: {dup_rows}")
notes.append(f"- Tekrar eden customer_id (ham, dusulmeden once): {dup_cid}")
notes.append("- Sizinti riski: " + ("YOK" if dup_cid == 0 else "VAR - tekillestirilmeli"))


# ---------------------------------------------------------------------------
# ADIM 5: Hedef sutun
# ---------------------------------------------------------------------------
section("Adim 5 - Hedef Sutun (churn)")

vc         = clean["churn"].value_counts()
unique_vals = sorted(clean["churn"].dropna().unique().tolist())
churn_nan  = clean["churn"].isna().sum()

print(f"Benzersiz degerler: {unique_vals}")
print(f"NaN sayisi        : {churn_nan}")
print(f"Dagilim:\n{vc.to_string()}")
print(f"Churn orani       : {clean['churn'].mean():.4f}")

all_feature_cols = set(NUMERIC) | set(LOW_CARD_CAT) | set(ORDINAL_CAT) | set(HIGH_CARD_CAT)
if "churn" in all_feature_cols:
    warn("HATA: 'churn' ozellik listesinde!")
else:
    ok("'churn' ozellik listelerinde yok")

notes.append(f"- Hedef degerler: {unique_vals}")
notes.append(f"- Dagilim: {vc.to_dict()}")
notes.append(f"- Churn orani: {clean['churn'].mean():.4f}")
notes.append(f"- Hedef NaN: {churn_nan}")


# ---------------------------------------------------------------------------
# ADIM 6: Sutun tipleri ve kategoriler
# ---------------------------------------------------------------------------
section("Adim 6 - Sutun Tipleri ve Kategoriler")

print("\nTum sutun tipleri:")
print(clean.dtypes.to_string())

nw_vals = sorted(clean["customer_nw_category"].dropna().unique().tolist())
print(f"\ncustomer_nw_category benzersiz degerler: {nw_vals}")
if set(nw_vals) == {1, 2, 3}:
    ok("Yalnizca 1, 2, 3 -- OrdinalEncoder uyumlu")
else:
    warn(f"Beklenmeyen degerler: {set(nw_vals) - {1,2,3}}")

high_card_nunique = clean[["city", "branch_code"]].nunique()
print(f"\nYuksek kardinalite:")
print(high_card_nunique.to_string())
print("(Bu sutunlar pipeline'da high_card dalina yonlendiriliyor -- sayisal degil)")

low_nunique = clean[["gender", "occupation"]].nunique()
print(f"\nDusuk kardinalite:")
print(low_nunique.to_string())

notes.append(f"- `customer_nw_category` degerleri: {nw_vals}")
notes.append(f"- `city` kardinalite: {high_card_nunique['city']}, `branch_code`: {high_card_nunique['branch_code']}")
notes.append("- `city` ve `branch_code` pipeline'da `HIGH_CARD_CAT` dalina yonlendiriliyor")


# ---------------------------------------------------------------------------
# ADIM 7: Preprocessor sutun kapsama ve donusum kontrolu
# ---------------------------------------------------------------------------
section("Adim 7 - Preprocessor Kapsama ve Donusum")


used = set(NUMERIC) | set(NUMERIC_IND) | set(LOW_CARD_CAT) | set(ORDINAL_CAT) | set(HIGH_CARD_CAT)
x_cols = set(X_train.columns)

not_in_pipeline = x_cols - used
not_in_data     = used - x_cols

print(f"Ozellik sutunlari   : {len(x_cols)}")
print(f"Pipeline'da kullanim: {len(used)}")

if not_in_pipeline:
    warn(f"Pipeline'a girmeyen sutunlar: {not_in_pipeline}")
else:
    ok("Tum sutunlar pipeline'da")

if not_in_data:
    warn(f"Listede olup veride olmayan sutunlar: {not_in_data}")
else:
    ok("Liste ile veri tam ortusiyor")

print("\nPreprocessor fit_transform calistiriliyor...")
pre = build_preprocessor(scale=True)
Xt = pre.fit_transform(X_train, y_train)

imputer = pre.named_transformers_["numeric_ind"].named_steps["imputer"]

indicator_indices = imputer.indicator_.features_
indicator_names = [NUMERIC_IND[i] for i in indicator_indices]

print("\nDalların ürettiği özellik sayıları:")

for name, sl in pre.output_indices_.items():
    if name != "remainder":
        print(f"{name:15s}: {sl.stop - sl.start}")

print(f"Toplam özellik sayısı: {Xt.shape[1]}")
print(f"Indicator sayısı: {len(indicator_names)}")
print(f"Indicator sütunları: {indicator_names}")

# Imputer ve kategorik sutun kontrolleri
for bname in ["numeric", "numeric_ind", "low_card"]:
    imp = pre.named_transformers_[bname].named_steps["imputer"]
    print(
        f"{bname:12s} "
        f"strategy={imp.strategy:14s} "
        f"add_indicator={imp.add_indicator}"
    )

low_names = list(
    pre.named_transformers_["low_card"].get_feature_names_out()
)
print("low_card sütunları:", low_names)

nan_count = np.isnan(Xt).sum()
print(f"Donusum sonrasi shape : {Xt.shape}")
print(f"Donusum sonrasi NaN   : {nan_count}")

if nan_count == 0:
    ok("Ciktida NaN yok -- imputer'lar calisiyor")
else:
    warn("NaN kaldi -- hangi sutundan geldigini arastir!")

expected_rows = 22705
if Xt.shape[0] == expected_rows:
    ok(f"Satir sayisi dogru: {Xt.shape[0]}")
else:
    warn(f"Beklenen {expected_rows}, gelen {Xt.shape[0]}")

notes.append(f"- Pipeline kapsamasi: pipeline'a girmeyen sutun = {not_in_pipeline or 'YOK'}")
notes.append(f"- Donusum ciktisi shape: {Xt.shape}")
notes.append(f"- Donusum sonrasi NaN: {nan_count}")
notes.append("- Indicator yalnizca `days_since_last_transaction` icin acik (numeric_ind dali)")
notes.append("- gender ve occupation eksikleri 'missing' kategorisi olarak kodlaniyor (low_card dali: 9 sutun)")


# ---------------------------------------------------------------------------
# ADIM 8: Islenmis verileri kaydet
# ---------------------------------------------------------------------------
section("Islenmis Veri Kaydediliyor")

out_dir = Path("data/processed")
out_dir.mkdir(parents=True, exist_ok=True)

# churn_clean.csv (tam temiz veri, train/test bolunmemis)
clean.to_csv(out_dir / "churn_clean.csv", index=False)
ok(f"{out_dir / 'churn_clean.csv'} yazildi  ({clean.shape})")

# train test olarak bolunmus
X_train_df = X_train.copy(); X_train_df["churn"] = y_train.values
X_test_df  = X_test.copy();  X_test_df["churn"]  = y_test.values

X_train_df.to_csv(out_dir / "train.csv", index=False)
X_test_df.to_csv(out_dir / "test.csv",  index=False)
ok(f"{out_dir / 'train.csv'} yazildi  ({X_train_df.shape})")
ok(f"{out_dir / 'test.csv'} yazildi   ({X_test_df.shape})")

notes.append("\n### Kaydedilen Dosyalar")
notes.append("| Dosya | Aciklama | Shape |")
notes.append("|-------|----------|-------|")
notes.append(f"| `data/processed/churn_clean.csv` | Tam temiz veri (train+test birlesik) | {clean.shape} |")
notes.append(f"| `data/processed/train.csv` | Egitim seti (random_state=42, stratify=churn) | {X_train_df.shape} |")
notes.append(f"| `data/processed/test.csv`  | Test seti -- **yalnizca FINAL degerlendirmede** kullan | {X_test_df.shape} |")
notes.append("- Hedef sutun adi: `churn` (0=kalmaya devam, 1=ayrildi)")
notes.append("- Test setine yalnizca bir kez bakilir (model gelistirme sirasinda asla kullanilmaz)")
notes.append("- Model gelistirirken yalnizca `train.csv` kullanilir.")
notes.append("- `churn_clean.csv` train ve test verilerinin birlesimidir; model egitimi icin kullanilmamalidir.")

# CSV'den geri okuma kontrolu
tr = pd.read_csv("data/processed/train.csv")

assert tr.shape == (22705, 20), f"Beklenmeyen train boyutu: {tr.shape}"
assert "current_month_debit" in tr.columns, "current_month_debit sutunu eksik!"

Xt_csv = build_preprocessor(scale=True).fit_transform(
    tr.drop(columns=["churn"])
)

print(f"CSV'den okunan train ile preprocessor: {Xt_csv.shape}")

assert Xt_csv.shape == (22705, 122), f"Beklenmeyen donusum boyutu: {Xt_csv.shape}"

ok("train.csv geri okunup preprocessor ile islendi")

notes.append(
    "- `train.csv` pd.read_csv ile okundugunda preprocessor sorunsuz calisiyor "
    f"(cikti shape: {Xt_csv.shape})"
)
# ---------------------------------------------------------------------------
# ADIM 9: data_notes.md'yi yaz
# ---------------------------------------------------------------------------

notes_text = "\n".join([
    "# Data Notes -- Veri Temizleme Kontrol Raporu",
    "",
    "> Otomatik olarak `kontrol.py` tarafindan uretildi.",
    "",
] + notes)

out_path = Path("data_notes.md")
out_path.write_text(notes_text, encoding="utf-8")
ok(f"{out_path.resolve()} yazildi.")

print(f"\n{SEPARATOR}")
print("  Tum kontroller tamamlandi!")
print(SEPARATOR)
