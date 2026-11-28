# Data Notes -- Veri Temizleme Kontrol Raporu

> Otomatik olarak `kontrol.py` tarafindan uretildi.


## Adim 1 - Sekil Kontrolu
- Ham shape: (28382, 21), Temiz shape: (28382, 20)
- Satir farki: 0 (tutarli)
- Dusrulen sutunlar: `customer_id`, `last_transaction`
- Eklenen sutun: `days_since_last_transaction`

## Adim 2 - Tarih Donusumu
- Ham `last_transaction` NaN: 0 (pandas isna() gormuyor; string olarak sakli)
- Ham dosyada `"NaT"` string olarak saklanan eksik deger: 3223 -> pd.to_datetime(errors='coerce') ile NaT'a cevirildi
- Gercek yanlis formatli tarih: 0
- `days_since_last_transaction` NaN: 3223
- Negatif gun sayisi: 0
- Referans tarih: 2019-12-31

## Adim 3 - Eksik Deger Tablosu

### Eksik Degerler (clean df)
```
days_since_last_transaction    3223
dependents                     2463
city                            803
gender                          525
occupation                       80
```

## Adim 3b - Eksiklik Sinyal Analizi (Train)

### Eksiklik Sinyal Analizi (Yalnızca Train)
Bu analiz yalnızca train seti üzerinde hesaplanmıştır.
| Sutun | n_eksik | churn_dolu | churn_eksik | fark | Sinyal? |
|-------|---------|------------|-------------|------|---------|
| `days_since_last_transaction` | 2576 | 0.1977 | 0.0885 | 0.1092 | EVET -- add_indicator onerilir |
| `dependents` | 1993 | 0.1822 | 0.2183 | 0.0361 | hayir |
| `gender` | 436 | 0.1849 | 0.2064 | 0.0215 | hayir |
| `city` | 664 | 0.1846 | 0.2108 | 0.0263 | hayir |
| `occupation` | 66 | 0.1853 | 0.1818 | 0.0035 | hayir |

## Adim 4 - Tekrar Eden Satirlar
- Tekrar eden tam satir: 0
- Tekrar eden customer_id (ham, dusulmeden once): 0
- Sizinti riski: YOK

## Adim 5 - Hedef Sutun (churn)
- Hedef degerler: [0, 1]
- Dagilim: {0: 23122, 1: 5260}
- Churn orani: 0.1853
- Hedef NaN: 0

## Adim 6 - Sutun Tipleri ve Kategoriler
- `customer_nw_category` degerleri: [1, 2, 3]
- `city` kardinalite: 1604, `branch_code`: 3185
- `city` ve `branch_code` pipeline'da `HIGH_CARD_CAT` dalina yonlendiriliyor

## Adim 7 - Preprocessor Kapsama ve Donusum
- Pipeline kapsamasi: pipeline'a girmeyen sutun = YOK
- Donusum ciktisi shape: (22705, 122)
- Donusum sonrasi NaN: 0
- Indicator yalnizca `days_since_last_transaction` icin acik (numeric_ind dali)
- gender ve occupation eksikleri 'missing' kategorisi olarak kodlaniyor (low_card dali: 9 sutun)

## Islenmis Veri Kaydediliyor

### Kaydedilen Dosyalar
| Dosya | Aciklama | Shape |
|-------|----------|-------|
| `data/processed/churn_clean.csv` | Tam temiz veri (train+test birlesik) | (28382, 20) |
| `data/processed/train.csv` | Egitim seti (random_state=42, stratify=churn) | (22705, 20) |
| `data/processed/test.csv`  | Test seti -- **yalnizca FINAL degerlendirmede** kullan | (5677, 20) |
- Hedef sutun adi: `churn` (0=kalmaya devam, 1=ayrildi)
- Test setine yalnizca bir kez bakilir (model gelistirme sirasinda asla kullanilmaz)
- Model gelistirirken yalnizca `train.csv` kullanilir.
- `churn_clean.csv` train ve test verilerinin birlesimidir; model egitimi icin kullanilmamalidir.
- `train.csv` pd.read_csv ile okundugunda preprocessor sorunsuz calisiyor (cikti shape: (22705, 122))