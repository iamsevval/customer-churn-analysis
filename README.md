# customer-churn-analysis

## Veri

- Kaynak: [Bank Customer Churn Data](https://www.kaggle.com/datasets/pentakrishnakishore/bank-customer-churn-data) (Kaggle), 28.382 satır, 21 sütun, hedef: `churn` (oran %18,53)
- Lisans: Apache License 2.0 
- **Ham veri repoda yoktur.** Yukarıdaki bağlantıdan indirip `data/churn_prediction.csv` olarak koyun. Yalnızca `kontrol.py`, `load_data()` ve `split_data()` ham dosyaya ihtiyaç duyar.
- Temizlenmiş veri `data/processed/` altındadır ve repoda bulunur:
  - `train.csv` (22.705 satır) ve `test.csv` (5.677 satır), `random_state=42`, `stratify=churn`
  - `churn_clean.csv`: train+test birleşik, yalnızca inceleme içindir. Model eğitiminde kullanılmaz.
- Neyin temizlendiği ve kontrol sonuçları: `data_notes.md`

### Temizleme ve ön işleme özeti

- `customer_id` düşürüldü, `last_transaction` tarihi `days_since_last_transaction`'a çevrildi (referans tarih 2019-12-31).
- Veriden öğrenen adımlar (eksik değer doldurma, ölçekleme, seyrek kategori gruplama, one-hot) **bölmeden sonra, pipeline içinde** ve yalnızca train üzerinde fit edilir.
- `days_since_last_transaction` eksikliği churn ile ilişkili olduğu için bu sütunda eksiklik göstergesi (indicator) vardır. Diğer sütunlarda indicator yoktur.
- `gender` ve `occupation` eksikleri `missing` kategorisi olarak kodlanır.
- Preprocessor çıktısı 122 sütundur.

## Hızlı başlangıç (modeller için)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

```python
import pandas as pd
from sklearn.pipeline import Pipeline
from src.preprocess import build_preprocessor

train = pd.read_csv("data/processed/train.csv")
X_train, y_train = train.drop(columns="churn"), train["churn"]

model = Pipeline([
    ("prep", build_preprocessor(scale=True)),   # ağaç tabanlı modellerde scale=False olabilir
    ("clf", ...),                               # kendi modeliniz
])
```

`kontrol.py`'yi çalıştırmak için (ham veri gerekir):
```powershell
$env:PYTHONIOENCODING = "utf-8"   # Windows PowerShell'de Türkçe karakter sorunu için
python kontrol.py
```
Bu betik `data/processed/` dosyalarını ve `data_notes.md`'yi yeniden üretir.

## Kurallar (tüm takım için)

1. Model geliştirirken yalnızca `train.csv` kullanılır, yeniden bölme yapılmaz.
2. `test.csv`'ye yalnızca final değerlendirmede, model başına **bir kez** bakılır (`test_report()`).
3. Ön işleme bölmeden önce ayrıca fit edilmez. `build_preprocessor()` her zaman `Pipeline` içinde kullanılır.
4. Eşik seçimi yalnızca OOF olasılıklarından yapılır (`get_oof_proba` -> `best_threshold`).
5. Değerlendirme için `src/evaluate.py` fonksiyonları kullanılır, sonuçlar `results/{model_adi}.json`'a yazılır.

## Klasör yapısı

- `src/`: `data.py` (yükleme ve bölme), `preprocess.py` (ön işleme), `evaluate.py` (değerlendirme)
- `data/processed/`: temizlenmiş veri
- `results/`: model sonuçları
- `kontrol.py`: veri doğrulama betiği
- `data_notes.md`: kontrol raporu

## Lisans ve atıf

Veri seti Apache License 2.0 ile yayımlanmıştır (bkz. yukarıdaki Kaggle sayfası). `data/processed/` altındaki dosyalar bu veri setinin değiştirilmiş (temizlenmiş, bölünmüş) halidir: `customer_id` ve `last_transaction` sütunları çıkarılmış, `days_since_last_transaction` eklenmiş, veri eğitim/test olarak ayrılmıştır. Bu reponun kendi kodunun lisansı için `LICENSE` dosyasına bakın.