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

## Sızıntı Ablasyonu Karar Kuralı
(Ablasyon sonuçları görülmeden önce, 07.12.2026 tarihinde yazılmıştır.)

**Senaryolar** (dört modelde aynı `build_preprocessor` bayraklarıyla):
- **A:** Tüm öznitelikler (`include_current_month=True`, `include_days_since=True`)
- **B:** `current_month_credit/debit/balance` hariç (`include_current_month=False`, `include_days_since=True`)
- **C:** `days_since_last_transaction` ve eksiklik göstergesi hariç (`include_current_month=True`, `include_days_since=False`)
- **D:** B ve C birlikte (`include_current_month=False`, `include_days_since=False`)

**Protokol:** Modeller: lojistik regresyon (log), HGB, karar ağacı, rastgele orman. Hiperparametreler A senaryosunda seçilenlerle sabit tutulur, senaryo başına yeniden aranmaz. Aynı CV nesnesi (`src.evaluate.CV`), metrik CV PR-AUC kat ortalamasıdır. Test kümesi kullanılmaz.

**Fark ve eşik:** $\Delta_X = \text{PR-AUC}_{\text{ort}}(A) - \text{PR-AUC}_{\text{ort}}(X)$, $X \in \{B, C, D\}$. Eşik $\tau = \max(2 \times \text{std}_A,\ 0{,}02)$; $\text{std}_A$, aynı modelin A senaryosundaki kat standart sapmasıdır (`ddof=0`). Yalnızca pozitif fark (A daha iyi) işaretlenir.

**Karar:** Veri özelliği olduğu için karar modele göre değil, ortak verilir. Bir senaryo dört modelden en az birinde $\Delta_X > \tau$ ise işaretlenir:
- **B işaretli:** `current_month_*` dört modelden de çıkarılır.
- **C işaretli:** `days_since_last_transaction` (ve göstergesi) dört modelden de çıkarılır.
- **Yalnızca D işaretli (B ve C tek başına değil):** İki grup birlikte çıkarılır.
- **Hiçbiri işaretli değilse:** A kullanılır.

**Raporlama:** Dört senaryonun tablosu (`ort ± std`, $\Delta$, $\tau$) işaret edilmeyenler dahil raporlanır.

**Test:** Seçilen yapılandırma test kümesinde bir kez değerlendirilir. LR (log) ve HGB, bu karardan önce tam öznitelikle bir kez test edilmiştir; sonuca bakılarak model, hiperparametre ya da eşik değiştirilmemiştir. Karar A ise bu çalıştırma geçerlidir; değilse yeniden fit edilip ikinci çalıştırma yapılır ve iki çalıştırma da (`_run1`, `_run2`) raporlanır.

## Klasör yapısı

- `src/`: `data.py` (yükleme ve bölme), `preprocess.py` (ön işleme), `evaluate.py` (değerlendirme)
- `data/processed/`: temizlenmiş veri
- `results/`: model sonuçları
- `kontrol.py`: veri doğrulama betiği
- `data_notes.md`: kontrol raporu

## Lisans ve atıf

Veri seti Apache License 2.0 ile yayımlanmıştır (bkz. yukarıdaki Kaggle sayfası). `data/processed/` altındaki dosyalar bu veri setinin değiştirilmiş (temizlenmiş, bölünmüş) halidir: `customer_id` ve `last_transaction` sütunları çıkarılmış, `days_since_last_transaction` eklenmiş, veri eğitim/test olarak ayrılmıştır. Bu reponun kendi kodunun lisansı için `LICENSE` dosyasına bakın.