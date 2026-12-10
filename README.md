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

## Sızıntı Ablasyonu: Karar Kuralı ve Sonuç

**Kuralın tanımlanması:** Aşağıdaki kural, ablasyon çalıştırılmadan önce ekip içinde yazılı olarak (07.12.2026, ekip yazışması) kararlaştırılmıştır. README'ye işlenme tarihi 10.12.2026'dır (ablasyon sonrası).

**Senaryolar** (dört modelde aynı `build_preprocessor` bayraklarıyla):
- A: tüm öznitelikler
- B: `current_month_credit/debit/balance` hariç (`include_current_month=False`)
- C: `days_since_last_transaction` ve eksiklik göstergesi hariç (`include_days_since=False`)
- D: B ve C birlikte

**Protokol:** Modeller: lojistik regresyon (log), HGB, karar ağacı, rastgele orman. Hiperparametreler A senaryosunda seçilenlerle sabit tutulur, senaryo başına yeniden aranmaz. Aynı CV nesnesi (`src.evaluate.CV`), metrik CV PR-AUC kat ortalaması. Test kümesi bu aşamada kullanılmaz.

**Fark ve eşik:** $\Delta_X = \text{PR-AUC}_{\text{ort}}(A) - \text{PR-AUC}_{\text{ort}}(X)$, $X \in \{B, C, D\}$. $\tau = \max(2 \times \text{std}_A,\ 0{,}02)$; $\text{std}_A$, aynı modelin A senaryosundaki kat std'sidir (`ddof=0`). Yalnızca pozitif fark (A daha iyi) işaretlenir.

**Karar:** Veri özelliği olduğu için karar modele göre değil ortak verilir. Bir senaryo dört modelden en az birinde $\Delta > \tau$ ise işaretlenir.
- B işaretli: `current_month_*` dört modelden de çıkarılır.
- C işaretli: `days_since_last_transaction` (ve göstergesi) dört modelden de çıkarılır.
- Yalnızca D işaretli: iki grup birlikte çıkarılır.
- Hiçbiri işaretli değilse A kullanılır.

**Sonuç (CV PR-AUC, ortalama ± std):**

| Model | A | B | C | D | Δ_max | τ |
|---|---|---|---|---|---|---|
| Karar ağacı | 0,5731 ± 0,0102 | 0,5773 ± 0,0126 | 0,5719 ± 0,0105 | 0,5799 ± 0,0125 | 0,0011 | 0,0203 |
| Rastgele orman | 0,6241 ± 0,0112 | 0,6236 ± 0,0116 | 0,6253 ± 0,0112 | 0,6256 ± 0,0131 | 0,0004 | 0,0224 |
| LR (log) | 0,6031 ± 0,0159 | 0,5944 ± 0,0181 | 0,6033 ± 0,0150 | 0,5950 ± 0,0174 | 0,0087 | 0,0318 |
| HGB | 0,6312 ± 0,0076 | 0,6301 ± 0,0109 | 0,6307 ± 0,0072 | 0,6275 ± 0,0113 | 0,0037 | 0,0200 |

**Ortak karar: A (tüm öznitelikler).** Hiçbir senaryo işaretlenmedi.

**Test:** LR (log) ve HGB, bu karardan önce tam öznitelikle (A) bir kez test edilmiştir; sonuçlara bakılarak model, hiperparametre ya da eşik değiştirilmemiştir. Karar A olduğu için bu çalıştırma geçerlidir (`test_run: 1`). DT ve RF testi karardan sonra bir kez çalıştırılmıştır.

## Çalıştırma sırası

1. `notebooks/01_eda.ipynb` (EDA)
2. `notebooks/04_tree_rf.ipynb` (temel model, DT, RF, ablasyon; final test `RUN_FINAL_TEST=False` ile kapalıdır)
3. Zeynep'in defterleri (LR, HGB)
4. `notebooks/10_compare_models.ipynb`: `results/*.json` dosyalarını okuyup dört modelin tablosunu üretir

## Klasör yapısı

- `src/`: `data.py` (yükleme ve bölme), `preprocess.py` (ön işleme), `evaluate.py` (değerlendirme)
- `data/processed/`: temizlenmiş veri
- `results/`: model sonuçları
- `kontrol.py`: veri doğrulama betiği
- `data_notes.md`: kontrol raporu

## Lisans ve atıf

Veri seti Apache License 2.0 ile yayımlanmıştır (bkz. yukarıdaki Kaggle sayfası). `data/processed/` altındaki dosyalar bu veri setinin değiştirilmiş (temizlenmiş, bölünmüş) halidir: `customer_id` ve `last_transaction` sütunları çıkarılmış, `days_since_last_transaction` eklenmiş, veri eğitim/test olarak ayrılmıştır. Bu reponun kendi kodunun lisansı için `LICENSE` dosyasına bakın.