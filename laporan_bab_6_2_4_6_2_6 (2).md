### 6.2.4 Optimization: Hyperparameter Tuning  **[O]**

**Parameter yang digunakan:**
```
- n_estimators: 200 (awal: 100)
- max_depth: 3 (awal: None)
- min_samples_split: 40 (awal: 2)
- min_samples_leaf: 50 (awal: 1)
- max_features: 'log2' (awal: 'sqrt')
- max_samples: 0.5 (awal: None)
```

**Hyperparameter Tuning (WAJIB minimal 1 metode sederhana):**
- Metode: Random Search (`RandomizedSearchCV` dengan `n_iter=25`)
- Search space: `n_estimators` $\in \{100, 200, 300\}$, `max_depth` $\in \{2, 3, 4, 5\}$, `min_samples_split` $\in \{20, 40, 60\}$, `min_samples_leaf` $\in \{20, 50, 80, 100\}$, `max_features` $\in \{\text{'sqrt'}, \text{'log2'}\}$, `max_samples` $\in \{0.5, 0.7, 0.8\}$
- Skema validasi: 5-fold CV (`StratifiedKFold(n_splits=5)`) pada data latih ($N = 7.000$)
- Best parameters: `{'n_estimators': 200, 'max_depth': 3, 'min_samples_split': 40, 'min_samples_leaf': 50, 'max_features': 'log2', 'max_samples': 0.5}`
- Skor validasi sebelum vs sesudah tuning: Accuracy meningkat dari `0.4993` menjadi `0.5200`, F1-Score meningkat dari `0.5036` menjadi `0.5850`, dan ROC-AUC meningkat dari `0.5073` menjadi `0.5192`

#### 6.2.5 Kontrol Overfitting  **[O]**
Pada konfigurasi awal sesuai notebook pemodelan sebelumnya (`max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`), model Random Forest mengalami *overfitting* ekstrem dengan *train accuracy* `1.0000` berbanding *validation accuracy* `0.4993` (selisih *gap* `0.5007`). Untuk menekan kompleksitas pohon agar tidak menghafal *noise*, diterapkan pembatasan struktural (*pre-pruning*) dan sub-sampling ketat:
- **`max_depth=3`:** Membatasi kedalaman maksimal pohon hanya hingga 3 tingkat percabangan.
- **`min_samples_leaf=50` & `min_samples_split=40`:** Mewajibkan minimal 50 sampel pada setiap *leaf node* dan 40 sampel sebelum simpul dipecah.
- **`max_features='log2'` & `max_samples=0.5`:** Membatasi tiap pohon hanya menggunakan subset fitur ($\log_2 p$) dan 50% baris data latih untuk menurunkan korelasi antar-pohon.

Hasilnya, *train accuracy* turun secara sehat dari `1.0000` menjadi `0.5620`, sehingga *overfitting gap* berkurang drastis dari `0.5007` menjadi `0.0420` (4,20%).

#### 6.2.6 Hasil Model  **[O → P]**

| Model | Tahap | Train Acc | Val Acc | Gap Overfit | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | Sebelum Tuning | 0.5219 | 0.4867 | 0.0352 | 0.4933 | 0.5349 | 0.5133 | 0.4934 |
| Logistic Regression (Baseline) | Sesudah Tuning | 0.5234 | 0.4927 | 0.0307 | 0.4989 | 0.5916 | 0.5413 | 0.4997 |
| Random Forest (Advanced) | Sebelum Tuning | 1.0000 | 0.4993 | 0.5007 | 0.5053 | 0.5020 | 0.5036 | 0.5073 |
| **Random Forest (Advanced)** | **Sesudah Tuning** | **0.5620** | **0.5200** | **0.0420** | **0.5215** | **0.6667** | **0.5850** | **0.5192** |

Berdasarkan hasil evaluasi pada *validation set*, **Random Forest (Sesudah Tuning)** mencatatkan performa terbaik pada seluruh metrik evaluasi sekaligus memiliki tingkat generalisasi yang jauh lebih stabil (*overfitting gap* `0.0420`), sehingga ditetapkan sebagai model akhir untuk dievaluasi pada Bab 7.