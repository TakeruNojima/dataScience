# Prediksi Risiko Banjir Menggunakan Machine Learning dan Deep Learning

Proyek Data Science untuk membandingkan tiga pendekatan klasifikasi
dalam memprediksi kejadian banjir berdasarkan data lingkungan dan
hidrologi.

## Informasi Proyek

  -------------------------------------------------------------------------------------------------------------
  Keterangan                          Detail
  ----------------------------------- -------------------------------------------------------------------------
  Judul                               Prediksi Tingkat Risiko Banjir Berdasarkan Curah Hujan dan Ketinggian
                                      Wilayah Menggunakan Pendekatan Machine Learning dan Deep Learning

  Mata Kuliah                         Data Science

  Program Studi                       Teknologi Rekayasa Perangkat Lunak

  Institusi                           Politeknik Negeri Madiun

  Tahun Akademik                      2026 / Semester 5

  Anggota                             Takeru Putra Nojima dan Satriyo Wicaksono Yunan M

  Repository                          [TakeruNojima/dataScience](https://github.com/TakeruNojima/dataScience)
  -------------------------------------------------------------------------------------------------------------

## Latar Belakang

Banjir merupakan bencana hidrometeorologi yang dapat menimbulkan
kerugian terhadap keselamatan masyarakat, infrastruktur, dan aktivitas
ekonomi. Proyek ini mengeksplorasi penggunaan Machine Learning dan Deep
Learning untuk mengklasifikasikan kemungkinan terjadinya banjir
berdasarkan sejumlah fitur lingkungan, cuaca, hidrologi, dan kondisi
wilayah.

Proyek ini berkaitan dengan: - **SDG 11 -- Kota dan Permukiman yang
Berkelanjutan**, khususnya Target 11.5 tentang pengurangan dampak
bencana. - **SDG 13 -- Penanganan Perubahan Iklim**, khususnya Target
13.1 tentang penguatan ketahanan terhadap bahaya terkait iklim dan
bencana.

> Model dalam proyek ini merupakan eksperimen akademik dan belum layak
> digunakan sebagai sistem peringatan dini banjir operasional.

## Tujuan

1.  Membangun model klasifikasi biner untuk memprediksi kejadian banjir.
2.  Menerapkan dan membandingkan model Logistic Regression, Random
    Forest, dan Multilayer Perceptron (MLP).
3.  Melakukan preprocessing dan optimasi model.
4.  Mengevaluasi model menggunakan Accuracy, Precision, Recall,
    F1-Score, ROC-AUC, dan Confusion Matrix.
5.  Menganalisis keterbatasan model berdasarkan hasil pengujian.

## Dataset

Dataset yang digunakan adalah **Flood Risk Dataset in India** dari
Kaggle.

-   Sumber: [Flood Risk Dataset in India --
    Kaggle](https://www.kaggle.com/datasets/s3programmer/flood-risk-in-india)
-   File: `flood_risk_dataset_india.csv`
-   Jumlah data: 10.000 baris
-   Jumlah kolom: 14
-   Jenis data: tabular
-   Target: `Flood Occurred`
    -   `0` = Tidak terjadi banjir
    -   `1` = Terjadi banjir

Beberapa fitur yang digunakan antara lain:

  Fitur                        Keterangan
  ---------------------------- -----------------------------
  `Latitude` dan `Longitude`   Koordinat lokasi pengamatan
  `Rainfall (mm)`              Curah hujan
  `Temperature (°C)`           Suhu udara
  `Humidity (%)`               Kelembapan
  `River Discharge (m³/s)`     Debit aliran sungai
  `Water Level (m)`            Ketinggian permukaan air
  `Elevation (m)`              Ketinggian wilayah
  `Land Cover`                 Jenis tutupan lahan
  `Soil Type`                  Jenis tanah
  `Population Density`         Kepadatan penduduk
  `Infrastructure`             Indikator infrastruktur
  `Historical Floods`          Riwayat kejadian banjir

## Metodologi

Alur pengerjaan mengikuti tahapan Machine Learning Lifecycle:

1.  **Learning Problem** -- menentukan masalah, target prediksi, dan
    memahami dataset.
2.  **Data Preparation** -- memeriksa kualitas data, melakukan encoding
    fitur kategorikal, scaling fitur numerik, serta membagi data.
3.  **Model Design** -- membangun tiga model dengan pendekatan yang
    berbeda.
4.  **Optimization** -- melakukan tuning hyperparameter dan
    regularisasi.
5.  **Predict & Evaluate** -- menguji model pada data testing dan
    membandingkan hasilnya.

### Data Preparation

Tahapan preprocessing meliputi: - Pemeriksaan missing values dan data
duplikat. - One-Hot Encoding untuk fitur `Land Cover` dan `Soil Type`. -
StandardScaler untuk standardisasi fitur numerik pada pipeline yang
memerlukan scaling. - Stratified data splitting dengan random state 42.

Untuk perbandingan hasil akhir pada proyek ini, data dibagi menjadi: -
Training: 70% (7.000 data) - Validation: 15% (1.500 data) - Testing: 15%
(1.500 data)

Preprocessing di-fit menggunakan data training, kemudian diterapkan pada
validation dan testing untuk menghindari data leakage.

### Model yang Digunakan

  -----------------------------------------------------------------------
  Model                   Kategori                Keterangan
  ----------------------- ----------------------- -----------------------
  Logistic Regression     Baseline                Model klasifikasi
                                                  linear sebagai
                                                  pembanding awal

  Random Forest           Advanced Machine        Ensemble decision tree
  Classifier              Learning                untuk mempelajari pola
                                                  dan interaksi
                                                  non-linear

  Multilayer Perceptron   Deep Learning           Neural network dengan
  (MLP)                                           beberapa hidden layer
                                                  untuk data tabular
  -----------------------------------------------------------------------

**MLP** menggunakan arsitektur 3 hidden layer (128, 64, dan 32 neuron),
aktivasi ReLU, serta output sigmoid. Konfigurasi training menggunakan
Adam optimizer, Binary Cross-Entropy, Dropout, L2 regularization,
EarlyStopping, dan ReduceLROnPlateau.

## Hasil Evaluasi

Evaluasi berikut menggunakan hasil test set terbaru dengan 1.500 sampel
dan threshold klasifikasi 0,5.

  Metrik        Logistic Regression   Random Forest          MLP
  ----------- --------------------- --------------- ------------
  Accuracy                   0.5067          0.5047   **0.5073**
  Precision                  0.5096          0.5080   **0.5139**
  Recall                 **0.6306**          0.6293       0.4875
  F1-Score               **0.5637**          0.5622       0.5003
  ROC-AUC                **0.5095**          0.5035       0.5028

### Visualisasi Perbandingan

Simpan gambar perbandingan hasil evaluasi dengan nama
`model_comparison.png`, lalu letakkan di folder yang sama dengan README
agar gambar berikut tampil di GitHub.

![Model Performance Comparison](/docs/model_comparison.png)

### Confusion Matrix MLP

``` text
[[391 350]
 [389 370]]
```

Keterangan: - True Negative (TN): 391 - False Positive (FP): 350 - False
Negative (FN): 389 - True Positive (TP): 370

### Analisis Singkat

-   Logistic Regression memperoleh F1-Score dan ROC-AUC tertinggi pada
    hasil perbandingan ini.
-   Random Forest menghasilkan performa yang sangat dekat dengan
    Logistic Regression.
-   MLP memperoleh Accuracy dan Precision tertinggi, tetapi Recall dan
    F1-Score lebih rendah.
-   Seluruh nilai ROC-AUC berada di sekitar 0,5. Hal ini menunjukkan
    kemampuan model dalam membedakan kelas banjir dan tidak banjir masih
    rendah.

Dengan demikian, belum ada model yang menunjukkan kemampuan prediksi
yang memadai untuk diterapkan sebagai sistem peringatan dini. Hasil ini
juga menunjukkan perlunya evaluasi lebih lanjut terhadap kualitas
dataset, hubungan fitur dengan target, dan pengembangan fitur.

## Teknologi dan Library

-   Python 3.10 atau 3.11
-   Jupyter Notebook / Google Colab
-   NumPy
-   Pandas
-   Matplotlib
-   Seaborn
-   Scikit-learn
-   TensorFlow / Keras

## Menjalankan Proyek

1.  Clone repository:

    ``` bash
    git clone https://github.com/TakeruNojima/dataScience.git
    cd dataScience
    ```

2.  Buat dan aktifkan virtual environment (opsional):

    ``` bash
    python -m venv .venv
    ```

    Windows:

    ``` bash
    .venv\Scripts\activate
    ```

    Linux/macOS:

    ``` bash
    source .venv/bin/activate
    ```

3.  Install library yang dibutuhkan. Jika repository menyediakan
    `requirements.txt`, jalankan:

    ``` bash
    pip install -r requirements.txt
    ```

    Jika belum tersedia, install library utama:

    ``` bash
    pip install numpy pandas matplotlib seaborn scikit-learn tensorflow jupyter
    ```

4.  Letakkan dataset `flood_risk_dataset_india.csv` pada folder dataset
    sesuai path yang digunakan di notebook.

5.  Buka Jupyter Notebook:

    ``` bash
    jupyter notebook
    ```

6.  Jalankan notebook secara berurutan dari tahap eksplorasi data,
    preprocessing, pemodelan, hingga evaluasi. Sesuaikan path dataset
    jika struktur folder berbeda.

## Struktur Repository

Struktur berikut merupakan contoh pengorganisasian file. Sesuaikan nama
folder dan notebook dengan isi repository yang sebenarnya.

``` text
dataScience/
├── dataset/
│   └── flood_risk_dataset_india.csv
├── notebooks/
│   ├── 01_learning_problem_eda.ipynb
│   ├── 02_data_preparation.ipynb
│   ├── 03_model_design_baseline_ml.ipynb
│   ├── 04_tuning_advance_ml.ipynb
│   ├── 05_deep_learning_optimization.ipynb
│   └── 06_evaluation_comparison.ipynb
├── model_comparison.png
├── requirements.txt
└── README.md
```

## Batasan Proyek dan Pengembangan Selanjutnya

Performa seluruh model masih rendah. Beberapa pengembangan yang dapat
dilakukan: - Menggunakan data banjir yang lebih representatif dan
memiliki hubungan yang lebih kuat antara fitur dan target. - Melakukan
audit korelasi serta distribusi fitur terhadap target. - Mencoba feature
engineering, termasuk fitur interaksi hidrologi dan informasi spasial. -
Melakukan hyperparameter tuning lanjutan dengan validasi yang
konsisten. - Menguji model pada data dari periode atau wilayah lain
sebelum mempertimbangkan penerapan nyata.

## Anggota Kelompok

  Nama                     NIM
  ------------------------ -----------
  Takeru Putra Nojima      244311029
  Satrio Yunan Wicaksono   244311027

## Referensi

-   [Flood Risk Dataset in India --
    Kaggle](https://www.kaggle.com/datasets/s3programmer/flood-risk-in-india)
-   Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*.
    MIT Press.
-   [United Nations -- Sustainable Development
    Goals](https://sdgs.un.org/goals)
