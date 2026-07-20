# Dashboard Streamlit Analisis Sentimen DPR

Website ini dibuat untuk menampilkan komentar hasil prediksi sentimen dari penelitian analisis sentimen isu **"Bubarkan DPR"** menggunakan **SVM RBF** dan **Multinomial Naive Bayes**.

## Fitur

1. Dashboard ringkasan total komentar, jumlah positive, jumlah negative, dan akurasi.
2. Grafik distribusi sentimen dalam bentuk bar chart dan pie chart.
3. Tabel komentar hasil prediksi.
4. Filter berdasarkan model, sentimen, kata kunci, dan status benar/salah.
5. Tampilan contoh komentar positive dan negative.
6. Evaluasi model: accuracy, classification report, dan confusion matrix.
7. Prediksi komentar baru jika menggunakan mode latih model dari data berlabel.

## Format CSV yang Disarankan

Gunakan file hasil dari notebook:

```text
hasil_prediksi_sentimen.csv
```

Kolom yang dapat dibaca aplikasi:

| Kolom dari Notebook | Dibaca Aplikasi Sebagai |
|---|---|
| stopword removal / komentar / comment / text | komentar |
| actual / label_aktual / sentimen | label_aktual |
| predicted_svm / prediksi_svm | prediksi_svm |
| predicted_nb / prediksi_nb | prediksi_nb |

## Cara Menjalankan

Install library:

```bash
pip install -r requirements.txt
```

Jalankan aplikasi:

```bash
streamlit run app.py
```

Setelah terbuka di browser, upload file CSV hasil prediksi dari notebook.

## Catatan

Jika ingin menggunakan fitur prediksi komentar baru, pilih mode:

```text
Upload data berlabel lalu latih model
```

CSV harus memiliki kolom teks dan label, misalnya:

- `stopword removal`
- `sentimen`

Model yang dilatih di aplikasi mengikuti skenario penelitian:

- TF-IDF `max_features=3000`, `ngram_range=(1,1)`
- SMOTE `random_state=42`, `k_neighbors=3`
- SVM RBF `C=10`, `gamma=0.1`, `class_weight='balanced'`
- Multinomial Naive Bayes `alpha=1.0`
# Dashboard-stremlit-
