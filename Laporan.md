# Laporan UTS Intelegensi Buatan — Kasus 10: Penumpang Titanic

**Nama:** ........................................  
**NIM:** ........................................  
**Kelas:** TIF RP 23B  

## 1. Tujuan dan dataset

Proyek ini menerapkan klasifikasi untuk memprediksi apakah penumpang Titanic selamat (`survived`: Yes/No) berdasarkan kelas penumpang (`class`), jenis kelamin (`sex`), dan kelompok usia (`age`). Dataset kasus pada soal disebut berjumlah 2.201 baris. Dataset CSV resmi dari repository dosen menjadi sumber yang diutamakan. Apabila CSV resmi tidak tersedia, notebook dapat memakai dataset alternatif R `datasets::Titanic` yang berisi tabel frekuensi dan diekspansi menjadi baris penumpang. Sumber dataset yang benar-benar digunakan harus dicatat setelah pengerjaan dijalankan.


## 2. Audit data dan feature engineering

Data diperiksa melalui jumlah baris, nilai kosong, duplikasi, tipe data, dan distribusi target. Kolom `survived` merupakan label sehingga tidak digunakan sebagai fitur. Tiga kolom input (`class`, `sex`, `age`) diperlakukan sebagai kategorik. Baris identik dipertahankan karena setiap baris mewakili penumpang yang berbeda dengan karakteristik yang sama.

Fitur turunan `class_sex_age` dibuat dengan menggabungkan kelas, jenis kelamin, dan kelompok usia. Fitur interaksi ini memungkinkan model menangkap kombinasi karakteristik yang berhubungan dengan survival. Seluruh fitur kategorik diproses dengan One-Hot Encoding. Imputasi modus dan encoding ditempatkan di dalam pipeline supaya fit preprocessing hanya menggunakan data train.


## 3. Model dan evaluasi

Dataset dibagi menjadi 80% data train dan 20% data test dengan stratifikasi target serta `random_state=42`. Dua algoritma dibandingkan, Logistic Regression dan Random Forest. Pemilihan model dilakukan melalui 5-fold Stratified Cross-Validation pada data train menggunakan Macro F1. Test set digunakan satu kali untuk evaluasi akhir.

**Hasil eksperimen (isi setelah notebook dijalankan):**

| Model | Macro F1 CV (mean) | Macro F1 CV (std) |
|---|---:|---:|
| Logistic Regression | (isi hasil run) | (isi hasil run) |
| Random Forest | (isi hasil run) | (isi hasil run) |

| Metrik test model terpilih | Nilai |
|---|---:|
| Model terpilih | (isi hasil run) |
| Accuracy | (isi hasil run) |
| Macro Precision | (isi hasil run) |
| Macro Recall | (isi hasil run) |
| Macro F1 | (isi hasil run) |

Accuracy menunjukkan persentase prediksi benar secara keseluruhan. Macro Precision, Macro Recall, dan Macro F1 menghitung rata-rata antar kelas dengan bobot sama sehingga kelas Yes dan No sama-sama diperhatikan. Confusion matrix dan classification report membantu melihat pola kesalahan pada masing-masing kelas.


## 4. Deployment dan aplikasi

Pipeline lengkap yang mencakup preprocessing dan model disimpan menggunakan Joblib pada `models/titanic_survival.joblib`; metrik disimpan dalam `models/metrics.json`. Aplikasi Streamlit menerima pilihan kelas penumpang, jenis kelamin, dan kelompok usia, lalu menampilkan hasil prediksi, probabilitas tiap kelas, dan metrik evaluasi. Notebook Google Colab disediakan untuk proses training dan menjalankan aplikasi.


## 5. Kesimpulan

Proyek ini menerapkan klasifikasi survival penumpang Titanic menggunakan fitur kategorik dan fitur interaksi kelas-kelamin-usia. Model terbaik ditentukan melalui Macro F1 Cross-Validation pada data train. Kesimpulan akhir mengenai model terpilih dan performa harus ditulis berdasarkan hasil eksperimen aktual setelah notebook dijalankan; nilai metrik tidak diisi dengan perkiraan.
