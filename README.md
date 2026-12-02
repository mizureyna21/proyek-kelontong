# SPK Restock & Prediksi Perputaran Barang Toko Kelontong

Proyek Akhir (Software) mata kuliah Kecerdasan Buatan. Aplikasi web berbasis **Python + Streamlit** yang membantu
pemilik toko kelontong menentukan barang yang perlu di-restock lebih dulu.

Sistem memakai **dua algoritma** yang saling terhubung (C4.5 → SAW):
- **C4.5 (Decision Tree, entropy)** memprediksi apakah barang akan **Laris / Tidak Laris** pada periode terdekat.
- **SAW (Simple Additive Weighting)** meranking prioritas restock. Probabilitas "Laris" dari C4.5 menjadi kriteria **C6**.

## Fitur
- Data dummy realistis (20 barang, 300 baris penjualan mingguan, harga dalam Rupiah), dibuat ulang otomatis jika CSV hilang.
- Kelola data barang: tambah barang, edit stok langsung di tabel, simpan ke CSV.
- Riwayat penjualan dengan filter per barang dan periode, plus grafik.
- Klasifikasi C4.5: akurasi, presisi, recall, F1, confusion matrix, visualisasi pohon keputusan,
  aturan keputusan IF-THEN (`export_text`), feature importance (tabel + grafik), serta perhitungan manual
  entropy, information gain, dan gain ratio di node akar.
- Ranking SAW transparan per langkah (X → R → V → ranking), bobot bisa diubah lewat slider, unduh CSV.
- Rekomendasi akhir otomatis, misalnya: *"Prioritaskan restock Mie Instan, Kopi Sachet, dan Beras 5kg."*

## Struktur Folder
```
proyek-kelontong/
├── app.py               # aplikasi Streamlit (7 halaman)
├── generate_data.py     # pembuat data dummy (seed 42)
├── data_barang.csv      # 20 barang
├── data_penjualan.csv   # 300 baris riwayat penjualan mingguan
├── requirements.txt
└── README.md
```

## Instalasi & Menjalankan (Windows)
1. Pasang Python 3.10 atau lebih baru dari https://www.python.org (centang *Add Python to PATH*).
2. Buka PowerShell di folder `proyek-kelontong`, lalu:
   ```powershell
   py -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. (Opsional) Buat ulang data dummy:
   ```powershell
   python generate_data.py
   ```
4. Jalankan aplikasi:
   ```powershell
   streamlit run app.py
   ```
   Browser akan terbuka di http://localhost:8501.

## Deploy ke Streamlit Community Cloud
1. Buat repository baru di GitHub, lalu unggah seluruh isi folder `proyek-kelontong` (tanpa folder `.venv`).
   ```powershell
   git init
   git add app.py generate_data.py data_barang.csv data_penjualan.csv requirements.txt README.md
   git commit -m "SPK restock toko kelontong"
   git branch -M main
   git remote add origin https://github.com/<username>/<nama-repo>.git
   git push -u origin main
   ```
2. Buka https://share.streamlit.io dan masuk dengan akun GitHub.
3. Klik **Create app** → **Deploy a public app from GitHub**.
4. Pilih repository, branch `main`, dan *Main file path* `app.py`.
5. Klik **Deploy**. Streamlit Cloud otomatis memasang library dari `requirements.txt`.
6. Setelah selesai, aplikasi mendapat alamat `https://<nama-app>.streamlit.app` yang bisa dibagikan.

> Catatan: di Streamlit Cloud, perubahan yang disimpan ke CSV hanya bertahan sampai aplikasi di-restart.

## Penjelasan Singkat Algoritma

### C4.5
Pohon keputusan dibangun dengan memilih atribut yang paling mengurangi ketidakmurnian data:
- `Entropy(S) = -Σ pᵢ log₂ pᵢ`
- `Gain(S, A) = Entropy(S) - Σ (|Sᵥ| / |S|) · Entropy(Sᵥ)`
- C4.5 memakai `Gain Ratio = Gain / SplitInfo` agar tidak bias pada atribut yang nilainya banyak.

scikit-learn memakai algoritma CART; dengan `criterion="entropy"` pemilihan split berbasis information gain,
sehingga dipakai sebagai pendekatan C4.5. Fitur: kategori, harga_jual, margin, periode, stok_awal.
Label: **Laris** jika `jumlah_terjual >= median`, selain itu **Tidak Laris**. Data dibagi 80:20 (random_state=42).

### SAW
| Kode | Kriteria | Tipe | Bobot |
|---|---|---|---|
| C1 | Rata-rata penjualan per minggu | Benefit | 0,30 |
| C2 | Sisa stok | Cost | 0,25 |
| C3 | Margin keuntungan | Benefit | 0,15 |
| C4 | Daya tahan barang (hari) | Benefit | 0,10 |
| C5 | Harga beli | Cost | 0,10 |
| C6 | Skor prediksi laris (C4.5) | Benefit | 0,10 |

1. Matriks keputusan X.
2. Normalisasi: benefit `r = x / max`, cost `r = min / x`.
3. Nilai preferensi `V = Σ wⱼ · rᵢⱼ`.
4. Urutkan V: 3 teratas **Prioritas Tinggi**, sampai setengah daftar **Sedang**, sisanya **Rendah**.
