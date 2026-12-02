"""
generate_data.py
Membuat data dummy toko kelontong: data_barang.csv dan data_penjualan.csv.
Seed tetap (random.seed(42)) supaya hasilnya selalu sama setiap dijalankan.

Jalankan:  python generate_data.py
"""
import random
from pathlib import Path

import pandas as pd

# (nama, kategori, harga_beli, harga_jual, daya_tahan_hari, supplier, rata2_terjual_per_minggu)
# Harga mendekati harga eceran toko kelontong di Indonesia.
# Kolom terakhir hanya dipakai untuk membangkitkan pola penjualan, tidak disimpan ke CSV.
BARANG = [
    ("Beras 5kg",             "Sembako",          68000, 75000,  180, "UD Sumber Pangan",    25),
    ("Minyak Goreng 1L",      "Sembako",          16500, 18500,  365, "UD Sumber Pangan",    30),
    ("Gula Pasir 1kg",        "Sembako",          16000, 18000,  365, "UD Sumber Pangan",    28),
    ("Telur (per kg)",        "Sembako",          27000, 30000,   14, "Peternakan Makmur",   35),
    ("Mie Instan",            "Makanan Instan",    2800,  3500,  240, "CV Indo Grosir",     120),
    ("Kopi Sachet",           "Minuman",           1300,  2000,  365, "CV Indo Grosir",      90),
    ("Teh Celup isi 25",      "Minuman",           5500,  7000,  540, "CV Indo Grosir",      12),
    ("Susu Kental Manis",     "Minuman",          10500, 12500,  365, "CV Indo Grosir",      15),
    ("Sabun Mandi",           "Kebersihan",        3200,  4500, 1095, "Toko Grosir Sejahtera", 14),
    ("Deterjen 800g",         "Kebersihan",       17000, 20000,  730, "Toko Grosir Sejahtera", 10),
    ("Garam 250g",            "Bumbu Dapur",       2500,  3500, 1095, "UD Sumber Pangan",     8),
    ("Tepung Terigu 1kg",     "Sembako",          11000, 13000,  180, "UD Sumber Pangan",    12),
    ("Kecap Manis 135ml",     "Bumbu Dapur",       9000, 11000,  540, "CV Indo Grosir",      10),
    ("Saus Sambal 135ml",     "Bumbu Dapur",       7000,  9000,  365, "CV Indo Grosir",       7),
    ("Air Mineral Galon",     "Minuman",          17000, 20000,   90, "Depot Air Tirta",     20),
    ("Rokok (per bungkus)",   "Rokok",            28000, 31000,  365, "Agen Rokok Jaya",     40),
    ("Gas LPG 3kg",           "Kebutuhan Rumah",  18000, 22000,  730, "Pangkalan LPG Berkah", 18),
    ("Sarden Kaleng",         "Makanan Instan",    9500, 12000,  730, "CV Indo Grosir",       5),
    ("Kerupuk",               "Makanan Ringan",    8000, 10000,   60, "Home Industri Bu Sri", 6),
    ("Permen (per bungkus)",  "Makanan Ringan",    6000,  8000,  365, "CV Indo Grosir",       4),
]

JUMLAH_MINGGU = 15                      # 15 minggu x 20 barang = 300 baris
MINGGU_GAJIAN = {4, 8, 13}              # kira-kira awal bulan
FAKTOR_PERIODE = {"Weekday": 1.0, "Weekend": 1.2, "Tanggal Gajian": 1.5}


def buat_data():
    """Mengembalikan (df_barang, df_penjualan)."""
    random.seed(42)

    barang = []
    for i, (nama, kat, beli, jual, tahan, sup, dasar) in enumerate(BARANG, 1):
        assert jual > beli, f"Harga jual {nama} harus lebih besar dari harga beli"
        barang.append({
            "id_barang": f"B{i:02d}",
            "nama_barang": nama,
            "kategori": kat,
            "harga_beli": beli,
            "harga_jual": jual,
            "stok_saat_ini": random.randint(int(dasar * 0.2), int(dasar * 1.5)),
            "daya_tahan_hari": tahan,
            "nama_supplier": sup,
        })

    penjualan = []
    for minggu in range(1, JUMLAH_MINGGU + 1):
        # Satu periode untuk satu minggu: minggu gajian, sisanya acak Weekday/Weekend
        periode = "Tanggal Gajian" if minggu in MINGGU_GAJIAN else random.choice(["Weekday", "Weekend"])
        for i, item in enumerate(BARANG, 1):
            dasar = item[6]
            stok_awal = round(dasar * random.uniform(1.0, 1.7))
            permintaan = round(dasar * FAKTOR_PERIODE[periode] * random.uniform(0.75, 1.25))
            penjualan.append({
                "id_barang": f"B{i:02d}",
                "minggu_ke": minggu,
                "periode": periode,
                "jumlah_terjual": min(permintaan, stok_awal),  # tidak bisa menjual melebihi stok
                "stok_awal": stok_awal,
            })

    return pd.DataFrame(barang), pd.DataFrame(penjualan)


def main(folder=None, timpa=True):
    """Menulis CSV ke `folder`. Jika timpa=False, hanya file yang belum ada yang ditulis."""
    folder = Path(folder or Path(__file__).parent)
    df_barang, df_penjualan = buat_data()
    for nama, df in [("data_barang.csv", df_barang), ("data_penjualan.csv", df_penjualan)]:
        path = folder / nama
        if timpa or not path.exists():
            df.to_csv(path, index=False)
            print(f"Tersimpan: {path} ({len(df)} baris)")


if __name__ == "__main__":
    main()
