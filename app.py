"""
SPK Restock & Prediksi Perputaran Barang Toko Kelontong
Proyek Akhir (Software) - Mata Kuliah Kecerdasan Buatan

Dua algoritma:
  - C4.5 (Decision Tree, kriteria entropy)  -> klasifikasi Laris / Tidak Laris
  - SAW (Simple Additive Weighting)          -> ranking prioritas restock
Hasil klasifikasi C4.5 dipakai sebagai kriteria C6 di SAW.

Jalankan:  streamlit run app.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

import generate_data

# ---------------------------------------------------------------------------
# KONSTANTA
# ---------------------------------------------------------------------------
DIR = Path(__file__).parent
FILE_BARANG = DIR / "data_barang.csv"
FILE_PENJUALAN = DIR / "data_penjualan.csv"

KOLOM_BARANG = ["id_barang", "nama_barang", "kategori", "harga_beli", "harga_jual",
                "stok_saat_ini", "daya_tahan_hari", "nama_supplier"]
KOLOM_PENJUALAN = ["id_barang", "minggu_ke", "periode", "jumlah_terjual", "stok_awal"]
NUMERIK_BARANG = ["harga_beli", "harga_jual", "stok_saat_ini", "daya_tahan_hari"]
NUMERIK_PENJUALAN = ["minggu_ke", "jumlah_terjual", "stok_awal"]

PERIODE = ["Weekday", "Weekend", "Tanggal Gajian"]
LABEL = ["Laris", "Tidak Laris"]
FITUR_NUM = ["harga_jual", "margin", "stok_awal"]

# (kode, nama kriteria, tipe, bobot default)
KRITERIA = [
    ("C1", "Rata-rata penjualan per minggu", "benefit", 0.30),
    ("C2", "Sisa stok", "cost", 0.25),
    ("C3", "Margin keuntungan", "benefit", 0.15),
    ("C4", "Daya tahan barang (hari)", "benefit", 0.10),
    ("C5", "Harga beli", "cost", 0.10),
    ("C6", "Skor prediksi laris", "benefit", 0.10),
]

st.set_page_config(page_title="SPK Restock Toko Kelontong", page_icon="🛒", layout="wide")


# ---------------------------------------------------------------------------
# UTILITAS
# ---------------------------------------------------------------------------
def rupiah(x):
    """12500 -> 'Rp 12.500'"""
    return f"Rp {x:,.0f}".replace(",", ".")


def gabung_kata(daftar):
    """['A','B','C'] -> 'A, B, dan C'"""
    if len(daftar) <= 1:
        return "".join(daftar)
    return ", ".join(daftar[:-1]) + " dan " + daftar[-1] if len(daftar) == 2 else \
        ", ".join(daftar[:-1]) + ", dan " + daftar[-1]


def muat_csv(path, kolom, numerik):
    """Membaca CSV, memeriksa kolom wajib, dan menangani nilai kosong."""
    df = pd.read_csv(path)
    hilang = [k for k in kolom if k not in df.columns]
    if hilang:
        st.error(f"File **{path.name}** tidak memiliki kolom: {', '.join(hilang)}. "
                 f"Hapus file tersebut lalu muat ulang halaman agar data dummy dibuat ulang.")
        st.stop()
    df = df[kolom].copy()
    kosong = int(df.isna().sum().sum())
    for k in numerik:
        df[k] = pd.to_numeric(df[k], errors="coerce")
    kosong_baru = int(df[numerik].isna().sum().sum())
    df[numerik] = df[numerik].fillna(0)
    teks = [k for k in kolom if k not in numerik]
    df[teks] = df[teks].fillna("-").astype(str)
    if kosong or kosong_baru:
        st.sidebar.warning(f"{path.name}: {max(kosong, kosong_baru)} sel kosong/tidak valid diisi otomatis.")
    return df


def simpan_barang():
    st.session_state.barang.to_csv(FILE_BARANG, index=False)


def inisialisasi_data():
    """CSV tidak ada -> dibuat otomatis. Data disimpan di session_state agar bisa diedit."""
    if not FILE_BARANG.exists() or not FILE_PENJUALAN.exists():
        generate_data.main(DIR, timpa=False)
        st.toast("File CSV belum ada, data dummy dibuat otomatis.")
    if "barang" not in st.session_state:
        st.session_state.barang = muat_csv(FILE_BARANG, KOLOM_BARANG, NUMERIK_BARANG)
    if "penjualan" not in st.session_state:
        df = muat_csv(FILE_PENJUALAN, KOLOM_PENJUALAN, NUMERIK_PENJUALAN)
        tidak_valid = ~df["periode"].isin(PERIODE)
        if tidak_valid.any():
            st.sidebar.warning(f"{int(tidak_valid.sum())} baris penjualan dengan periode tidak dikenal diabaikan.")
        st.session_state.penjualan = df[~tidak_valid].reset_index(drop=True)


# ---------------------------------------------------------------------------
# MODUL 1: KLASIFIKASI C4.5
# ---------------------------------------------------------------------------
def buat_dataset(barang, penjualan):
    """Gabungkan penjualan + barang, hitung margin, dan beri label Laris/Tidak Laris."""
    df = penjualan.merge(barang, on="id_barang", how="inner")
    df["margin"] = df["harga_jual"] - df["harga_beli"]
    # Label: Laris jika jumlah_terjual >= median seluruh data
    median = df["jumlah_terjual"].median()
    df["label"] = np.where(df["jumlah_terjual"] >= median, "Laris", "Tidak Laris")
    return df, median


def fitur_dt(df, kolom=None):
    """Fitur untuk Decision Tree: kategori & periode di-one-hot agar pohon mudah dibaca."""
    X = pd.get_dummies(df[["kategori", "periode"] + FITUR_NUM], columns=["kategori", "periode"], dtype=int)
    return X if kolom is None else X.reindex(columns=kolom, fill_value=0)


@st.cache_data(show_spinner="Melatih model C4.5...")
def latih_model(barang, penjualan):
    df, median = buat_dataset(barang, penjualan)
    if len(df) < 10 or df["label"].nunique() < 2:
        return None

    # Langkah 1: bagi data latih/uji 80:20
    train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])

    # Langkah 2: latih C4.5 (DecisionTree dengan entropy sebagai ukuran impurity)
    X_train_dt = fitur_dt(train)
    dt = DecisionTreeClassifier(criterion="entropy", max_depth=4, min_samples_leaf=5, random_state=42)
    dt.fit(X_train_dt, train["label"])

    # Langkah 3: evaluasi di data uji
    y, pred = test["label"], dt.predict(fitur_dt(test, X_train_dt.columns))
    evaluasi = {
        "Akurasi": accuracy_score(y, pred),
        "Presisi": precision_score(y, pred, pos_label="Laris", zero_division=0),
        "Recall": recall_score(y, pred, pos_label="Laris", zero_division=0),
        "F1-Score": f1_score(y, pred, pos_label="Laris", zero_division=0),
    }
    return {"df": df, "train": train, "test": test, "median": median, "dt": dt,
            "kolom_dt": list(X_train_dt.columns), "evaluasi": evaluasi,
            "cm": confusion_matrix(y, pred, labels=LABEL)}


def prediksi_barang(barang, penjualan, model, periode):
    """Prediksi Laris/Tidak Laris tiap barang untuk periode berikutnya.
    stok_awal = rata-rata stok_awal historis barang (kondisi stok normal);
    barang baru tanpa riwayat memakai stok_saat_ini."""
    df = barang.copy()
    df["margin"] = df["harga_jual"] - df["harga_beli"]
    df["periode"] = periode
    rata_stok = penjualan.groupby("id_barang")["stok_awal"].mean()
    df["stok_awal"] = df["id_barang"].map(rata_stok).fillna(df["stok_saat_ini"])

    dt = model["dt"]
    X = fitur_dt(df, model["kolom_dt"])
    idx_laris = list(dt.classes_).index("Laris")
    df["prob_laris"] = dt.predict_proba(X)[:, idx_laris]
    df["prediksi_c45"] = dt.predict(X)
    return df


def entropy(label):
    """Entropy(S) = - sum p_i * log2(p_i)"""
    p = label.value_counts(normalize=True)
    return float(-(p * np.log2(p)).sum())


def kelompok_split(df, fitur):
    """Fitur kategorik dipecah per nilai; fitur numerik dipecah biner di median (<= / >)."""
    if fitur in FITUR_NUM:
        m = df[fitur].median()
        return np.where(df[fitur] <= m, f"<= {m:,.0f}", f"> {m:,.0f}")
    return df[fitur]


def information_gain(df, fitur):
    """Gain(S,A) = Entropy(S) - sum(|Sv|/|S| * Entropy(Sv)); C4.5 memakai Gain Ratio = Gain / SplitInfo."""
    n = len(df)
    h_awal = entropy(df["label"])
    h_sisa, split_info = 0.0, 0.0
    for _, g in df.groupby(kelompok_split(df, fitur)):
        p = len(g) / n
        h_sisa += p * entropy(g["label"])
        split_info -= p * np.log2(p)
    gain = h_awal - h_sisa
    return gain, split_info, (gain / split_info if split_info > 0 else 0.0)


# ---------------------------------------------------------------------------
# MODUL 2: SAW
# ---------------------------------------------------------------------------
def hitung_saw(barang, penjualan, prediksi, bobot, mode_c6):
    """Mengembalikan (X, R, hasil). Semua langkah dipisah agar bisa ditampilkan."""
    # Langkah 1: matriks keputusan X
    rata_jual = penjualan.groupby("id_barang")["jumlah_terjual"].mean()
    skor_c6 = prediksi["prob_laris"] if mode_c6 == "Probabilitas" else \
        (prediksi["prediksi_c45"] == "Laris").astype(float)
    X = pd.DataFrame({
        "C1": barang["id_barang"].map(rata_jual).fillna(0).values,
        "C2": barang["stok_saat_ini"].values,
        "C3": (barang["harga_jual"] - barang["harga_beli"]).values,
        "C4": barang["daya_tahan_hari"].values,
        "C5": barang["harga_beli"].values,
        "C6": skor_c6.values,
    }, index=barang["nama_barang"].values).astype(float)

    # Langkah 2: normalisasi R (benefit = x/max, cost = min/x), aman dari pembagian nol
    R = pd.DataFrame(index=X.index)
    for kode, _, tipe, _ in KRITERIA:
        x = X[kode]
        if tipe == "benefit":
            maks = x.max()
            R[kode] = x / maks if maks > 0 else 0.0
        else:
            minimum = x[x > 0].min() if (x > 0).any() else 0.0
            # x = 0 berarti nilai cost terbaik (mis. stok habis) -> r = 1
            R[kode] = np.where(x > 0, minimum / x.where(x > 0, 1.0), 1.0)

    # Langkah 3: nilai preferensi V = sum(w_j * r_ij)
    w = pd.Series(bobot)
    terbobot = R * w
    hasil = pd.DataFrame({"Nilai V": terbobot.sum(axis=1)})

    # Langkah 4: ranking dan kategori prioritas
    hasil["Ranking"] = hasil["Nilai V"].rank(ascending=False, method="min").astype(int)
    batas_sedang = max(3, len(hasil) // 2)
    hasil["Prioritas"] = np.select(
        [hasil["Ranking"] <= 3, hasil["Ranking"] <= batas_sedang],
        ["Prioritas Tinggi", "Prioritas Sedang"], "Prioritas Rendah")
    hasil = hasil.sort_values("Ranking")
    return X, R, terbobot, hasil


# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------
def sidebar():
    st.sidebar.title("🛒 SPK Restock")
    halaman = st.sidebar.radio("Menu", [
        "Beranda", "Data Barang", "Data Penjualan", "Klasifikasi C4.5",
        "Ranking SAW", "Rekomendasi Akhir", "Tentang & Panduan"])

    with st.sidebar.expander("⚙️ Pengaturan Prediksi", expanded=False):
        periode = st.selectbox("Periode terdekat yang diprediksi", PERIODE, key="periode_prediksi")
        mode_c6 = st.radio("Skor C6 (prediksi laris)", ["Probabilitas", "Biner (Laris=1, Tidak=0)"],
                           key="mode_c6", help="Probabilitas = peluang 'Laris' dari C4.5.")

    with st.sidebar.expander("⚖️ Bobot Kriteria SAW", expanded=halaman == "Ranking SAW"):
        mentah = {kode: st.slider(f"{kode} - {nama} ({tipe})", 0.0, 1.0, b, 0.05, key=f"w_{kode}")
                  for kode, nama, tipe, b in KRITERIA}
        total = sum(mentah.values())
        if total == 0:
            st.warning("Semua bobot 0, dipakai bobot default.")
            mentah = {k: b for k, _, _, b in KRITERIA}
            total = 1.0
        bobot = {k: v / total for k, v in mentah.items()}
        st.caption(f"Total sebelum normalisasi: {total:.2f} → dinormalisasi jadi 1")
    return halaman, periode, "Probabilitas" if mode_c6 == "Probabilitas" else "Biner", bobot


# ---------------------------------------------------------------------------
# HALAMAN
# ---------------------------------------------------------------------------
def halaman_beranda():
    st.title("🛒 SPK Restock & Prediksi Perputaran Barang Toko Kelontong")
    st.write("Sistem Pendukung Keputusan untuk membantu pemilik toko kelontong menentukan **barang mana "
             "yang perlu di-restock lebih dulu**. Sistem memakai **dua algoritma** yang saling terhubung: "
             "**C4.5** memprediksi barang Laris / Tidak Laris, lalu probabilitas \"Laris\" dari C4.5 menjadi "
             "kriteria C6 pada **SAW** yang meranking prioritas restock (C4.5 → SAW).")

    barang, penjualan = st.session_state.barang, st.session_state.penjualan
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah barang", len(barang))
    c2.metric("Data penjualan", f"{len(penjualan)} baris")
    c3.metric("Jumlah minggu", int(penjualan["minggu_ke"].nunique()))
    c4.metric("Nilai stok (harga beli)", rupiah((barang["harga_beli"] * barang["stok_saat_ini"]).sum()))

    st.subheader("Alur Sistem")
    st.graphviz_chart("""
    digraph {
        rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef3fb", fontname="Arial"];
        A [label="Data Barang\\n& Penjualan"]; B [label="Praproses\\n(margin, label median)"];
        C [label="Klasifikasi C4.5\\n(Decision Tree, entropy)"]; D [label="Prediksi Laris\\nper barang"];
        E [label="SAW\\n(C1..C6, C6 = skor laris)"]; F [label="Ranking &\\nRekomendasi Restock"];
        A -> B -> C -> D -> E -> F; A -> E;
    }""")
    st.info("Mulai dari menu **Data Barang** untuk memperbarui stok, lalu lihat **Rekomendasi Akhir**.")


def halaman_data_barang():
    st.title("📦 Data Barang")
    tab1, tab2, tab3 = st.tabs(["Tabel Data", "Tambah Barang", "Edit Stok"])
    barang = st.session_state.barang

    with tab1:
        tampil = barang.copy()
        for k in ["harga_beli", "harga_jual"]:
            tampil[k] = tampil[k].map(rupiah)
        st.dataframe(tampil, hide_index=True, width="stretch")

    with tab2:
        with st.form("form_tambah", clear_on_submit=True):
            a, b = st.columns(2)
            nama = a.text_input("Nama barang")
            kategori = b.selectbox("Kategori", sorted(barang["kategori"].unique()))
            harga_beli = a.number_input("Harga beli (Rp)", min_value=0, step=500)
            harga_jual = b.number_input("Harga jual (Rp)", min_value=0, step=500)
            stok = a.number_input("Stok saat ini", min_value=0, step=1)
            tahan = b.number_input("Daya tahan (hari)", min_value=1, step=1, value=180)
            supplier = st.text_input("Nama supplier")
            kirim = st.form_submit_button("Tambah Barang", type="primary")
        if kirim:
            nama = nama.strip()
            if not nama:
                st.error("Nama barang wajib diisi.")
            elif nama.lower() in barang["nama_barang"].str.lower().values:
                st.error(f"Barang '{nama}' sudah ada.")
            elif harga_beli <= 0 or harga_jual <= harga_beli:
                st.error("Harga beli harus > 0 dan harga jual harus lebih besar dari harga beli.")
            else:
                nomor = barang["id_barang"].str.extract(r"(\d+)")[0].astype(float).max()
                baru = {"id_barang": f"B{int(np.nan_to_num(nomor)) + 1:02d}", "nama_barang": nama,
                        "kategori": kategori, "harga_beli": harga_beli, "harga_jual": harga_jual,
                        "stok_saat_ini": stok, "daya_tahan_hari": tahan, "nama_supplier": supplier.strip() or "-"}
                st.session_state.barang = pd.concat([barang, pd.DataFrame([baru])], ignore_index=True)
                simpan_barang()
                st.success(f"Barang '{nama}' ditambahkan dan disimpan ke {FILE_BARANG.name}.")
                st.rerun()

    with tab3:
        st.caption("Ubah kolom **stok_saat_ini** langsung di tabel, lalu klik Simpan.")
        hasil_edit = st.data_editor(
            barang, hide_index=True, width="stretch", key="editor_stok",
            disabled=[k for k in KOLOM_BARANG if k != "stok_saat_ini"],
            column_config={
                "stok_saat_ini": st.column_config.NumberColumn("stok_saat_ini", min_value=0, step=1, required=True),
                "harga_beli": st.column_config.NumberColumn(format="Rp %d"),
                "harga_jual": st.column_config.NumberColumn(format="Rp %d"),
            })
        if st.button("💾 Simpan Perubahan Stok ke CSV", type="primary"):
            hasil_edit["stok_saat_ini"] = pd.to_numeric(hasil_edit["stok_saat_ini"], errors="coerce").fillna(0).clip(lower=0)
            st.session_state.barang = hasil_edit.reset_index(drop=True)
            simpan_barang()
            st.success("Stok berhasil disimpan.")


def halaman_data_penjualan():
    st.title("📈 Data Penjualan")
    barang, penjualan = st.session_state.barang, st.session_state.penjualan
    df = penjualan.merge(barang[["id_barang", "nama_barang"]], on="id_barang", how="left")

    a, b = st.columns([2, 1])
    pilih = a.multiselect("Filter barang", barang["nama_barang"].tolist())
    periode = b.multiselect("Filter periode", PERIODE, default=PERIODE)
    if pilih:
        df = df[df["nama_barang"].isin(pilih)]
    df = df[df["periode"].isin(periode)]

    st.caption(f"Menampilkan {len(df)} baris.")
    st.dataframe(df[["id_barang", "nama_barang", "minggu_ke", "periode", "jumlah_terjual", "stok_awal"]],
                 hide_index=True, width="stretch", height=350)

    if df.empty:
        st.warning("Tidak ada data untuk filter ini.")
        return
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Rata-rata terjual per periode")
        st.bar_chart(df.groupby("periode")["jumlah_terjual"].mean().reindex(PERIODE).dropna())
    with c2:
        st.subheader("Tren penjualan mingguan")
        st.line_chart(df.pivot_table(index="minggu_ke", columns="nama_barang", values="jumlah_terjual",
                                     aggfunc="sum") if pilih else df.groupby("minggu_ke")["jumlah_terjual"].sum())


def gambar_confusion_matrix(cm, judul):
    fig, ax = plt.subplots(figsize=(4, 3.4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], LABEL)
    ax.set_yticks([0, 1], LABEL)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title(judul, fontsize=10)
    fig.tight_layout()
    return fig


def halaman_klasifikasi(model, prediksi, periode):
    st.title("🌳 Klasifikasi C4.5: Laris / Tidak Laris")
    st.info("**Catatan:** Implementasi C4.5 memakai `DecisionTreeClassifier(criterion='entropy')` dari "
            "scikit-learn (pendekatan C4.5). scikit-learn sebenarnya memakai algoritma CART yang selalu membuat "
            "split biner dan tidak memakai gain ratio maupun pruning pesimistik seperti C4.5 asli; perhitungan "
            "gain ratio ditampilkan manual di tab *Entropy & Information Gain*.")

    df, train, dt = model["df"], model["train"], model["dt"]
    tabs = st.tabs(["Dataset", "Evaluasi Model", "Pohon Keputusan", "Aturan Keputusan", "Feature Importance",
                    "Entropy & Information Gain", "Prediksi per Barang"])

    with tabs[0]:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total data", len(df))
        c2.metric("Data latih / uji", f"{len(train)} / {len(model['test'])}")
        c3.metric("Median jumlah_terjual (batas Laris)", f"{model['median']:.0f}")
        st.write("Fitur: **kategori, harga_jual, margin, periode, stok_awal**. "
                 "Label: **Laris** jika `jumlah_terjual >= median`, selain itu **Tidak Laris**.")
        st.dataframe(df[["nama_barang", "kategori", "harga_jual", "margin", "periode", "stok_awal",
                         "jumlah_terjual", "label"]], hide_index=True, width="stretch", height=300)
        st.bar_chart(df["label"].value_counts())

    with tabs[1]:
        st.subheader(f"Performa C4.5 pada data uji ({len(model['test'])} baris)")
        cols = st.columns(4)
        for col, (nama, nilai) in zip(cols, model["evaluasi"].items()):
            col.metric(nama, f"{nilai:.2%}")
        kiri, _ = st.columns([1, 1])
        with kiri:
            fig = gambar_confusion_matrix(model["cm"], "Confusion Matrix - C4.5")
            st.pyplot(fig)
            plt.close(fig)

    with tabs[2]:
        st.caption(f"Kedalaman pohon: {dt.get_depth()} | Jumlah daun: {dt.get_n_leaves()} "
                   "(dibatasi max_depth=4 agar mudah dibaca). Fitur one-hot dibaca: `kategori_Sembako <= 0.5` "
                   "artinya *bukan Sembako* (cabang kiri = True).")
        # Ukuran kanvas mengikuti jumlah daun agar teks node tetap terbaca
        fig, ax = plt.subplots(figsize=(max(10, 2.6 * dt.get_n_leaves()), 2.2 * (dt.get_depth() + 1)))
        plot_tree(dt, feature_names=model["kolom_dt"], class_names=list(dt.classes_), filled=True,
                  rounded=True, fontsize=10, impurity=True, proportion=False, ax=ax)
        st.pyplot(fig)
        plt.close(fig)

    with tabs[3]:
        st.write("Aturan keputusan (IF-THEN) hasil `export_text`. Setiap jalur dari akar ke daun adalah satu aturan.")
        st.code(export_text(dt, feature_names=model["kolom_dt"], class_names=list(dt.classes_),
                            show_weights=True), language="text")

    with tabs[4]:
        st.write("Feature importance = total pengurangan entropy (information gain berbobot) yang disumbangkan "
                 "tiap fitur di seluruh pohon. Fitur bernilai 0 tidak dipakai pohon.")
        imp = pd.Series(dt.feature_importances_, index=model["kolom_dt"], name="Importance") \
            .sort_values(ascending=False)
        a, b = st.columns([1, 2])
        a.dataframe(imp.rename_axis("Fitur").to_frame().style.format("{:.4f}"), width="stretch")
        b.bar_chart(imp[imp > 0], horizontal=True)

    with tabs[5]:
        st.write("Perhitungan manual **satu langkah split** (simpul akar) pada data latih. "
                 "Fitur numerik dipecah dua di nilai median.")
        h = entropy(train["label"])
        n_laris = int((train["label"] == "Laris").sum())
        st.latex(rf"Entropy(S) = -\tfrac{{{n_laris}}}{{{len(train)}}}\log_2\tfrac{{{n_laris}}}{{{len(train)}}}"
                 rf" - \tfrac{{{len(train) - n_laris}}}{{{len(train)}}}\log_2\tfrac{{{len(train) - n_laris}}}"
                 rf"{{{len(train)}}} = {h:.4f}")
        baris = []
        for f in ["kategori", "periode"] + FITUR_NUM:
            gain, si, gr = information_gain(train, f)
            baris.append({"Fitur": f, "Information Gain": gain, "Split Info": si, "Gain Ratio (C4.5)": gr})
        tabel_ig = pd.DataFrame(baris).sort_values("Gain Ratio (C4.5)", ascending=False)
        st.dataframe(tabel_ig.style.format({c: "{:.4f}" for c in tabel_ig.columns if c != "Fitur"}),
                     hide_index=True, width="stretch")
        terbaik = tabel_ig.iloc[0]["Fitur"]
        st.success(f"Menurut Gain Ratio (C4.5), atribut terbaik untuk split pertama adalah **{terbaik}**.")

        f = st.selectbox("Rincian entropy per nilai fitur", ["kategori", "periode"] + FITUR_NUM)
        grup = train.groupby(kelompok_split(train, f))["label"]
        rinci = pd.DataFrame({
            "Jumlah": grup.size(),
            "Laris": grup.apply(lambda s: int((s == "Laris").sum())),
            "Tidak Laris": grup.apply(lambda s: int((s == "Tidak Laris").sum())),
            "Entropy": grup.apply(entropy),
        })
        st.dataframe(rinci.style.format({"Entropy": "{:.4f}"}), width="stretch")

    with tabs[6]:
        st.write(f"Prediksi untuk periode terdekat: **{periode}** (ubah di sidebar → Pengaturan Prediksi). "
                 "Probabilitas \"Laris\" dari C4.5 ini dipakai sebagai kriteria **C6** di SAW.")
        tampil = prediksi[["id_barang", "nama_barang", "kategori", "prediksi_c45", "prob_laris"]] \
            .rename(columns={"prediksi_c45": "Prediksi C4.5", "prob_laris": "Prob. Laris (C4.5)"})
        st.dataframe(tampil.style.format({"Prob. Laris (C4.5)": "{:.2%}"}), hide_index=True,
                     width="stretch")


def gambar_ranking(hasil):
    warna = {"Prioritas Tinggi": "#d1495b", "Prioritas Sedang": "#edae49", "Prioritas Rendah": "#8d99ae"}
    data = hasil.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, max(4, 0.35 * len(data))))
    ax.barh(data.index, data["Nilai V"], color=data["Prioritas"].map(warna))
    for i, v in enumerate(data["Nilai V"]):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlabel("Nilai preferensi (V)")
    ax.set_xlim(0, data["Nilai V"].max() * 1.12 if data["Nilai V"].max() > 0 else 1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in warna.values()],
              labels=list(warna), loc="lower right", frameon=False)
    fig.tight_layout()
    return fig


def halaman_saw(X, R, terbobot, hasil, bobot):
    st.title("🏆 Ranking Prioritas Restock (SAW)")
    st.subheader("Kriteria dan bobot")
    st.dataframe(pd.DataFrame([{"Kode": k, "Kriteria": n, "Tipe": t.capitalize(), "Bobot default": b,
                                "Bobot dipakai (ternormalisasi)": round(bobot[k], 4)}
                               for k, n, t, b in KRITERIA]), hide_index=True, width="stretch")

    t1, t2, t3, t4 = st.tabs(["1. Matriks Keputusan (X)", "2. Normalisasi (R)", "3. Nilai Preferensi (V)",
                              "4. Ranking Akhir"])
    with t1:
        st.caption("C3 dan C5 dalam Rupiah, C6 = skor prediksi laris dari C4.5.")
        st.dataframe(X.style.format({"C1": "{:.2f}", "C2": "{:.0f}", "C3": rupiah, "C4": "{:.0f}",
                                     "C5": rupiah, "C6": "{:.3f}"}), width="stretch")
    with t2:
        st.latex(r"r_{ij} = \frac{x_{ij}}{\max_i x_{ij}} \;(\text{benefit}) \qquad "
                 r"r_{ij} = \frac{\min_i x_{ij}}{x_{ij}} \;(\text{cost})")
        st.caption("Pembagian dengan nol ditangani: max = 0 → r = 0; untuk cost, x = 0 → r = 1.")
        st.dataframe(R.style.format("{:.4f}"), width="stretch")
    with t3:
        st.latex(r"V_i = \sum_{j=1}^{6} w_j \, r_{ij}")
        tabel = terbobot.copy()
        tabel["V"] = tabel.sum(axis=1)
        st.dataframe(tabel.style.format("{:.4f}"), width="stretch")
    with t4:
        st.dataframe(hasil.style.format({"Nilai V": "{:.4f}"}), width="stretch")
        fig = gambar_ranking(hasil)
        st.pyplot(fig)
        plt.close(fig)
        st.download_button("⬇️ Unduh hasil ranking (CSV)",
                           hasil.rename_axis("nama_barang").to_csv().encode("utf-8"),
                           "ranking_saw.csv", "text/csv")


def halaman_rekomendasi(prediksi, hasil):
    st.title("✅ Rekomendasi Akhir")
    gabung = prediksi.set_index("nama_barang")[["id_barang", "stok_saat_ini", "prediksi_c45", "prob_laris"]] \
        .join(hasil, how="inner").sort_values("Ranking").reset_index() \
        .rename(columns={"index": "nama_barang"})

    tinggi = gabung.loc[gabung["Prioritas"] == "Prioritas Tinggi", "nama_barang"].tolist()
    st.success(f"### Prioritaskan restock {gabung_kata(tinggi)}.")
    tunda = gabung[(gabung["Prioritas"] == "Prioritas Rendah") & (gabung["prediksi_c45"] == "Tidak Laris")]
    if not tunda.empty:
        st.info(f"Restock dapat ditunda untuk {gabung_kata(tunda['nama_barang'].tolist())} "
                "(prioritas rendah dan diprediksi tidak laris).")
    habis = gabung.loc[gabung["stok_saat_ini"] <= 0, "nama_barang"].tolist()
    if habis:
        st.error(f"Stok habis: {gabung_kata(habis)}.")

    tampil = gabung.rename(columns={"nama_barang": "Barang", "stok_saat_ini": "Stok", "prediksi_c45": "Prediksi",
                                    "prob_laris": "Prob. Laris", "Nilai V": "Skor SAW"})
    tampil = tampil[["Ranking", "Barang", "Stok", "Prediksi", "Prob. Laris", "Skor SAW", "Prioritas"]]

    def warnai(v):
        return {"Prioritas Tinggi": "background-color:#f8d7da", "Prioritas Sedang": "background-color:#fff3cd"}.get(v, "")

    st.dataframe(tampil.style.format({"Prob. Laris": "{:.1%}", "Skor SAW": "{:.4f}"}).map(warnai, subset=["Prioritas"]),
                 hide_index=True, width="stretch")
    st.download_button("⬇️ Unduh rekomendasi (CSV)", tampil.to_csv(index=False).encode("utf-8"),
                       "rekomendasi_restock.csv", "text/csv")


def halaman_tentang():
    st.title("ℹ️ Tentang & Panduan")
    st.markdown("""
### Cara pakai
1. **Data Barang** – lihat data, tambah barang baru, dan perbarui stok di tab *Edit Stok* lalu klik *Simpan*.
2. **Data Penjualan** – lihat riwayat penjualan mingguan, filter per barang/periode.
3. **Klasifikasi C4.5** – lihat performa model, pohon keputusan, aturan IF-THEN, feature importance,
   perhitungan entropy/gain ratio, dan prediksi per barang.
   Periode yang diprediksi dapat diubah di sidebar (*Pengaturan Prediksi*).
4. **Ranking SAW** – atur bobot kriteria di sidebar (otomatis dinormalisasi jadi 1) dan lihat tiap langkah perhitungan.
5. **Rekomendasi Akhir** – ringkasan barang yang perlu di-restock lebih dulu.

### C4.5 (Decision Tree)
C4.5 membangun pohon keputusan dengan memilih atribut yang paling "memurnikan" data.
- **Entropy** mengukur ketidakmurnian: `Entropy(S) = -Σ pᵢ log₂ pᵢ`
- **Information Gain**: `Gain(S,A) = Entropy(S) - Σ |Sᵥ|/|S| · Entropy(Sᵥ)`
- C4.5 memakai **Gain Ratio** = Gain / SplitInfo agar tidak bias ke atribut dengan banyak nilai.

Aplikasi ini memakai `DecisionTreeClassifier(criterion="entropy")` dari scikit-learn sebagai pendekatan C4.5.

### SAW (Simple Additive Weighting)
1. Susun matriks keputusan **X** (alternatif × kriteria).
2. Normalisasi: benefit `r = x / max`, cost `r = min / x`.
3. Nilai preferensi `V = Σ wⱼ · rᵢⱼ`.
4. Urutkan V dari terbesar: 3 teratas = **Prioritas Tinggi**.

### Keterkaitan kedua algoritma
Prediksi C4.5 (probabilitas atau label "Laris") menjadi kriteria **C6** di SAW, sehingga barang yang
diprediksi laris mendapat nilai prioritas restock lebih tinggi.

*Data yang dipakai adalah data dummy yang dibuat oleh `generate_data.py` (seed 42).*
""")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    inisialisasi_data()
    halaman, periode, mode_c6, bobot = sidebar()
    barang, penjualan = st.session_state.barang, st.session_state.penjualan

    if halaman == "Beranda":
        return halaman_beranda()
    if halaman == "Data Barang":
        return halaman_data_barang()
    if halaman == "Data Penjualan":
        return halaman_data_penjualan()
    if halaman == "Tentang & Panduan":
        return halaman_tentang()

    if barang.empty:
        st.error("Data barang kosong. Tambahkan barang terlebih dahulu.")
        return
    model = latih_model(barang, penjualan)
    if model is None:
        st.error("Data penjualan terlalu sedikit (minimal 10 baris dengan dua kelas) untuk melatih model.")
        return
    prediksi = prediksi_barang(barang, penjualan, model, periode)

    if halaman == "Klasifikasi C4.5":
        return halaman_klasifikasi(model, prediksi, periode)

    X, R, terbobot, hasil = hitung_saw(barang, penjualan, prediksi, bobot, mode_c6)
    if halaman == "Ranking SAW":
        halaman_saw(X, R, terbobot, hasil, bobot)
    else:
        halaman_rekomendasi(prediksi, hasil)


main()
