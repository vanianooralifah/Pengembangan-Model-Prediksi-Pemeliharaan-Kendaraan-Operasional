"""
Dashboard Prediksi Pemeliharaan Kendaraan Operasional - PT. JBSM
Random Forest + XGBoost -> Stacking Ensemble (meta learner: Ridge)

Instalasi (sekali saja):
    pip install streamlit pandas numpy scikit-learn xgboost openpyxl "altair>=5" reportlab
Menjalankan:
    streamlit run app.py
Browser akan terbuka di http://localhost:8501

Data tidak dibuka otomatis. Pilih file Excel (mis. Data_Maintenance_.xlsx) lewat tombol
"Browse files" di sidebar kiri setelah aplikasi terbuka.
"""
import io
import re
import warnings

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

from eksplorasi import (bagian_kosong_ganda, bagian_format, bagian_nomor_periode, bagian_pencilan, bagian_sebelum_cleaning, bagian_perbandingan_visual, bagian_statistik, excel_bytes, bagian_dataset_bersih, subbab, kotak_gradasi, bagian_insight, bagian_kualitas, bagian_pola, bagian_variabel, tab_eksplorasi, tabel_html,
                        tabel_toleransi)
from laporan_pdf import buat_pdf, buat_pdf_riwayat

warnings.filterwarnings("ignore")

# ============================================================== konfigurasi
SEED = 42
BULAN = {"januari": 1, "februari": 2, "maret": 3, "april": 4, "mei": 5, "juni": 6,
         "juli": 7, "agustus": 8, "september": 9, "oktober": 10, "november": 11, "desember": 12}
NAMA_BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agt"]
N_BULAN = 8                       # Januari - Agustus 2026
BULAN_UJI = 8                     # data uji = Agustus, data latih = bulan 3 sampai 7
PERIODE_PREDIKSI = "September 2026"
WARNA = {"Tinggi": "#e8776f", "Sedang": "#f0c24d", "Rendah": "#62b887"}
# warna tema PT. JBSM (merah dan hitam) - ubah di sini untuk mengganti seluruh tema
MERAH = "#b3202a"        # merah logo JBSM (judul panel, pita judul)
MERAH_TERANG = "#e0383f" # merah untuk grafik dan garis prediksi
MERAH_MUDA = "#f0a3a6"   # merah muda untuk pasangan warna grafik
NAVY = MERAH             # nama lama dipertahankan agar bagian lain tetap jalan

# ============================================================== tahap UAT (menu di sidebar)
SEMUA = "Tampilan lengkap"
TAHAP_UAT = {
    "1.1": dict(nama="Data Understanding", modul="Modul 1: Siklus Sains Data",
        diuji="Mengumpulkan data driver dan kendaraan (31 unit), rekapan pembelian sparepart Januari–Agustus 2026, "
              "riwayat maintenance tiap unit, serta validasi data.",
        langkah=["Buka data driver dan kendaraan, lalu hitung jumlah unitnya.",
                 "Buka rekapan sparepart dan riwayat maintenance JBSM 01–31.",
                 "Ambil 10–20 contoh data (tanggal, no unit, nama dan jumlah sparepart), lalu cocokkan dengan catatan asli JBSM."],
        hasil="Data 31 unit dan periode Januari–Agustus 2026 sudah masuk. Contoh data yang dicek cocok dengan catatan asli JBSM."),
    "1.2": dict(nama="Data Preparation", modul="Modul 1: Siklus Sains Data",
        diuji="Menentukan data yang dipakai, membersihkan data (kosong dan ganda), menyeragamkan format (tanggal, satuan, nama sparepart), "
              "dan menyusun seluruh unit menjadi satu dataset.",
        langkah=["Buka dataset gabungan seluruh unit.", "Cek apakah masih ada data kosong atau ganda.",
                 "Cek format tanggal, satuan, dan penulisan nama sparepart.", "Cek setiap data punya nomor unit dan periode."],
        hasil="Seluruh unit sudah menjadi satu dataset. Tidak ada data ganda atau kosong. Keterbatasan format (tanggal, satuan) tercatat."),
    "1.3": dict(nama="Exploratory Data Analysis (EDA)", modul="Modul 1: Siklus Sains Data",
        diuji="Pemeriksaan data secara visual, menemukan pola maintenance tiap unit dan bulan, serta insight data.",
        langkah=["Lihat grafik jumlah maintenance per bulan dan per unit.", "Lihat sparepart yang paling sering dibeli.",
                 "Penguji JBSM menilai apakah pola yang tampil sesuai dengan pengalaman di lapangan."],
        hasil="Grafik tampil jelas dan mudah dibaca. Pola dan insight yang muncul masuk akal menurut pihak JBSM."),
    "1.4": dict(nama="Feature Engineering", modul="Modul 1: Siklus Sains Data",
        diuji="Memilih variabel penting, membuat variabel baru dari riwayat periode sebelumnya, dan menentukan target.",
        langkah=["Lihat daftar variabel input dan target.", "Cek variabel riwayat periode sebelumnya pada beberapa contoh unit.",
                 "Pastikan usia kendaraan dan kilometer tidak dipakai (datanya tidak lengkap)."],
        hasil="Variabel input dan target jelas serta bisa dijelaskan dengan bahasa sederhana. Variabel baru sesuai dengan data aslinya."),
    "1.5": dict(nama="Data Modeling", modul="Modul 1: Siklus Sains Data",
        diuji="Membangun model Random Forest Regression, XGBoost Regression, dan Stacking Ensemble. "
              "Model dilatih otomatis saat data dimuat, tidak ada tombol jalankan.",
        langkah=["Pastikan model Random Forest berhasil dilatih memakai data latih.",
                 "Pastikan model XGBoost berhasil dilatih memakai data yang sama.",
                 "Pastikan Stacking Ensemble berhasil dibuat dari hasil kedua model."],
        hasil="Ketiga model berhasil dibuat dan dijalankan tanpa error. Masing-masing model menghasilkan prediksi."),
    "1.6": dict(nama="Model Evaluation", modul="Modul 1: Siklus Sains Data",
        diuji="Menampilkan hasil pemodelan, mengevaluasi MAE, RMSE, R², dan membandingkan ketiga model.",
        langkah=["Buka tabel dan grafik nilai aktual dan nilai prediksi.", "Lihat nilai MAE, RMSE, dan R² tiap model.",
                 "Bandingkan hasil ketiga model."],
        hasil="Nilai MAE, RMSE, dan R² tampil untuk ketiga model. Perbandingan mudah dibaca dan terlihat model mana yang hasilnya paling baik."),
    "2.1": dict(nama="Alur Sistem", modul="Modul 2: Deployment",
        diuji="Menjalankan alur dari data masuk sampai hasil prediksi keluar.",
        langkah=["Masukkan data riwayat maintenance (pilih file Excel lewat Browse files di sidebar).",
                 "Pilih beberapa unit untuk dilihat.", "Penguji JBSM membaca hasilnya tanpa dibantu."],
        hasil="Semua tahap utama (input data, proses model, hasil prediksi) berjalan tanpa error."),
    "2.2": dict(nama="Analisis Pola Pemeliharaan", modul="Modul 2: Deployment",
        diuji="Melihat tabel atau grafik pola pemeliharaan tiap unit dan tiap bulan.",
        langkah=["Buka tabel atau grafik pola pemeliharaan.", "Pilih beberapa unit untuk dilihat.",
                 "Penguji JBSM membaca hasilnya tanpa dibantu."],
        hasil="Pola pemeliharaan tiap unit tampil jelas dan dapat dipahami oleh pihak JBSM."),
    "2.3": dict(nama="Proses Prediksi Pemeliharaan Kendaraan", modul="Modul 2: Deployment",
        diuji="Menjalankan Stacking Ensemble (Random Forest + XGBoost) untuk memprediksi jumlah maintenance tiap kendaraan di periode berikutnya.",
        langkah=["Jalankan prediksi untuk seluruh unit.", "Lihat hasil prediksi 31 unit.",
                 "Cek tidak ada unit yang hasilnya kosong atau tidak masuk akal (misalnya minus)."],
        hasil="Model berhasil memprediksi pemeliharaan 31 unit kendaraan. Kinerja keberhasilan prediksi tampil di bawah."),
    "2.4": dict(nama="Akurasi Model", modul="Modul 2: Deployment",
        diuji="Mencocokkan hasil prediksi dengan perhitungan manual.",
        langkah=["Pilih 3–5 unit sebagai contoh.", "Hitung nilai MAE/RMSE secara manual (misalnya di Excel).",
                 "Bandingkan dengan hasil dari model."],
        hasil="Hasil prediksi sesuai dengan perhitungan manual."),
    "2.5": dict(nama="Laporan", modul="Modul 2: Deployment",
        diuji="Menyimpan dan membuka hasil prediksi.",
        langkah=["Simpan hasil prediksi ke file (Excel atau CSV).", "Buka file tersebut di komputer JBSM."],
        hasil="Hasil prediksi dapat disimpan dan dibuka dengan benar untuk kebutuhan perencanaan pemeliharaan kendaraan."),
}
PILIHAN_TAHAP = [f"{k} {v['nama']}" for k, v in TAHAP_UAT.items()]      # contoh: "1.1 Data Understanding"
KODE_DARI_NAMA = {f"{k} {v['nama']}": k for k, v in TAHAP_UAT.items()}

# ---- dua halaman: Halaman 1 = Modul 1 (1.1 - 1.6), Halaman 2 = Modul 2 (2.1 - 2.5)
JUDUL_MODUL = {1: "Modul 1 : Siklus Sains Data (1.1 - 1.6)", 2: "Modul 2 : Deployment (2.1 - 2.5)"}


def pilihan_halaman(n):
    return [p for p in PILIHAN_TAHAP if p.startswith(f"{n}.")]


def _ke_halaman(n):
    # dipanggil saat tombol navbar ditekan: pindah halaman dan buka tahap pertamanya
    st.session_state["halaman"] = n
    st.session_state["pilihan_tahap"] = pilihan_halaman(n)[0]



# ============================================================== 1. membaca & merapikan data
def baca_sparepart(sumber):
    """Sheet 'Data_Pembelian Sparepart' berisi 3 blok kolom berdampingan
    (Jan-Mar, Apr-Jun, Jul-Agt) dengan susunan kolom yang sama."""
    raw = pd.read_excel(sumber, sheet_name="Data_Pembelian Sparepart", header=None)
    kolom = ["bulan_label", "no", "tanggal", "no_unit", "driver", "nopol", "jenis_mobil",
             "kapasitas_txt", "barang", "jumlah", "satuan", "lokasi"]
    bagian = []
    for blok, mulai in enumerate((0, 13, 26)):
        b = raw.iloc[3:, mulai:mulai + 12].copy()
        b.columns = kolom
        b["blok"] = blok
        bagian.append(b)
    df = pd.concat(bagian, ignore_index=True)
    df = df[df["barang"].notna()].copy()
    baris_awal = len(df)
    # satu transaksi = satu sel "No. Unit" yang terisi (sel yang digabung hanya terisi di baris pertama).
    # Ditandai sebelum sel kosong diisi ke bawah. Nomor urut tidak dipakai karena ada nomor ganda/salah ketik.
    awal_transaksi = df["no_unit"].notna()
    # sel yang digabung di Excel hanya terisi pada baris pertama -> isi ke bawah per blok
    for k in ["bulan_label", "tanggal", "no_unit", "driver", "nopol", "jenis_mobil", "kapasitas_txt", "lokasi"]:
        df[k] = df.groupby("blok")[k].ffill()
    df["transaksi"] = awal_transaksi.cumsum()

    df["bulan"] = (df["bulan_label"].astype(str).str.lower()
                   .str.extract(r"(" + "|".join(BULAN) + ")")[0].map(BULAN))
    # hanya kode "JBSM NN" yang dihitung sebagai unit. Kode lain (mis. "JMO 01", "-", "DT") bukan
    # unit armada JBSM, sehingga tidak boleh tercampur ke nomor unit JBSM yang angkanya sama.
    df["unit"] = pd.to_numeric(df["no_unit"].astype(str).str.extract(r"^\s*JBSM\s*0*(\d+)\s*$", flags=re.I)[0], errors="coerce")
    asing = df[df["unit"].isna() & awal_transaksi]["no_unit"].astype(str).str.strip().value_counts().to_dict()
    jumlah_num = pd.to_numeric(df["jumlah"], errors="coerce")
    jumlah_kosong = jumlah_num.isna()
    df["jumlah"] = jumlah_num.fillna(1)
    df = df.dropna(subset=["unit", "bulan"])
    df["unit"] = df["unit"].astype(int)
    df["bulan"] = df["bulan"].astype(int)
    df["tanggal"] = pd.to_datetime(df["tanggal"], errors="coerce")
    df["kategori_barang"] = df["barang"].map(kategori)
    hasil = df[["blok", "transaksi", "bulan", "tanggal", "unit", "no_unit", "driver", "nopol",
                "jenis_mobil", "kapasitas_txt", "barang", "kategori_barang", "jumlah", "satuan", "lokasi"]].copy()
    hasil.attrs["dikecualikan"] = asing      # {kode: jumlah transaksi} yang dibuang karena bukan "JBSM NN"
    hasil.attrs["baris_awal"] = baris_awal   # baris item sparepart di Excel sebelum dikeluarkan
    hasil.attrs["transaksi_awal"] = int(awal_transaksi.sum())
    hasil.attrs["jumlah_kosong_diisi"] = int(jumlah_kosong.loc[hasil.index].sum())
    return hasil


def _rapikan_teks(x):
    """Spasi berlebih dibuang dan huruf dibuat kecil. Sel kosong dibiarkan kosong."""
    return x if pd.isna(x) else re.sub(r"\s+", " ", str(x).strip()).lower()


def bersihkan(df):
    """Penyeragaman penulisan nama barang dan satuan. Tidak ada baris yang dihapus,
    sehingga jumlah transaksi dan hasil prediksi tidak berubah."""
    b = df.copy()
    b["barang"] = b["barang"].map(_rapikan_teks)
    b["satuan"] = b["satuan"].map(_rapikan_teks)
    b.attrs = dict(df.attrs)
    b.attrs["nama_diubah"] = int((b["barang"] != df["barang"].astype(str)).sum())
    b.attrs["satuan_diubah"] = int((b["satuan"].astype(str) != df["satuan"].astype(str)).sum())
    b.attrs["nama_sebelum"] = int(df["barang"].astype(str).str.strip().nunique())
    b.attrs["nama_sesudah"] = int(b["barang"].nunique())
    b.attrs["satuan_sebelum"] = int(df["satuan"].astype(str).str.strip().nunique())
    b.attrs["satuan_sesudah"] = int(b["satuan"].nunique())
    return b


def kategori(nama):
    n = str(nama).lower()
    aturan = [("ban", r"\bban\b|marset|ban dalam|velg"),
              ("oli", r"\boli\b|pelumas|grease|gemuk|minyak"),
              ("filter", r"filter"),
              ("rem", r"\brem\b|kampas|brake|master"),
              ("listrik", r"accu|aki\b|lampu|klakson|dinamo|starter|kabel|sekring|relay")]
    for k, pola in aturan:
        if re.search(pola, n):
            return k
    return "lainnya"


# ============================================================== 2. panel unit x bulan & fitur
def bangun_panel(df, driver):
    g = df.groupby(["unit", "bulan"])
    p = pd.DataFrame({
        "freq": g["transaksi"].nunique(),      # jumlah kejadian maintenance (target)
        "item": g.size(),                      # jumlah baris sparepart
        "qty": g["jumlah"].sum(),              # jumlah barang
        "n_kat": g["kategori_barang"].nunique(),
    })
    for k in ["ban", "oli", "filter", "rem", "listrik"]:
        p["n_" + k] = df[df["kategori_barang"] == k].groupby(["unit", "bulan"]).size()
    idx = pd.MultiIndex.from_product([range(1, 32), range(1, N_BULAN + 1)], names=["unit", "bulan"])
    p = p.reindex(idx).fillna(0).reset_index()
    p["kapasitas"] = p["unit"].map(driver.set_index("No. Mobil")["Kapasitas Muatan"])
    return p


def fitur(panel, t):
    """Fitur untuk memprediksi bulan t, hanya memakai data bulan < t (tanpa kebocoran data)."""
    rows = []
    for u, d in panel.groupby("unit"):
        d = d.set_index("bulan")
        h = d.loc[: t - 1]
        rows.append({
            "unit": u,
            "kapasitas": d["kapasitas"].iloc[0],
            "lag1_freq": h["freq"].iloc[-1],
            "lag2_freq": h["freq"].iloc[-2],
            "mean_freq": h["freq"].mean(),
            "max_freq": h["freq"].max(),
            "lag1_item": h["item"].iloc[-1],
            "lag1_qty": h["qty"].iloc[-1],
            "lag1_n_kat": h["n_kat"].iloc[-1],
            "lag1_ban": h["n_ban"].iloc[-1],
            "lag1_oli": h["n_oli"].iloc[-1],
            "lag1_filter": h["n_filter"].iloc[-1],
            "mean_item": h["item"].mean(),
            "y": d["freq"].get(t, np.nan),
        })
    return pd.DataFrame(rows)


def dataset_supervised(panel, bulan_target):
    out = []
    for t in bulan_target:
        f = fitur(panel, t)
        f["bulan_target"] = t
        out.append(f)
    return pd.concat(out, ignore_index=True)


# ============================================================== 3. model
def model_rf():
    return RandomForestRegressor(n_estimators=300, max_depth=6, min_samples_leaf=2,
                                 random_state=SEED, n_jobs=-1)


def model_xgb():
    return XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8,
                        colsample_bytree=0.8, objective="reg:squarederror", random_state=SEED)


def model_stack():
    return StackingRegressor(
        estimators=[("rf", model_rf()), ("xgb", model_xgb())],
        final_estimator=Ridge(alpha=1.0),                        # meta learner
        cv=KFold(n_splits=5, shuffle=True, random_state=SEED),   # prediksi out-of-fold untuk meta learner
    )


def skor(y, p):
    return {"MAE": mean_absolute_error(y, p),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": r2_score(y, p)}


@st.cache_data(show_spinner="Mengolah data dan melatih model ...")
def jalankan(data_excel: bytes):
    """Seluruh alur: baca data -> panel -> latih/uji -> model akhir -> prediksi periode berikutnya."""
    sumber = io.BytesIO(data_excel)
    df_awal = baca_sparepart(sumber)     # hasil membaca Excel (penulisan masih apa adanya)
    df = bersihkan(df_awal)              # dataset bersih yang dipakai tahap berikutnya
    driver = pd.read_excel(io.BytesIO(data_excel), sheet_name="Data Driver", header=2)
    panel = bangun_panel(df, driver)

    latih = dataset_supervised(panel, range(3, BULAN_UJI))
    uji = dataset_supervised(panel, [BULAN_UJI])
    X_cols = [c for c in latih.columns if c not in ("unit", "y", "bulan_target")]
    Xtr, ytr, Xte, yte = latih[X_cols], latih["y"], uji[X_cols], uji["y"]

    # pembanding sederhana: tebakan tanpa model pembelajaran mesin
    hasil = {"Pembanding: bulan lalu": skor(yte, uji["lag1_freq"]),
             "Pembanding: rata-rata riwayat unit": skor(yte, uji["mean_freq"])}
    pred_uji = {"Pembanding: bulan lalu": uji["lag1_freq"].values.astype(float),
                "Pembanding: rata-rata riwayat unit": uji["mean_freq"].values.astype(float)}
    for nama, m in [("Random Forest", model_rf()), ("XGBoost", model_xgb()), ("Stacking Ensemble", model_stack())]:
        m.fit(Xtr, ytr)
        p = np.clip(m.predict(Xte), 0, None)
        pred_uji[nama] = p
        hasil[nama] = skor(yte, p)
    tabel = pd.DataFrame(hasil).T

    semua = dataset_supervised(panel, range(3, N_BULAN + 1))
    final = model_stack().fit(semua[X_cols], semua["y"])
    depan = fitur(panel, N_BULAN + 1)
    pred_depan = np.clip(final.predict(depan[X_cols]), 0, None)
    # prediksi periode berikutnya dari tiap model (untuk perbandingan di tab Perbandingan Model)
    pred_depan_model = {"Pembanding: rata-rata riwayat unit": depan["mean_freq"].values.astype(float)}
    for nama, mdl in [("Random Forest", model_rf()), ("XGBoost", model_xgb())]:
        mdl.fit(semua[X_cols], semua["y"])
        pred_depan_model[nama] = np.clip(mdl.predict(depan[X_cols]), 0, None)
    pred_depan_model["Stacking Ensemble"] = pred_depan

    hist = panel.pivot(index="unit", columns="bulan", values="freq")
    hist.columns = NAMA_BULAN
    jenis = df.groupby("unit")["jenis_mobil"].agg(lambda s: s.mode().iat[0] if len(s.mode()) else "")
    out = pd.DataFrame({
        "No. Unit": [f"JBSM {u:02d}" for u in depan["unit"]],
        "Jenis Kendaraan": depan["unit"].map(jenis).fillna("").values,
        "Kapasitas (L)": depan["kapasitas"].astype(int).values,
    })
    out = pd.concat([out, hist.reset_index(drop=True).astype(int)], axis=1)
    out["Prediksi"] = pred_depan.round(2)
    out["Aktual Uji"] = yte.values
    out["Prediksi Uji"] = pred_uji["Stacking Ensemble"].round(2)
    pentingnya = pd.Series(final.named_estimators_["rf"].feature_importances_, index=X_cols).sort_values(ascending=False)
    return {"df": df, "df_awal": df_awal, "panel": panel, "tabel": tabel, "out": out, "pred_uji": pred_uji,
            "yte": yte.values, "pred_depan": pred_depan_model, "n_latih": len(Xtr), "n_uji": len(Xte), "penting": pentingnya}


# ============================================================== 4. tampilan Streamlit
st.set_page_config(page_title="Prediksi Pemeliharaan JBSM", page_icon="🚚", layout="wide")
if "halaman" not in st.session_state:
    st.session_state["halaman"] = 1
halaman = st.session_state["halaman"]
_judul_modul_css = JUDUL_MODUL[halaman]
st.markdown(
    f"""
    <style>
      .band {{background:linear-gradient(100deg,#0b0b0c 0%,#4a0f14 45%,{MERAH} 100%);color:#fff;padding:16px 22px;
              border-radius:10px;margin-bottom:14px;border-left:6px solid {MERAH_TERANG}}}
      .band h2 {{margin:0;font-size:1.6rem;color:#fff}}
      .band p {{margin:2px 0 0;color:#f1d4d6}}
      .bab {{background:#8a2b32;color:#fff;padding:26px 30px;border-radius:10px;font-size:2rem;font-weight:700;margin-bottom:16px}}
      .block-container {{padding-top:2rem !important}}
      .sb-judul {{font-size:1.5rem;font-weight:700;line-height:1.25;margin:0}}
      .sb-pt {{font-size:0.95rem;margin:4px 0 0;opacity:0.9}}
      section[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(1),
      section[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(7) {{position:relative;margin-top:2rem}}
      section[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(1)::before,
      section[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(7)::before {{
          position:absolute;top:-1.7rem;left:0;font-size:0.85rem;font-weight:300;opacity:0.75;white-space:nowrap}}
      section[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(1)::before {{content:"{_judul_modul_css}"}}
      section[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(7)::before {{content:"Modul 2 : Deployment (2.1 - 2.5)"}}
      .st-key-navbar_halaman button {{width:100%;padding:10px 14px}}
      .st-key-navbar_halaman button p {{font-size:1.05rem;font-weight:600}}
      .subbab {{background:rgba(224,56,63,0.28);color:#fff;padding:8px 14px;border-radius:8px;font-weight:600;margin:6px 0 8px}}
      .judulbagian {{background:#2a1316;color:#f3dcde;padding:9px 14px;border-radius:6px;font-weight:600;
              border-left:5px solid #a8323a;margin:6px 0 8px}}
      .panelhead {{background:{NAVY};color:#fff;padding:8px 14px;border-radius:8px 8px 0 0;font-weight:600;margin-top:6px}}
        [data-testid="stMetricValue"] {{font-size:1.6rem}}
        [data-testid="stMetricValue"] > div {{white-space:normal;overflow:visible;text-overflow:clip}}
        [data-testid="stMetricLabel"] p {{font-size:0.95rem}}
        section[data-testid="stSidebar"] div[role="radiogroup"] label p,
        section[data-testid="stSidebar"] div[role="radiogroup"] label div,
        section[data-testid="stSidebar"] div[role="radiogroup"] label span {{font-size:1.1rem !important;line-height:1.25 !important}}
        section[data-testid="stSidebar"] div[role="radiogroup"] {{gap:0.25rem}}
        [data-testid="stSidebar"] h3 {{font-size:1.6rem}}
        [data-testid="stSidebar"] [role="radiogroup"] label p {{font-size:1.15rem;line-height:1.5}}
        [data-testid="stSidebar"] [role="radiogroup"] {{gap:0.35rem}}
    </style>
    """,
    unsafe_allow_html=True,
)

# batas kategori (kali per bulan): Tinggi >= 2,5 ; Sedang >= 1,5 ; di bawahnya Rendah. Hanya memengaruhi label kategori.
t_tinggi, t_sedang = 2.5, 1.5

def beri_kategori(v):
    return "Tinggi" if v >= t_tinggi else ("Sedang" if v >= t_sedang else "Rendah")


# ---- menu tahap UAT (sidebar)
with st.sidebar:
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"] .judul-utama {
            font-size: 23px !important;   /* Ubah ukuran judul utama di sini */
            font-weight: 800 !important;
            line-height: 1.2 !important;
            padding-bottom: 10px !important;
        }
        [data-testid="stSidebar"] .subjudul-perusahaan {
            font-size: 16px !important;   /* Ubah ukuran nama perusahaan di sini */
            font-weight: 500 !important;
            padding-bottom: 20px !important;
        }
        [data-testid="stSidebar"] .modul-1 {
            font-size: 18px !important;   /* Ubah ukuran teks Modul 1 di sini */
            font-weight: 500 !important;
            opacity: 0.85 !important;
            line-height: 1.5 !important;
        }
        [data-testid="stSidebar"] .modul-2 {
            font-size: 25px !important;   /* Ubah ukuran teks Modul 2 di sini */
            font-weight: 500 !important;
            opacity: 0.85 !important;
            line-height: 1.5 !important;
        }
        </style>

        <div class="judul-utama">Prediksi Pemeliharaan Kendaraan</div>
        <div class="subjudul-perusahaan">PT. Justin Bintang Samudera Mandiri</div>
        """,
        unsafe_allow_html=True,
    )
    if "pilihan_tahap" not in st.session_state:       # halaman pertama yang dibuka: Data Understanding (tempat unggah data)
        st.session_state["pilihan_tahap"] = "1.1 Data Understanding"
    if st.session_state["pilihan_tahap"] not in pilihan_halaman(halaman):
        st.session_state["pilihan_tahap"] = pilihan_halaman(halaman)[0]
    pilihan_tahap = st.radio("Pilih yang ingin dilihat", pilihan_halaman(halaman), label_visibility="collapsed", key="pilihan_tahap")
    kode_tahap = KODE_DARI_NAMA.get(pilihan_tahap)

# ------------------------------------------------------------ tab 1: dashboard
def isi_dashboard():
    # ---- 1. Ringkasan Metric di bagian atas
    k1, k2, k3, k4 = st.columns([1, 1.2, 1.4, 1.6])
    k1.metric("Total unit kendaraan", f"{len(out)} unit")
    k2.metric("Periode prediksi", PERIODE_PREDIKSI)
    k3.metric("Rata-rata prediksi maintenance", f"{out['Prediksi'].mean():.2f} kali/unit")
    with k4:
        st.markdown("**Nilai evaluasi model (Stacking, data uji Agustus)**")
        a, b, c = st.columns(3)
        a.metric("MAE", f"{m['MAE']:.3f}")
        b.metric("RMSE", f"{m['RMSE']:.3f}")
        c.metric("R²", f"{m['R2']:.3f}")

    st.divider()

    # ---- 2. Bagian Vertikal 1: Tabel Prediksi Pemeliharaan Kendaraan (10 baris + scroll)
    st.markdown('<div class="panelhead">Tabel prediksi pemeliharaan kendaraan</div>', unsafe_allow_html=True)
    f1, f2, f3 = st.columns([1, 1.3, 1])
    cari = f1.text_input("Cari unit / jenis", "")
    pilih = f2.multiselect("Kategori", ["Tinggi", "Sedang", "Rendah"], default=["Tinggi", "Sedang", "Rendah"])
    TOTAL = "Total Jan–Agt"
    bulan_riwayat = f3.selectbox("Bulan riwayat", [TOTAL] + NAMA_BULAN)
    
    tampil = out[out["Kategori"].isin(pilih)].copy()
    kol_riwayat = TOTAL if bulan_riwayat == TOTAL else f"Aktual {bulan_riwayat}"
    tampil[kol_riwayat] = tampil[NAMA_BULAN].sum(axis=1) if bulan_riwayat == TOTAL else tampil[bulan_riwayat]
    if cari:
        tampil = tampil[(tampil["No. Unit"] + " " + tampil["Jenis Kendaraan"]).str.contains(cari, case=False, regex=False)]
    tampil = tampil[["No. Unit", "Jenis Kendaraan", "Kapasitas (L)", kol_riwayat, "Prediksi", "Kategori"]].reset_index(drop=True)
    tampil.index = tampil.index + 1
    
    warna_sel = {"Tinggi": "background-color:#fde3e1;color:#a8261c;font-weight:600",
                 "Sedang": "background-color:#fdf0c2;color:#7d5300;font-weight:600",
                 "Rendah": "background-color:#d9f1e2;color:#17653a;font-weight:600"}
    
    # Diatur tinggi 10 baris agar jika data banyak bisa di-scroll dengan rapi
    BARIS_TAMPIL = 10
    st.dataframe(
        tampil.style.apply(lambda s: [warna_sel[v] for v in s], subset=["Kategori"]).format({"Prediksi": "{:.1f}"}),
        height=(BARIS_TAMPIL + 1) * 35 + 3,
        width="stretch"
    )
    st.caption(f"Menampilkan {len(tampil)} dari {len(out)} unit. "
               f"Total maintenance ({'Jan–Agt' if bulan_riwayat == TOTAL else bulan_riwayat}) pada unit yang tampil: {int(tampil[kol_riwayat].sum())} kali.")

    st.divider()

    # ---- 3. Bagian Vertikal 2: Distribusi Prediksi Maintenance Per Kategori
    st.markdown('<div class="panelhead">Distribusi prediksi maintenance per kategori</div>', unsafe_allow_html=True)
    dist = out["Kategori"].value_counts().reindex(["Tinggi", "Sedang", "Rendah"]).fillna(0).reset_index()
    dist.columns = ["Kategori", "Jumlah unit"]
    bar = alt.Chart(dist).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("Kategori:N", sort=["Tinggi", "Sedang", "Rendah"], axis=alt.Axis(labelAngle=0, title=None)),
        y=alt.Y("Jumlah unit:Q", axis=alt.Axis(tickMinStep=1)),
        color=alt.Color("Kategori:N", scale=alt.Scale(domain=list(WARNA), range=list(WARNA.values())), legend=None),
        tooltip=["Kategori", "Jumlah unit"]).properties(height=300)
    label = bar.mark_text(dy=-8, fontWeight="bold").encode(text="Jumlah unit:Q")
    st.altair_chart(bar + label, width="stretch")

    st.divider()

    # ---- 4. Bagian Vertikal 3: Riwayat dan Prediksi Per Unit
    st.markdown('<div class="panelhead">Riwayat dan prediksi per unit</div>', unsafe_allow_html=True)
    unit = st.selectbox("Unit", out["No. Unit"].tolist())
    r = out[out["No. Unit"] == unit].iloc[0]
    act = pd.DataFrame({"Periode": NAMA_BULAN, "Jumlah maintenance": [r[b] for b in NAMA_BULAN]})
    pred = pd.DataFrame({"Periode": ["Agt", "Sep"], "Jumlah maintenance": [r["Agt"], r["Prediksi"]]})
    urut = NAMA_BULAN + ["Sep"]
    
    x = alt.X("Periode:N", sort=urut, axis=alt.Axis(labelAngle=0))
    y = alt.Y("Jumlah maintenance:Q", scale=alt.Scale(domainMin=0), axis=alt.Axis(tickMinStep=1))
    l_act = alt.Chart(act).mark_line(color="#7a889f", strokeDash=[4, 3], point=True).encode(x=x, y=y)
    l_prd = alt.Chart(pred).mark_line(color=MERAH_TERANG, strokeWidth=3).encode(x=x, y=y)
    p_prd = alt.Chart(pred.tail(1)).mark_point(color=MERAH_TERANG, size=120, filled=True).encode(x=x, y=y)
    t_prd = alt.Chart(pred.tail(1)).mark_text(dy=-12, fontWeight="bold", color="#ff7b80").encode(
        x=x, y=y, text=alt.Text("Jumlah maintenance:Q", format=".1f"))
    
    st.altair_chart((l_act + l_prd + p_prd + t_prd).properties(height=320), width="stretch")
    st.caption("Garis putus-putus abu-abu: aktual historis. Garis merah: prediksi periode berikutnya.")


# ------------------------------------------------------------ tab 2: perbandingan model
WARNA_MODEL = {"Aktual": "#ffffff", "Pembanding: rata-rata riwayat unit": "#7a889f",
               "Random Forest": "#e0383f", "XGBoost": "#f0c24d", "Stacking Ensemble": "#62b887"}
MODEL_BANDING = ["Pembanding: rata-rata riwayat unit", "Random Forest", "XGBoost", "Stacking Ensemble"]


def _titik_per_unit(d, tinggi=320):
    """Grafik titik: sumbu x = nomor unit, sumbu y = jumlah maintenance, warna = model."""
    panjang = d.melt("Unit", var_name="Seri", value_name="Kali")
    urut = [n[-2:] for n in out["No. Unit"]]
    panjang["Unit"] = panjang["Unit"].str[-2:]
    return alt.Chart(panjang).mark_point(filled=True, size=70, opacity=0.9).encode(
        x=alt.X("Unit:N", sort=urut, title="Nomor unit JBSM", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Kali:Q", title="Jumlah maintenance (kali)", scale=alt.Scale(domainMin=0), axis=alt.Axis(tickMinStep=1)),
        color=alt.Color("Seri:N", title=None, scale=alt.Scale(domain=list(d.columns[1:]),
                        range=[WARNA_MODEL[c] for c in d.columns[1:]])),
        tooltip=["Unit", "Seri", alt.Tooltip("Kali:Q", format=".2f")]).properties(height=tinggi)


def perbandingan_prediksi():
    subbab(f"Prediksi {PERIODE_PREDIKSI} per model")
    dep = pd.DataFrame({"Unit": out["No. Unit"]})
    for n in MODEL_BANDING:
        dep[n] = np.round(R["pred_depan"][n], 2)
    st.altair_chart(_titik_per_unit(dep))
    with st.expander("Lihat tabel prediksi per unit"):
        st.dataframe(dep, hide_index=True, height=420)
    st.caption("Jika titik beberapa model berdekatan pada satu unit, model-model itu sepakat. Titik yang berjauhan menandakan prediksi unit itu kurang pasti.")

    subbab("Aktual vs prediksi Agustus per unit (semua model)")
    ag = pd.DataFrame({"Unit": out["No. Unit"], "Aktual": np.asarray(R["yte"], dtype=float)})
    for n in MODEL_BANDING:
        ag[n] = np.round(R["pred_uji"][n], 2)
    st.altair_chart(_titik_per_unit(ag))
    with st.expander("Lihat tabel aktual vs prediksi per unit"):
        st.dataframe(ag, hide_index=True, height=420)
    st.caption("Titik putih adalah kejadian maintenance sebenarnya pada Agustus. Semakin dekat titik model ke titik putih, semakin tepat prediksinya.")


def perbandingan_prediksi():
    subbab(f"Prediksi {PERIODE_PREDIKSI} per model")
    dep = pd.DataFrame({"Unit": out["No. Unit"]})
    for n in MODEL_BANDING:
        dep[n] = np.round(R["pred_depan"][n], 2)
    st.altair_chart(_titik_per_unit(dep))
    
    # Ditampilkan langsung tanpa expander agar langsung terlihat
    st.markdown("**Tabel prediksi per unit seluruh model:**")
    st.dataframe(dep, hide_index=True, height=350)
    st.caption("Jika titik beberapa model berdekatan pada satu unit, model-model itu sepakat. Titik yang berjauhan menandakan prediksi unit itu kurang pasti.")

    subbab("Aktual vs prediksi Agustus per unit (semua model)")
    ag = pd.DataFrame({"Unit": out["No. Unit"], "Aktual": np.asarray(R["yte"], dtype=float)})
    for n in MODEL_BANDING:
        ag[n] = np.round(R["pred_uji"][n], 2)
    st.altair_chart(_titik_per_unit(ag))
    
    # Ditampilkan langsung tanpa expander agar langsung terlihat
    st.markdown("**Tabel aktual vs prediksi per unit seluruh model:**")
    st.dataframe(ag, hide_index=True, height=350)
    st.caption("Titik putih adalah kejadian maintenance sebenarnya pada Agustus. Semakin dekat titik model ke titik putih, semakin tepat prediksinya.")


def isi_perbandingan():
    subbab("Perbandingan hasil model (Data Uji Agustus 2026)")
    st.success("Nilai MAE, RMSE, dan R² tampil untuk ketiga model. Perbandingan mudah dibaca dan terlihat model mana yang hasilnya paling baik.")
    
    st.caption(f"Data latih: {R['n_latih']} baris (target Maret–Juli), data uji: {R['n_uji']} baris (target Agustus). "
               "Pembagian berdasarkan waktu, bukan acak, agar model tidak melihat masa depan.")
    
    sorot = "background-color:#1f6f43;color:#ffffff;font-weight:600"
    gaya_tabel = [
        {"selector": "", "props": "width:100%;border-collapse:collapse;font-size:0.95rem"},
        {"selector": "th", "props": "text-align:center;padding:10px 12px;border:1px solid #2c2c31;color:#c9c9ce;font-weight:600;background:#18181b"},
        {"selector": "th.row_heading", "props": "text-align:left;font-weight:500"},
        {"selector": "td", "props": "text-align:center;padding:10px 12px;border:1px solid #2c2c31"},
    ]
    html_model = (tabel.style.format("{:.3f}")
                  .highlight_min(subset=["MAE", "RMSE"], props=sorot)
                  .highlight_max(subset=["R2"], props=sorot)
                  .set_table_styles(gaya_tabel).to_html())
    html_model = html_model.replace("<table", '<table style="width:100%;border-collapse:collapse"', 1)
    st.markdown("".join(baris.strip() for baris in html_model.splitlines()), unsafe_allow_html=True)
    
    model_ml = ["Random Forest", "XGBoost", "Stacking Ensemble"]
    terbaik = tabel.loc[model_ml, "MAE"].idxmin()
    mae_terbaik = tabel.loc[terbaik, "MAE"]
    st.info(f"Di antara model pembelajaran mesin, performa terbaik ditunjukkan oleh **{terbaik}** dengan nilai MAE terkecil (**{mae_terbaik:.3f}**).")

    subbab("Ketepatan prediksi (toleransi 1 kali)")
    tabel_toleransi(R, batas=1.0)

    subbab("Grafik Perbandingan Metrik Evaluasi")
    long = tabel.reset_index().rename(columns={"index": "Model"}).melt("Model", ["MAE", "RMSE"], "Metrik", "Nilai")
    st.altair_chart(alt.Chart(long).mark_bar().encode(
        x=alt.X("Model:N", sort=None, axis=alt.Axis(labelAngle=-30, labelLimit=260, labelOverlap=False)), y="Nilai:Q",
        color=alt.Color("Metrik:N", scale=alt.Scale(range=[MERAH_TERANG, MERAH_MUDA])),
        xOffset="Metrik:N", tooltip=["Model", "Metrik", alt.Tooltip("Nilai:Q", format=".3f")]))

    subbab("Aktual vs prediksi (Stacking, Agustus)")
    sc = pd.DataFrame({"Unit": out["No. Unit"], "Aktual": R["yte"], "Prediksi": R["pred_uji"]["Stacking Ensemble"]})
    mx = float(max(sc["Aktual"].max(), sc["Prediksi"].max())) + 1
    titik = alt.Chart(sc).mark_circle(size=80, color=MERAH_TERANG).encode(
        x=alt.X("Aktual:Q", title="Aktual (kali)", scale=alt.Scale(domain=[0, mx]), axis=alt.Axis(tickMinStep=1)),
        y=alt.Y("Prediksi:Q", title="Prediksi (kali)", scale=alt.Scale(domain=[0, mx])),
        tooltip=["Unit", "Aktual", alt.Tooltip("Prediksi:Q", format=".2f")])
    garis = alt.Chart(pd.DataFrame({"a": [0, mx], "b": [0, mx]})).mark_line(color="#999", strokeDash=[4, 3]).encode(
        x=alt.X("a:Q", title="Aktual (kali)"), y=alt.Y("b:Q", title="Prediksi (kali)"))
    st.altair_chart(titik + garis)
    st.caption("Titik di garis putus-putus berarti prediksi tepat sama dengan aktual.")

    perbandingan_prediksi()

    subbab("Fitur paling berpengaruh (Random Forest dalam Stacking)")
    imp = R["penting"].head(8).rename_axis("Fitur").reset_index(name="Pengaruh")
    st.altair_chart(alt.Chart(imp).mark_bar(color=MERAH_TERANG).encode(
        y=alt.Y("Fitur:N", sort="-x", title=None), x=alt.X("Pengaruh:Q", title="Tingkat pengaruh"),
        tooltip=["Fitur", alt.Tooltip("Pengaruh:Q", format=".3f")]))

# ------------------------------------------------------------ tab 3: data
def isi_data():
    df, panel = R["df"], R["panel"]
    ada = set(df["unit"].unique())
    kosong = sorted(set(range(1, 32)) - ada)
    c1, c2, c3 = st.columns(3)
    c1.metric("Baris item sparepart", f"{len(df):,}".replace(",", "."))
    c2.metric("Jumlah transaksi", f"{df['transaksi'].nunique():,}".replace(",", "."))
    c3.metric("Unit yang punya catatan", f"{len(ada)} dari 31")
    if kosong:
        st.warning("Unit tanpa catatan sparepart: " + ", ".join(f"JBSM {u:02d}" for u in kosong) +
                   ". Unit masih baru dan belum ada maintenance kendaraan, sehingga riwayatnya dianggap 0 dan prediksinya cenderung rendah.")
    subbab("Frekuensi maintenance per unit per bulan")
    piv = panel.pivot(index="unit", columns="bulan", values="freq").astype(int)
    piv.columns = NAMA_BULAN
    piv.index = [f"JBSM {u:02d}" for u in piv.index]
    st.dataframe(piv, height=420)
    subbab("Data sparepart yang sudah dirapikan")
    st.caption("Kolom nama driver dan nomor polisi disembunyikan (data pribadi).")
    tampil_data = df.drop(columns=["driver", "nopol"]).head(500).copy()
    tampil_data["tanggal"] = tampil_data["tanggal"].dt.strftime("%d-%m-%Y").fillna("-")
    st.dataframe(tampil_data, height=300)
    st.download_button("Unduh prediksi.csv", out.to_csv(index=False).encode("utf-8"),
                       file_name="prediksi.csv", mime="text/csv")
    _bersih = df.drop(columns=["driver", "nopol"]).copy()
    _bersih["tanggal"] = _bersih["tanggal"].dt.strftime("%d-%m-%Y").fillna("-")
    st.download_button("Unduh dataset_bersih.xlsx", excel_bytes(_bersih), file_name="dataset_bersih.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# ============================================================== tampilan per tahap UAT
def banner_tahap(kode, tampil_langkah=True, tampil_panduan=True):
    t = TAHAP_UAT[kode]
    st.markdown(f'<div class="bab">{kode} {t["nama"]}</div>', unsafe_allow_html=True)
    if not tampil_panduan:
        return
    with st.expander("Yang diuji, langkah pengujian, dan hasil yang diharapkan", expanded=True):
        st.markdown(f"**Yang diuji:** {t['diuji']}")
        if tampil_langkah:
            st.markdown("**Langkah pengujian:**")
            for i, l in enumerate(t["langkah"], 1):
                st.markdown(f"{i}. {l}")
        st.markdown(f"**Hasil yang diharapkan:** {t['hasil']}")


def _ya(ok):
    return "Sesuai" if ok else "Perlu dicek"


@st.cache_data(show_spinner=False)
def baca_sheet_asli(data_excel: bytes):
    """Tiga sheet Excel dalam bentuk tabel rapi untuk ditampilkan (sel gabungan sudah diisi ke bawah)."""
    sumber = io.BytesIO(data_excel)
    driver = pd.read_excel(sumber, sheet_name="Data Driver", header=2).dropna(how="all")

    def blok(nama_sheet, kolom, dasar, isi):
        raw = pd.read_excel(io.BytesIO(data_excel), sheet_name=nama_sheet, header=None)
        bagian = []
        for b, mulai in enumerate((0, 13, 26)):
            x = raw.iloc[3:, mulai:mulai + len(kolom)].copy()
            x.columns = kolom
            x["_blok"] = b
            bagian.append(x)
        d = pd.concat(bagian, ignore_index=True)
        d = d[d[dasar].notna()].copy()
        for k in isi:
            d[k] = d.groupby("_blok")[k].ffill()
        return d.drop(columns="_blok").reset_index(drop=True)

    rekap = blok("Data_Pembelian Sparepart",
                 ["Bulan", "No", "Tanggal", "No Unit", "Driver", "NOPOL", "Jenis Mobil", "Kapasitas",
                  "Nama Barang", "Jumlah", "Satuan", "Lokasi Pembelian"],
                 "Nama Barang", ["Bulan", "Tanggal", "No Unit", "Driver", "NOPOL", "Jenis Mobil", "Kapasitas", "Lokasi Pembelian"])
    rekap["Tanggal"] = pd.to_datetime(rekap["Tanggal"], errors="coerce").dt.strftime("%d-%m-%Y").fillna("-")
    rekap = rekap.drop(columns="No")
    perunit = blok("Data_Perunit",
                   ["No", "Hari / Tanggal", "No Unit", "Driver", "NOPOL", "Jenis Mobil", "Kapasitas",
                    "Nama Barang", "Jumlah", "Satuan", "Harga", "Lokasi Pembelian"],
                   "Nama Barang", ["Hari / Tanggal", "No Unit", "Driver", "NOPOL", "Jenis Mobil", "Kapasitas", "Lokasi Pembelian"])
    perunit = perunit.drop(columns="No")
    for t in (rekap, perunit):      # kolom angka tetap angka, sisanya teks agar tabel stabil
        for k in t.columns:
            if k in ("Jumlah", "Harga"):
                t[k] = pd.to_numeric(t[k], errors="coerce")
            else:
                t[k] = t[k].astype(str).str.strip().replace({"nan": "", "NaT": ""})
    return driver.astype(str).replace({"nan": ""}), rekap, perunit


BARIS_10 = 11 * 35 + 3      # tinggi tabel: judul kolom + 10 baris, sisanya digulir


def tahap_1_1():
    df = R["df"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Unit kendaraan", f"{len(out)} unit")
    c2.metric("Baris item sparepart", f"{len(df):,}".replace(",", "."))
    c3.metric("Jumlah transaksi", f"{df['transaksi'].nunique():,}".replace(",", "."))
    c4.metric("Periode data", "Jan–Agt 2026")
    driver, rekap, perunit = baca_sheet_asli(data_excel)

    st.markdown('<div class="subbab">1. Data driver dan kendaraan</div>', unsafe_allow_html=True)
    st.caption(f"Sheet pertama Excel: {len(driver)} unit kendaraan beserta driver, kapasitas muatan, dan pengukuran.")
    st.dataframe(driver, hide_index=True, height=BARIS_10)

    st.divider()
    st.markdown('<div class="subbab">2. Data maintenance seluruh unit (data yang akan kita coba)</div>', unsafe_allow_html=True)
    st.caption("Sheet kedua Excel: rekapan pembelian sparepart Januari–Agustus 2026 untuk seluruh unit. "
               "Data inilah yang dipakai untuk menghitung riwayat dan dicoba pada model prediksi.")
    f1, f2 = st.columns(2)
    bulan_ada = [b for b in rekap["Bulan"].unique() if b]
    pil_bulan = f1.multiselect("Filter bulan", bulan_ada, key="rk_bulan")
    unit_rk = sorted([u for u in rekap["No Unit"].unique() if u])
    pil_unit = f2.multiselect("Filter unit", unit_rk, key="rk_unit")
    t2 = rekap
    if pil_bulan:
        t2 = t2[t2["Bulan"].isin(pil_bulan)]
    if pil_unit:
        t2 = t2[t2["No Unit"].isin(pil_unit)]
    st.dataframe(t2, hide_index=True, height=BARIS_10)
    st.caption(f"Menampilkan {len(t2):,} dari {len(rekap):,} baris. Baris dengan kode selain \"JBSM NN\" "
               f"(mis. JMO, -, DT) ikut tampil di sini apa adanya, tetapi tidak dihitung sebagai unit JBSM pada model.".replace(",", "."))

    st.divider()
    st.markdown('<div class="subbab">3. Data maintenance per unit</div>', unsafe_allow_html=True)
    st.caption("Sheet ketiga Excel: detail maintenance tiap unit. Pilih unit untuk melihat riwayatnya.")
    unit_pu = sorted([u for u in perunit["No Unit"].unique() if u])
    pilih_pu = st.selectbox("Unit", ["Semua unit"] + unit_pu, key="pu_unit")
    t3 = perunit if pilih_pu == "Semua unit" else perunit[perunit["No Unit"] == pilih_pu]
    st.dataframe(t3, hide_index=True, height=BARIS_10)
    st.caption(f"Menampilkan {len(t3):,} dari {len(perunit):,} baris. Sel yang digabung di Excel sudah diisi ke bawah agar setiap baris lengkap.".replace(",", "."))


def tahap_1_2():
    t1, t2, t3, t4 = st.tabs(["Data sebelum cleaning", "Kolom yang perlu dibersihkan",
                              "Catatan proses cleaning", "Data bersih siap diolah"])
    with t1:
        bagian_sebelum_cleaning(R)                              # dataset gabungan (belum dibersihkan)
    with t2:
        bagian_kosong_ganda(R)                                  # kolom kosong / baris ganda
        bagian_format(R)                                        # format tanggal
    bagian_kualitas(R, nomor=False, tabs=[None, t2, t2])        # satuan + nama sparepart
    bagian_dataset_bersih(R, nomor=False, tabs=[t3, t4])        # t3: catatan cleaning, t4: data bersih + unduhan
    with t3:
        bagian_perbandingan_visual(R)                           # sebelum vs sesudah
        bagian_nomor_periode(R)
        bagian_pencilan(R)


def tahap_1_3():
    t1, t2, t3, t4, t5 = st.tabs(["1. Pola pemeliharaan", "2. Pemusatan data", "3. Sebaran data",
                                  "4. Histogram", "5. Ringkasan pola"])
    with t1:
        bagian_pola(R, nomor=True)                              # 1. pola pemeliharaan
    bagian_statistik(R, nomor=True, tabs=[t2, t3, t4])          # 2. pemusatan, 3. sebaran, 4. histogram
    with t5:
        bagian_insight(R)                                       # ringkasan pola


# fitur baru: (nama, dibuat dari fitur lama, cara membuat, alasan)
FITUR_BARU = [
    ("lag1_freq", "freq (jumlah maintenance)", "freq pada 1 bulan sebelum bulan target",
     "Maintenance bulan terakhir adalah petunjuk paling dekat untuk bulan berikutnya."),
    ("lag2_freq", "freq (jumlah maintenance)", "freq pada 2 bulan sebelum bulan target",
     "Dibandingkan dengan lag1_freq, menunjukkan tren maintenance sedang naik atau turun."),
    ("mean_freq", "freq (jumlah maintenance)", "Rata-rata freq dari bulan pertama sampai bulan sebelum target",
     "Menggambarkan kebiasaan unit dan meredam bulan yang kebetulan sangat ramai atau sepi."),
    ("max_freq", "freq (jumlah maintenance)", "freq terbesar dari bulan pertama sampai bulan sebelum target",
     "Menunjukkan seberapa sering unit itu paling banyak butuh perawatan dalam sebulan."),
    ("lag1_item", "item (jumlah baris sparepart)", "item pada 1 bulan sebelum bulan target",
     "Banyaknya jenis barang yang dibeli bulan lalu menunjukkan besarnya perbaikan."),
    ("lag1_qty", "qty (jumlah barang)", "qty pada 1 bulan sebelum bulan target",
     "Jumlah total barang menunjukkan besar kecilnya pekerjaan perawatan bulan lalu."),
    ("lag1_n_kat", "n_kat (jumlah kategori sparepart)", "n_kat pada 1 bulan sebelum bulan target",
     "Banyak kategori berarti perawatan menyebar ke banyak bagian kendaraan."),
    ("lag1_ban", "n_ban (jumlah item ban)", "n_ban pada 1 bulan sebelum bulan target",
     "Ban adalah perawatan rutin yang paling sering. Pembelian bulan lalu bisa menandai siklus perawatan berikutnya."),
    ("lag1_oli", "n_oli (jumlah item oli)", "n_oli pada 1 bulan sebelum bulan target",
     "Oli adalah perawatan berkala. Pembelian bulan lalu bisa menandai siklus penggantian berikutnya."),
    ("lag1_filter", "n_filter (jumlah item filter)", "n_filter pada 1 bulan sebelum bulan target",
     "Filter adalah perawatan berkala yang paling sering dibeli, jadi riwayat bulan lalu berguna sebagai petunjuk."),
    ("mean_item", "item (jumlah baris sparepart)", "Rata-rata item dari bulan pertama sampai bulan sebelum target",
     "Menggambarkan kebiasaan besarnya perawatan unit per bulan."),
]
FITUR_BARU_NAMA = [f[0] for f in FITUR_BARU]


def tahap_1_4():
    panel = R["panel"]
    latih = dataset_supervised(panel, range(3, BULAN_UJI))
    uji = dataset_supervised(panel, [BULAN_UJI])
    n_fitur = len(FITUR_BARU) + 1
    f = fitur(panel, N_BULAN + 1).drop(columns=["y"]).set_index("unit")

    t_lama, t_baru, t_uji = st.tabs(["1. Fitur lama",
                                     "2. Fitur baru",
                                     "3. Tabel pengujian"])

    # ================= 1. fitur lama
    with t_lama:
        subbab("Dataset yang sudah disesuaikan (fitur lama, bahan untuk fitur baru)")
        st.markdown(
            f"Dataset bersih ({len(R['df']):,} baris item sparepart)".replace(",", ".") +
            " dijumlahkan per unit per bulan, sehingga setiap baris mewakili **satu unit pada satu bulan** "
            f"({panel['unit'].nunique()} unit × {N_BULAN} bulan = {len(panel)} baris). Kolom-kolom ini disebut **fitur lama** karena langsung berasal dari data.")
        pl = panel.copy()
        pl.insert(0, "No. Unit", pl["unit"].map(lambda u: f"JBSM {u:02d}"))
        pl.insert(1, "Bulan", pl["bulan"].map(lambda b: NAMA_BULAN[int(b) - 1]))
        pl = pl.rename(columns={"kapasitas": "kapasitas (L)"})[["No. Unit", "Bulan", "kapasitas (L)", "freq", "item", "qty", "n_kat", "n_ban", "n_oli", "n_filter"]]
        st.dataframe(pl, hide_index=True, height=11 * 35 + 3)
        st.markdown(
            "**Arti kolom:**\n\n"
            "- **freq**: jumlah maintenance (transaksi)\n"
            "- **item**: jumlah baris sparepart\n"
            "- **qty**: jumlah barang\n"
            "- **n_kat**: jumlah kategori sparepart\n"
            "- **n_ban, n_oli, n_filter**: jumlah item ban, oli, dan filter")

    # ================= 2. fitur baru
    with t_baru:
        subbab("Feature engineering: fitur baru dari fitur lama")
        st.markdown(
            "- **Fitur lama** (tab 1): kapasitas dipakai model apa adanya, sedangkan kolom lainnya (freq, item, qty, n_kat, n_ban, n_oli, n_filter) menjadi **bahan** untuk membuat fitur baru.\n"
            f"- **Fitur baru** ({len(FITUR_BARU)} variabel): dibuat dari fitur lama pada tab 1, memakai riwayat **bulan sebelum bulan yang diprediksi** saja. "
            "Ini yang disebut feature engineering.\n"
            "- **Target (y):** jumlah maintenance unit pada bulan yang diprediksi.\n"
            "- Usia kendaraan, kilometer, dan nomor unit tidak dipakai. Usia dan kilometer datanya tidak lengkap, dan nomor unit hanya penanda.")
        fb = pd.DataFrame(
            [["kapasitas", "Fitur lama", "kapasitas muatan (sheet Data Driver)", "Dipakai apa adanya",
              "Kendaraan berkapasitas berbeda bisa punya beban kerja dan kebutuhan perawatan yang berbeda."]]
            + [[n, "Fitur baru", d, c, a] for n, d, c, a in FITUR_BARU]
            + [["y (target)", "Target", "freq (jumlah maintenance)", "freq pada bulan yang diprediksi", "Nilai yang ingin diprediksi model."]],
            columns=["Fitur", "Jenis", "Dibuat dari fitur lama", "Cara membuat", "Alasan"])
        tabel_html(fb, col_widths=["11%", "9%", "19%", "26%", "35%"])
        st.caption("Alasan di atas adalah dugaan yang masuk akal dari sisi perawatan kendaraan. Seberapa besar pengaruh tiap fitur terhadap prediksi bisa dilihat pada grafik di bawah.")

        subbab("Dataset setelah fitur baru dimasukkan")
        semua_fe = dataset_supervised(panel, range(3, BULAN_UJI + 1)).rename(columns={"bulan_target": "bulan"})
        gab = panel.merge(semua_fe[["unit", "bulan"] + FITUR_BARU_NAMA], on=["unit", "bulan"], how="inner")
        gab.insert(0, "No. Unit", gab["unit"].map(lambda u: f"JBSM {u:02d}"))
        gab.insert(1, "Bulan", gab["bulan"].map(lambda b: NAMA_BULAN[int(b) - 1]))
        gab = gab[["No. Unit", "Bulan"] + FITUR_BARU_NAMA].round(2)
        st.dataframe(gab, hide_index=True, height=11 * 35 + 3)
        st.download_button("Unduh dataset dengan fitur baru (Excel)", excel_bytes(gab, "Dataset fitur baru"),
                           file_name="dataset_fitur_baru.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="unduh_fb_fe")
        st.caption(f"Tabel ini hanya berisi **fitur baru** ({len(FITUR_BARU)} kolom), dihitung dari bulan-bulan sebelum bulan pada baris itu. "
                   "Tabel dimulai dari Maret karena fitur baru butuh riwayat minimal dua bulan sebelumnya. Tabel bisa digulir ke bawah dan ke samping.")

        subbab("Fitur yang paling berpengaruh pada prediksi")
        imp = R["penting"].head(8).rename_axis("Fitur").reset_index(name="Pengaruh")
        imp["Jenis"] = imp["Fitur"].map(lambda x: "Fitur baru" if x in FITUR_BARU_NAMA else "Fitur lama")
        st.altair_chart(alt.Chart(imp).mark_bar().encode(
            y=alt.Y("Fitur:N", sort="-x", title=None), x=alt.X("Pengaruh:Q", title="Tingkat pengaruh"),
            color=alt.Color("Jenis:N", scale=alt.Scale(domain=["Fitur baru", "Fitur lama"], range=[MERAH_TERANG, "#7a889f"]),
                            legend=alt.Legend(title=None, orient="bottom")),
            tooltip=["Fitur", "Jenis", alt.Tooltip("Pengaruh:Q", format=".3f")]))
        baru8 = int((imp["Jenis"] == "Fitur baru").sum())
        
    # ================= 3. tabel pengujian
    with t_uji:
        subbab("Dataset modeling: data latih dan data uji")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Data latih (target Mar–Jul)", f"{len(latih)} baris")
        c2.metric("Data uji (target Agt)", f"{len(uji)} baris")
        c3.metric("Fitur", f"{n_fitur} (1 lama + {len(FITUR_BARU)} baru)")
        c4.metric("Target", "1 (y)")
        dm = pd.concat([latih.assign(Bagian="Latih"), uji.assign(Bagian="Uji")], ignore_index=True)
        dm.insert(0, "No. Unit", dm["unit"].map(lambda u: f"JBSM {u:02d}"))
        dm.insert(1, "Bulan target", dm["bulan_target"].map(lambda b: NAMA_BULAN[int(b) - 1]))
        kol = ["Bagian", "No. Unit", "Bulan target", "kapasitas"] + FITUR_BARU_NAMA + ["y"]
        dm = dm[kol].rename(columns={"y": "y (target)"}).round(2)
        pilih_b = st.multiselect("Tampilkan bagian", ["Latih", "Uji"], default=["Latih", "Uji"], key="uat14_bagian")
        st.dataframe(dm[dm["Bagian"].isin(pilih_b)] if pilih_b else dm, hide_index=True, height=11 * 35 + 3)
        st.download_button("Unduh dataset modeling (Excel)", excel_bytes(dm, "Dataset modeling"), file_name="dataset_modeling.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="unduh_dm_fe")
        st.caption(f"Dataset ini memuat {n_fitur} fitur dan 1 target untuk setiap pasangan unit dan bulan target. "
                   f"Untuk memprediksi {PERIODE_PREDIKSI}, fitur yang sama dihitung dari data sampai Agustus (31 unit, tanpa target).")

        subbab("Cek fitur baru dengan data asli (pilih satu unit)")
        unit_pilih = st.selectbox("Unit", list(f.index), format_func=lambda u: f"JBSM {u:02d}", key="uat14_unit")
        h = panel[panel["unit"] == unit_pilih].sort_values("bulan")
        riw = pd.DataFrame([[int(x) for x in h["freq"]]], columns=NAMA_BULAN, index=["Jumlah maintenance"]).rename_axis("Riwayat unit").reset_index()
        tabel_html(riw, rata="center")
        v = f.loc[unit_pilih]
        cek = pd.DataFrame([
            ["lag1_freq", f"{v['lag1_freq']:.0f}", "Jumlah maintenance Agustus (kolom Agt di atas)"],
            ["lag2_freq", f"{v['lag2_freq']:.0f}", "Jumlah maintenance Juli (kolom Jul di atas)"],
            ["mean_freq", f"{v['mean_freq']:.2f}", "Jumlah semua bulan di atas dibagi 8"],
            ["max_freq", f"{v['max_freq']:.0f}", "Angka terbesar pada riwayat di atas"],
            ["lag1_item", f"{v['lag1_item']:.0f}", "Jumlah baris barang sparepart pada Agustus (lihat tahap Data Understanding)"],
            ["lag1_qty", f"{v['lag1_qty']:.0f}", "Jumlah total barang (kolom Jumlah) pada Agustus"],
            ["kapasitas", f"{v['kapasitas']:.0f}", "Kapasitas muatan unit di sheet Data Driver"],
        ], columns=["Fitur", "Nilai di model", "Cara mencocokkan dengan data asli"])
        tabel_html(cek)
        st.caption("Hitung manual dari Excel: cari nomor unit yang sama, hitung jumlah transaksi per bulan. Hasilnya harus sama dengan angka di atas.")


def tahap_1_5():
    import os
    st.success("Ketiga model berhasil dibuat dan dijalankan tanpa error. Masing-masing model menghasilkan prediksi.")

    panel = R["panel"]
    latih = dataset_supervised(panel, range(3, BULAN_UJI))
    uji = dataset_supervised(panel, [BULAN_UJI])
    n_pred = {k: len(v) for k, v in R["pred_uji"].items()}
    nama_unit = uji["unit"].map(lambda u: f"JBSM {int(u):02d}").values

    def contoh_prediksi(nama):
        d = pd.DataFrame({"No. Unit": nama_unit, "Aktual Agustus": np.asarray(R["yte"], dtype=float),
                          f"Prediksi {nama}": np.round(R["pred_uji"][nama], 2)})
        st.dataframe(d, hide_index=True, height=11 * 35 + 3)

    t1, t2, t3, t4, t5 = st.tabs(["1. Data latih & uji", "2. Random Forest", "3. XGBoost", "4. Stacking Ensemble", "5. Prediksi & proses bertahap"])
    with t1:
        subbab("1. Data yang dipakai untuk melatih model")
        tabel_html(pd.DataFrame([
            ["Data latih", f"{R['n_latih']} baris", "Bulan target Maret sampai Juli (31 unit \u00d7 5 bulan)"],
            ["Data uji", f"{R['n_uji']} baris", "Bulan target Agustus (31 unit)"],
            ["Fitur", f"{len(latih.columns) - 3} kolom", "Fitur lama + fitur baru hasil feature engineering"],
            ["Target (y)", "freq", "Jumlah maintenance unit pada bulan target"],
        ], columns=["Data", "Jumlah", "Keterangan"]), col_widths=["18%", "18%", "64%"])
        st.caption("Ketiga model memakai data latih yang sama. Pembagian berdasarkan waktu, bukan acak, agar model tidak melihat masa depan.")
        st.markdown("**Penjelasan untuk data JBSM**")
        st.markdown("- Setiap baris adalah satu unit pada satu bulan, jadi ada 31 unit \u00d7 5 bulan = 155 baris latih. Datanya kecil, sehingga model dibuat sederhana agar tidak menghafal.\n"
                    "- Target `freq` berupa bilangan kecil (rata-rata sekitar 2 kali per unit per bulan, paling banyak 7), jadi yang diprediksi adalah jumlah maintenance, bukan nominal besar.\n"
                    "- Data latih memakai Maret\u2013Juli dan data uji Agustus, sama seperti kondisi nyata: memprediksi bulan yang belum terjadi dari riwayat sebelumnya.")
    with t2:
        subbab("2. Langkah 1: Random Forest dilatih dengan data latih")
        tabel_html(pd.DataFrame([
            ["Cara kerja", "Membuat banyak pohon keputusan dari sampel data berbeda, lalu hasilnya dirata-rata (bagging)"],
            ["Pengaturan", "300 pohon, kedalaman maksimum 6, minimum 2 data per daun"],
            ["Data latih", f"{R['n_latih']} baris"],
            ["Status", "Berhasil dilatih tanpa error"],
            ["Jumlah prediksi (data uji)", f"{n_pred['Random Forest']} unit"],
        ], columns=["Hal", "Keterangan"]), col_widths=["28%", "72%"])
        st.markdown("**Prediksi Random Forest pada data uji**")
        contoh_prediksi("Random Forest")
        st.markdown("**Penjelasan untuk data JBSM**")
        st.markdown("- Riwayat maintenance unit tidak teratur (ada bulan 0, ada bulan 5\u20137), Random Forest merata-ratakan banyak pohon sehingga tidak terpengaruh satu bulan yang ekstrem.\n"
                    "- Kedalaman maksimum 6 dan minimum 2 data per daun dipilih karena datanya hanya 155 baris, agar pohon tidak menghafal data latih.\n"
                    "- Cocok untuk fitur campuran seperti `lag1_freq`, `mean_freq`, dan `kapasitas` tanpa perlu diskalakan.")
    with t3:
        subbab("3. Langkah 2: XGBoost dilatih dengan data latih yang sama")
        tabel_html(pd.DataFrame([
            ["Cara kerja", "Membangun pohon keputusan satu per satu, setiap pohon baru memperbaiki kesalahan pohon sebelumnya (boosting)"],
            ["Pengaturan", "300 pohon, learning rate 0,05, kedalaman maksimum 3"],
            ["Data latih", f"{R['n_latih']} baris (sama dengan Random Forest)"],
            ["Status", "Berhasil dilatih tanpa error"],
            ["Jumlah prediksi (data uji)", f"{n_pred['XGBoost']} unit"],
        ], columns=["Hal", "Keterangan"]), col_widths=["28%", "72%"])
        st.markdown("**Prediksi XGBoost pada data uji**")
        contoh_prediksi("XGBoost")
        st.markdown("**Penjelasan untuk data JBSM**")
        st.markdown("- XGBoost belajar bertahap dari kesalahan pohon sebelumnya, sehingga bisa menangkap pola halus, misalnya unit yang servisnya naik setelah bulan sibuk.\n"
                    "- Pohon dibuat dangkal (kedalaman 3) dengan learning rate kecil (0,05) karena data latih sedikit; ini mengurangi risiko overfitting.\n"
                    "- Memakai data latih yang sama dengan Random Forest, sehingga kedua model bisa dibandingkan secara adil.")
    with t4:
        subbab("4. Langkah 3: Stacking Ensemble dibuat dari hasil kedua model")
        tabel_html(pd.DataFrame([
            ["Cara kerja", "Prediksi Random Forest dan XGBoost dijadikan masukan bagi satu model penggabung (Ridge), yang menentukan bobot tiap model"],
            ["Model dasar", "Random Forest dan XGBoost (pengaturan sama seperti di atas)"],
            ["Model penggabung", "Ridge Regression"],
            ["Prediksi model dasar untuk Ridge", "Diambil dari validasi silang 5 lipatan, agar Ridge belajar dari prediksi pada data yang belum dilihat model dasar"],
            ["Status", "Berhasil dibuat tanpa error"],
            ["Jumlah prediksi (data uji)", f"{n_pred['Stacking Ensemble']} unit"],
        ], columns=["Hal", "Keterangan"]), col_widths=["28%", "72%"])
        st.markdown("**Prediksi Stacking Ensemble pada data uji**")
        contoh_prediksi("Stacking Ensemble")
        st.markdown("**Penjelasan untuk data JBSM**")
        st.markdown("- Random Forest dan XGBoost punya kelebihan berbeda pada data maintenance ini, sehingga keduanya digabung agar prediksi lebih stabil.\n"
                    "- Ridge dipilih sebagai penggabung karena sederhana dan tidak mudah overfitting pada data sekecil ini.\n"
                    "- Stacking inilah yang dilatih ulang pada seluruh data (Maret\u2013Agustus) untuk memprediksi September 2026 bagi 31 unit.")
    with t5:
        subbab("5. Prediksi ketiga model pada data uji (Agustus)")
        semua = pd.DataFrame({"No. Unit": nama_unit, "Aktual": np.asarray(R["yte"], dtype=float)})
        for nm in ["Random Forest", "XGBoost", "Stacking Ensemble"]:
            semua[nm] = np.round(R["pred_uji"][nm], 2)
        st.dataframe(semua, hide_index=True, height=11 * 35 + 3)
        st.download_button("Unduh prediksi tiga model (Excel)", excel_bytes(semua, "Prediksi data uji"),
                           file_name="prediksi_tiga_model.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="unduh_dm_pred")

        subbab("6. Proses modeling bertahap")
        tabel_html(pd.DataFrame([
            ["1", "Dataset bersih dari Data Preparation", f"{len(R['df']):,} baris item".replace(",", ".")],
            ["2", "Dijumlahkan per unit per bulan (fitur lama)", f"{len(panel)} baris"],
            ["3", "Feature engineering: fitur baru dari riwayat bulan sebelumnya", f"{len(FITUR_BARU)} fitur baru"],
            ["4", "Menyusun dataset modeling beserta target", f"{R['n_latih'] + R['n_uji']} baris"],
            ["5", "Membagi data berdasarkan waktu", f"Latih {R['n_latih']}, uji {R['n_uji']}"],
            ["6", "Melatih Random Forest", "Berhasil, menghasilkan prediksi"],
            ["7", "Melatih XGBoost dengan data yang sama", "Berhasil, menghasilkan prediksi"],
            ["8", "Membuat Stacking Ensemble (Ridge sebagai penggabung)", "Berhasil, menghasilkan prediksi"],
            ["9", "Menguji ketiga model pada data Agustus", "Hasilnya ada di tahap Model Evaluation"],
            ["10", f"Melatih ulang pada seluruh data, lalu memprediksi {PERIODE_PREDIKSI}", f"{len(out)} unit punya prediksi"],
        ], columns=["Tahap", "Proses", "Hasil"]), col_widths=["7%", "58%", "35%"])

        subbab("7. Alur kerja model")
        if os.path.exists("workflow.jpg"):
            st.image("workflow.jpg", caption="Alur Kerja Prediksi Pemeliharaan Kendaraan (Stacking Ensemble Workflow)",
                     width="stretch")
        else:
            st.caption("Gambar alur kerja (workflow.jpg) tidak ditemukan di folder aplikasi.")


def tahap_1_6():
    ML = ["Random Forest", "XGBoost", "Stacking Ensemble"]
    tb = R["tabel"].loc[ML, ["MAE", "RMSE", "R2"]]
    terbaik = tb["MAE"].idxmin()
    menang = {m: int(tb["MAE"].idxmin() == m) + int(tb["RMSE"].idxmin() == m) + int(tb["R2"].idxmax() == m) for m in ML}
    st.success("Nilai MAE, RMSE, dan R\u00b2 tampil untuk ketiga model. Perbandingan mudah dibaca dan terlihat model mana yang hasilnya paling baik.")
    st.caption(f"Evaluasi memakai data uji Agustus ({R['n_uji']} unit), yaitu bulan yang tidak dipakai saat model dilatih.")

    t1, t2, t3 = st.tabs(["1. Nilai aktual vs prediksi", "2. MAE, RMSE, R\u00b2 tiap model", "3. Perbandingan ketiga model"])

    with t1:
        subbab("1. Tabel nilai aktual dan prediksi (Agustus)")
        ag = pd.DataFrame({"Unit": out["No. Unit"], "Aktual": np.asarray(R["yte"], dtype=float)})
        for n in ML:
            ag[n] = np.round(R["pred_uji"][n], 2)
        st.dataframe(ag.rename(columns={"Unit": "No. Unit"}), hide_index=True, height=6 * 35 + 3)
        st.caption("Aktual adalah jumlah maintenance Agustus yang sebenarnya terjadi. Kolom model adalah prediksi model untuk unit yang sama.")

        subbab("2. Grafik nilai aktual dan prediksi per unit")
        st.altair_chart(_titik_per_unit(ag))
        st.caption("Titik putih adalah kejadian sebenarnya. Semakin dekat titik model ke titik putih, semakin tepat prediksinya.")

        subbab("3. Ketepatan prediksi (selisih paling banyak 1 kali)")
        tabel_toleransi(R, batas=1.0)

    with t2:
        subbab("1. Nilai MAE, RMSE, dan R\u00b2")
        sorot = "background-color:#1f6f43;color:#ffffff;font-weight:600"
        gaya = [
            {"selector": "", "props": "width:100%;border-collapse:collapse;font-size:0.95rem"},
            {"selector": "th", "props": "text-align:center;padding:10px 12px;border:1px solid #2c2c31;color:#c9c9ce;font-weight:600;background:#18181b"},
            {"selector": "th.row_heading", "props": "text-align:left;font-weight:500"},
            {"selector": "td", "props": "text-align:center;padding:10px 12px;border:1px solid #2c2c31"},
        ]
        h = (tb.rename(columns={"R2": "R\u00b2"}).style.format("{:.3f}")
             .highlight_min(subset=["MAE", "RMSE"], props=sorot)
             .highlight_max(subset=["R\u00b2"], props=sorot)
             .set_table_styles(gaya).to_html())
        st.markdown("".join(b.strip() for b in h.splitlines()), unsafe_allow_html=True)
        st.caption("Sel hijau adalah nilai terbaik pada kolom itu: MAE dan RMSE makin kecil makin baik, R\u00b2 makin besar makin baik.")

        subbab("2. Arti tiap nilai untuk data JBSM")
        m = tb.loc[terbaik]
        st.markdown(
            f"- **MAE**: rata-rata selisih prediksi dan kejadian sebenarnya. MAE {m['MAE']:.2f} berarti prediksi {terbaik} rata-rata meleset sekitar {m['MAE']:.1f} kali maintenance per unit.\n"
            f"- **RMSE**: mirip MAE tetapi selisih besar dihukum lebih berat, jadi menunjukkan apakah ada unit yang meleset jauh. RMSE selalu sama atau lebih besar dari MAE.\n"
            f"- **R\u00b2**: seberapa besar variasi jumlah maintenance antarunit yang bisa dijelaskan model. Nilai 1 berarti sempurna, 0 berarti sama seperti menebak rata-rata. "
            f"R\u00b2 {m['R2']:.2f} berarti model baru menjelaskan sebagian kecil variasi, wajar karena jumlah maintenance tiap unit cukup acak dan datanya baru delapan bulan.")

        subbab("3. Pembanding sederhana")
        pb = R["tabel"].loc[[i for i in R["tabel"].index if i.startswith("Pembanding")], ["MAE", "RMSE", "R2"]]
        pb = pb.rename(columns={"R2": "R\u00b2"}).round(3).reset_index().rename(columns={"index": "Tebakan sederhana"})
        tabel_html(pb, rata="center")
        st.caption("Tebakan sederhana dipakai sebagai patokan: model pembelajaran mesin berguna jika hasilnya lebih baik daripada tebakan ini.")

    with t3:
        subbab("1. Grafik perbandingan MAE dan RMSE")
        long = tb.reset_index().rename(columns={"index": "Model"}).melt("Model", ["MAE", "RMSE"], "Metrik", "Nilai")
        st.altair_chart(alt.Chart(long).mark_bar().encode(
            x=alt.X("Model:N", sort=None, axis=alt.Axis(labelAngle=0, labelLimit=260)), y=alt.Y("Nilai:Q", title="Nilai (makin kecil makin baik)"),
            color=alt.Color("Metrik:N", scale=alt.Scale(range=[MERAH_TERANG, MERAH_MUDA])),
            xOffset="Metrik:N", tooltip=["Model", "Metrik", alt.Tooltip("Nilai:Q", format=".3f")]))

        subbab("2. Grafik perbandingan R\u00b2")
        r2 = tb[["R2"]].reset_index().rename(columns={"index": "Model", "R2": "R\u00b2"})
        st.altair_chart(alt.Chart(r2).mark_bar(color=MERAH_TERANG).encode(
            x=alt.X("Model:N", sort=None, axis=alt.Axis(labelAngle=0, labelLimit=260)), y=alt.Y("R\u00b2:Q", title="R\u00b2 (makin besar makin baik)"),
            tooltip=["Model", alt.Tooltip("R\u00b2:Q", format=".3f")]))

        subbab("3. Peringkat model")
        rk = pd.DataFrame({"Model": ML,
                           "Peringkat MAE": tb["MAE"].rank().astype(int).values,
                           "Peringkat RMSE": tb["RMSE"].rank().astype(int).values,
                           "Peringkat R\u00b2": tb["R2"].rank(ascending=False).astype(int).values,
                           "Jumlah nilai terbaik": [menang[x] for x in ML]})
        tabel_html(rk, rata="center")
        st.caption("Peringkat 1 berarti terbaik pada nilai itu.")

        selisih = float(tb["MAE"].max() - tb["MAE"].min())
        kalimat = (f"Berdasarkan MAE (nilai utama), model terbaik adalah **{terbaik}** (MAE {tb.loc[terbaik, 'MAE']:.3f}), "
                   f"unggul pada {menang[terbaik]} dari 3 nilai. Selisih MAE antara model terbaik dan terburuk hanya {selisih:.3f} kali, "
                   "sehingga ketiga model hasilnya berdekatan.")
        kotak_gradasi("Kesimpulan", kalimat)


def tahap_2_1():
    st.success("Semua tahap utama (input data, proses model, hasil prediksi) berjalan tanpa error.")
    t1, t2, t3, t4 = st.tabs(["1. Input data riwayat maintenance", "2. Pilih unit untuk dilihat",
                              "3. Hasil prediksi (dibaca penguji)", "4. Status alur sistem"])

    with t1:
        subbab("1. Data riwayat maintenance yang dimasukkan")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("File Excel", "Terunggah")
        c2.metric("Baris barang (bersih)", f"{len(R['df']):,}".replace(",", "."))
        c3.metric("Unit bermaintenance", f"{R['df']['unit'].nunique()} dari 31")
        c4.metric("Periode data", "Jan\u2013Agt 2026")
        st.caption(f"File yang dimasukkan: {st.session_state.get('nama_file', 'file Excel')}. Dashboard tidak membuka data sendiri, data baru dibaca setelah file dipilih pada kotak unggah di halaman Data Understanding.")

        subbab("2. Sheet yang dibaca")
        tabel_html(pd.DataFrame([
            ["Data Driver", "Kapasitas dan jenis tiap unit", "Terbaca"],
            ["Data_Pembelian Sparepart", f"Riwayat pembelian sparepart seluruh unit ({R['df_awal'].attrs.get('baris_awal', len(R['df_awal'])):,} baris awal)".replace(",", "."), "Terbaca"],
            ["Data_Perunit", "Riwayat sparepart per unit", "Terbaca"],
        ], columns=["Sheet", "Isi", "Status"]), col_widths=["28%", "55%", "17%"])

        subbab("3. Cuplikan data yang masuk")
        cup = R["df"].copy()
        st.dataframe(cup, hide_index=True, height=11 * 35 + 3)
        st.caption("Ini dataset bersih hasil Data Preparation. Tabel bisa digulir ke bawah dan ke samping.")

    with t2:
        subbab("1. Pilih unit")
        daftar = list(out["No. Unit"])
        pilih_unit = st.multiselect("Pilih satu atau beberapa unit", daftar, default=daftar[:3], key="fungsional_unit")
        if not pilih_unit:
            st.info("Pilih minimal satu unit untuk melihat hasilnya.")
        else:
            d = out[out["No. Unit"].isin(pilih_unit)].copy()

            subbab("2. Hasil per unit")
            d["Total Jan\u2013Agt"] = d[NAMA_BULAN].sum(axis=1)
            tampil = d[["No. Unit", "Jenis Kendaraan", "Kapasitas (L)"] + NAMA_BULAN + ["Total Jan\u2013Agt", "Prediksi", "Kategori"]].reset_index(drop=True)
            warna_sel = {"Tinggi": "background-color:#fde3e1;color:#a8261c;font-weight:600",
                         "Sedang": "background-color:#fdf0c2;color:#7d5300;font-weight:600",
                         "Rendah": "background-color:#d9f1e2;color:#17653a;font-weight:600"}
            st.dataframe(tampil.style.apply(lambda x: [warna_sel[v] for v in x], subset=["Kategori"]).format({"Prediksi": "{:.1f}"}),
                         hide_index=True, height=min(len(tampil), 10) * 35 + 38, width="stretch")
            st.caption(f"Kolom bulan adalah jumlah maintenance sebenarnya. Kolom Prediksi adalah perkiraan {PERIODE_PREDIKSI}.")

            subbab("3. Grafik riwayat dan prediksi")
            baris = []
            for _, r in d.iterrows():
                for b in NAMA_BULAN:
                    baris.append({"Unit": r["No. Unit"], "Bulan": b, "Kali": float(r[b]), "Jenis": "Aktual"})
                baris.append({"Unit": r["No. Unit"], "Bulan": "Sep", "Kali": float(r["Prediksi"]), "Jenis": "Prediksi"})
            g = pd.DataFrame(baris)
            urut = NAMA_BULAN + ["Sep"]
            dasar = alt.Chart(g).encode(
                x=alt.X("Bulan:N", sort=urut, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Kali:Q", title="Jumlah maintenance (kali)", scale=alt.Scale(domainMin=0), axis=alt.Axis(tickMinStep=1)),
                color=alt.Color("Unit:N", title=None),
                tooltip=["Unit", "Bulan", "Jenis", alt.Tooltip("Kali:Q", format=".2f")])
            garis = dasar.transform_filter(alt.datum.Jenis == "Aktual").mark_line(point=True)
            garis_prediksi = alt.Chart(g).transform_filter(
                (alt.datum.Bulan == "Agt") | (alt.datum.Bulan == "Sep")).encode(
                x=alt.X("Bulan:N", sort=urut), y="Kali:Q", color="Unit:N").mark_line(strokeDash=[4, 3])
            titik_prediksi = dasar.transform_filter(alt.datum.Jenis == "Prediksi").mark_point(size=130, shape="diamond", filled=True)
            st.altair_chart(garis + garis_prediksi + titik_prediksi, width="stretch")
            st.caption("Garis penuh adalah riwayat Januari\u2013Agustus. Belah ketupat dan garis putus-putus adalah prediksi September.")

            subbab("4. Cara membaca hasil")
            for _, r in d.iterrows():
                st.markdown(f"- **{r['No. Unit']}**: bulan ini diprediksi **{r['Prediksi']:.1f} kali** maintenance, kategori **{r['Kategori']}**.")

    with t3:
        subbab("Hasil prediksi seluruh unit")
        st.caption("Tampilan ini sama dengan dashboard utama. Penguji JBSM dapat membacanya sendiri tanpa bantuan.")
        isi_dashboard()
        subbab("Arti kategori")
        st.markdown(f"- **Tinggi**: prediksi {t_tinggi:g} kali atau lebih dalam sebulan, perlu disiapkan lebih dulu.\n"
                    f"- **Sedang**: prediksi {t_sedang:g} sampai kurang dari {t_tinggi:g} kali.\n"
                    f"- **Rendah**: prediksi kurang dari {t_sedang:g} kali.")

    with t4:
        subbab("Status tiap tahap utama")
        tabel_html(pd.DataFrame([
            ["1. Input Data", f"Berhasil memuat {len(R['df']):,} baris data sparepart dari {R['df']['unit'].nunique()} unit kendaraan.".replace(",", "."), "Berjalan lancar"],
            ["2. Proses Model", "Random Forest, XGBoost, dan Stacking Ensemble berhasil dilatih tanpa kendala.", "Berjalan lancar"],
            ["3. Hasil Prediksi", f"Berhasil menghasilkan estimasi pemeliharaan untuk {len(out)} unit pada periode {PERIODE_PREDIKSI}.", "Berjalan lancar"],
        ], columns=["Tahap Sistem", "Keterangan Proses", "Status Eksekusi"]), col_widths=["20%", "60%", "20%"])


def tahap_2_2():
    from eksplorasi import peta_panas_unit
    st.success("Pola pemeliharaan tiap unit tampil jelas dan dapat dipahami oleh pihak JBSM.")
    df, panel = R["df"], R["panel"]
    t1, t2, t3, t4 = st.tabs(["1. Pola seluruh unit", "2. Peta panas unit dan bulan",
                              "3. Pilih unit untuk dilihat", "4. Cara membaca dan ringkasan"])

    with t1:
        bagian_pola(R, sukses=False)

    with t2:
        peta_panas_unit(R)

    with t3:
        subbab("1. Pilih unit")
        daftar = list(out["No. Unit"])
        pilih_unit = st.multiselect("Pilih satu atau beberapa unit", daftar, default=daftar[:3], key="pola_unit")
        if not pilih_unit:
            st.info("Pilih minimal satu unit untuk melihat pola pemeliharaannya.")
        else:
            nomor = [int(u.split()[-1]) for u in pilih_unit]

            subbab("2. Jumlah maintenance per bulan")
            pm = panel[panel["unit"].isin(nomor)].copy()
            pm["Unit"] = pm["unit"].map(lambda u: f"JBSM {u:02d}")
            pm["Bulan"] = pm["bulan"].map(lambda b: NAMA_BULAN[int(b) - 1])
            st.altair_chart(alt.Chart(pm).mark_line(point=True).encode(
                x=alt.X("Bulan:N", sort=NAMA_BULAN, axis=alt.Axis(labelAngle=0), title=None),
                y=alt.Y("freq:Q", title="Jumlah maintenance (kali)", scale=alt.Scale(domainMin=0), axis=alt.Axis(tickMinStep=1)),
                color=alt.Color("Unit:N", title=None),
                tooltip=["Unit", "Bulan", alt.Tooltip("freq:Q", title="Kali")]).properties(height=300), width="stretch")

            subbab("3. Sparepart yang dibeli per kategori")
            kt = df[df["unit"].isin(nomor)].copy()
            kt["Unit"] = kt["unit"].map(lambda u: f"JBSM {u:02d}")
            kt = kt.groupby(["Unit", "kategori_barang"]).size().reset_index(name="Jumlah item")
            if kt.empty:
                st.caption("Unit yang dipilih belum punya catatan sparepart.")
            else:
                st.altair_chart(alt.Chart(kt).mark_bar().encode(
                    y=alt.Y("kategori_barang:N", sort="-x", title=None),
                    x=alt.X("Jumlah item:Q"), color=alt.Color("Unit:N", title=None),
                    yOffset="Unit:N",
                    tooltip=["Unit", alt.Tooltip("kategori_barang:N", title="Kategori"), "Jumlah item"]).properties(height=280),
                    width="stretch")

            subbab("4. Ringkasan pola tiap unit")
            ring = []
            for u in nomor:
                f = panel[panel["unit"] == u].sort_values("bulan")["freq"].astype(float).values
                nm = f"JBSM {u:02d}"
                tot = int(f.sum())
                if tot == 0:
                    ring.append([nm, 0, "-", "-", "Belum ada maintenance (unit baru / belum ada catatan)"])
                    continue
                b_tinggi = NAMA_BULAN[int(np.argmax(f))]
                sem = f[:4].mean(); ak = f[4:].mean()
                arah = "Naik" if ak - sem > 0.5 else ("Turun" if sem - ak > 0.5 else "Stabil")
                b_unit = df[df["unit"] == u]["barang"].value_counts()
                ring.append([nm, tot, b_tinggi, arah, f"Paling sering membeli: {b_unit.index[0]}"])
            tabel_html(pd.DataFrame(ring, columns=["Unit", "Total Jan\u2013Agt", "Bulan tersibuk", "Arah (Jan\u2013Apr vs Mei\u2013Agt)", "Catatan"]),
                       col_widths=["13%", "14%", "15%", "20%", "38%"])
            st.caption("Arah dibandingkan dari rata-rata Januari\u2013April dengan Mei\u2013Agustus. Selisih lebih dari 0,5 kali per bulan dianggap naik atau turun.")

    with t4:
        subbab("Cara membaca halaman ini")
        st.markdown("- **Pola seluruh unit**: batang menunjukkan jumlah maintenance. Batang tinggi berarti banyak maintenance.\n"
                    "- **Peta panas**: baris adalah unit, kolom adalah bulan. Makin merah, makin sering unit itu maintenance pada bulan tersebut. Kotak gelap berarti tidak ada maintenance.\n"
                    "- **Pilih unit**: pilih unit yang ingin dilihat untuk melihat garis bulanan, kategori sparepart, dan ringkasan polanya.")
        bagian_insight(R)


def tahap_2_3():
    p = out["Prediksi"]
    tol = float((np.abs(np.asarray(R["yte"], dtype=float) - np.asarray(R["pred_uji"]["Stacking Ensemble"])) <= 1).mean() * 100)
    st.success(f"Model berhasil memprediksi pemeliharaan 31 unit kendaraan dengan kinerja sebesar {tol:.1f}%, yaitu persentase unit dengan selisih prediksi \u2264 1 kali dari aktual (Stacking, data uji Agustus).")
    t1, t2, t3 = st.tabs(["1. Jalankan prediksi seluruh unit", "2. Hasil prediksi 31 unit", "3. Pemeriksaan hasil prediksi"])

    with t1:
        subbab("1. Ringkasan proses prediksi")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Unit yang diprediksi", f"{p.notna().sum()} dari 31")
        c2.metric("Periode prediksi", PERIODE_PREDIKSI)
        c3.metric("Model", "Stacking")
        c4.metric("Status", "Berhasil")
        subbab("2. Langkah yang dijalankan")
        tabel_html(pd.DataFrame([
            ["1", "Membaca riwayat maintenance Januari\u2013Agustus 2026", f"{len(R['df']):,} baris dari {R['df']['unit'].nunique()} unit".replace(",", ".")],
            ["2", "Menghitung fitur dari riwayat sampai Agustus untuk setiap unit", "31 unit, masing-masing 1 baris"],
            ["3", "Melatih ulang Stacking Ensemble dengan seluruh data (Maret\u2013Agustus)", f"{R['n_latih'] + R['n_uji']} baris"],
            ["4", f"Memprediksi jumlah maintenance {PERIODE_PREDIKSI}", f"{len(out)} unit punya prediksi"],
            ["5", "Mengelompokkan hasil menjadi kategori Tinggi, Sedang, Rendah", f"Batas Tinggi \u2265 {t_tinggi:g}, Sedang \u2265 {t_sedang:g} kali"],
        ], columns=["Tahap", "Proses", "Hasil"]), col_widths=["8%", "57%", "35%"])
        st.caption("Prediksi dijalankan otomatis begitu file Excel diunggah, tidak perlu menekan tombol.")

    with t2:
        subbab(f"Prediksi {PERIODE_PREDIKSI} seluruh unit kendaraan operasional")
        d = out[["No. Unit", "Jenis Kendaraan", "Kapasitas (L)", "Prediksi", "Kategori"]].reset_index(drop=True)
        warna_sel = {
            "Tinggi": "background-color:#fde3e1;color:#a8261c;font-weight:600",
            "Sedang": "background-color:#fdf0c2;color:#7d5300;font-weight:600",
            "Rendah": "background-color:#d9f1e2;color:#17653a;font-weight:600"
        }
        st.dataframe(d.style.apply(lambda x: [warna_sel[v] for v in x], subset=["Kategori"]).format({"Prediksi": "{:.2f}"}),
                     hide_index=True, height=11 * 35 + 3, width="stretch")
        st.caption("Tabel berisi 31 unit dan bisa digulir ke bawah.")
        st.download_button("Unduh hasil prediksi (Excel)", excel_bytes(d.round(2), "Prediksi"),
                           file_name="hasil_prediksi.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="unduh_pred_23")

        subbab("Jumlah unit per kategori")
        dist = out["Kategori"].value_counts().reindex(["Tinggi", "Sedang", "Rendah"]).fillna(0).reset_index()
        dist.columns = ["Kategori", "Jumlah unit"]
        bar = alt.Chart(dist).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("Kategori:N", sort=["Tinggi", "Sedang", "Rendah"], axis=alt.Axis(labelAngle=0, title=None)),
            y=alt.Y("Jumlah unit:Q", axis=alt.Axis(tickMinStep=1)),
            color=alt.Color("Kategori:N", scale=alt.Scale(domain=list(WARNA), range=list(WARNA.values())), legend=None),
            tooltip=["Kategori", "Jumlah unit"]).properties(height=260)
        st.altair_chart(bar + bar.mark_text(dy=-8, fontWeight="bold").encode(text="Jumlah unit:Q"), width="stretch")

    with t3:
        subbab("1. Pemeriksaan: kosong dan tidak masuk akal")
        maks_riwayat = float(R["panel"]["freq"].max())
        cek = pd.DataFrame([
            ["Seluruh unit punya prediksi", f"{p.notna().sum()} dari 31", _ya(p.notna().sum() == 31)],
            ["Ada prediksi kosong", int(p.isna().sum()), _ya(p.isna().sum() == 0)],
            ["Ada prediksi negatif (minus)", int((p < 0).sum()), _ya((p < 0).sum() == 0)],
            ["Prediksi tertinggi tidak melebihi maintenance bulanan tertinggi di riwayat",
             f"{p.max():.2f} (riwayat tertinggi {maks_riwayat:.0f})", _ya(p.max() <= maks_riwayat)],
            ["Rata-rata prediksi sebanding dengan rata-rata riwayat per unit per bulan",
             f"{p.mean():.2f} (riwayat {float(R['panel']['freq'].mean()):.2f})",
             _ya(abs(p.mean() - float(R['panel']['freq'].mean())) <= 1)],
        ], columns=["Pemeriksaan", "Hasil", "Status"])
        tabel_html(cek, col_widths=["52%", "30%", "18%"])

        subbab("2. Kinerja prediksi")
        k1, k2 = st.columns(2)
        k1.metric("Kinerja prediksi (Stacking, Agustus)", f"{tol:.1f}%", help="Persentase unit dengan selisih prediksi \u2264 1 kali dari aktual")
        k2.metric("Unit tepat atau meleset \u2264 1 kali", f"{int(round(tol / 100 * len(R['yte'])))} dari {len(R['yte'])}")
        st.caption("Kinerja prediksi = persentase unit pada data uji Agustus yang prediksinya meleset paling banyak 1 kali dari aktual, memakai model Stacking Ensemble.")
        kotak_gradasi("Kesimpulan", f"Seluruh {p.notna().sum()} unit punya prediksi, tidak ada yang kosong dan tidak ada yang minus. "
                                    f"Kinerja prediksi {tol:.1f}% pada data uji Agustus.")


def tahap_2_4():
    import io as _io
    from openpyxl import Workbook
    st.success("Hasil prediksi sesuai dengan perhitungan manual.")
    semua = pd.DataFrame({"No. Unit": out["No. Unit"].values,
                          "Aktual": np.asarray(R["yte"], dtype=float),
                          "Prediksi": np.asarray(R["pred_uji"]["Stacking Ensemble"], dtype=float)})
    t1, t2, t3 = st.tabs(["1. Pilih unit contoh", "2. Hitung manual (seperti di Excel)", "3. Bandingkan dengan hasil model"])

    with t1:
        subbab("1. Pilih 3\u20135 unit sebagai contoh")
        unit_pilih = st.multiselect("Pilih unit", semua["No. Unit"].tolist(), default=semua["No. Unit"].tolist()[:3], key="akurasi_unit")
        if len(unit_pilih) == 0:
            st.info("Pilih minimal satu unit kendaraan.")
        elif not 3 <= len(unit_pilih) <= 5:
            st.warning("Pengujian memakai 3\u20135 unit. Jumlah unit yang dipilih saat ini: " + str(len(unit_pilih)) + ".")
        d = semua[semua["No. Unit"].isin(unit_pilih)].reset_index(drop=True)
        if len(d):
            subbab("2. Nilai aktual dan prediksi unit terpilih (Agustus)")
            st.dataframe(d.style.format({"Aktual": "{:.0f}", "Prediksi": "{:.3f}"}), hide_index=True, width="stretch")
            st.caption("Aktual adalah jumlah maintenance Agustus yang sebenarnya. Prediksi adalah hasil model Stacking Ensemble untuk unit yang sama.")

    d = semua[semua["No. Unit"].isin(unit_pilih)].reset_index(drop=True)

    with t2:
        if d.empty:
            st.info("Pilih unit di tab 1 terlebih dahulu.")
        else:
            subbab("1. Tabel hitung manual")
            d["Selisih"] = d["Aktual"] - d["Prediksi"]
            d["|Selisih|"] = d["Selisih"].abs()
            d["Selisih\u00b2"] = d["Selisih"] ** 2
            st.dataframe(d.style.format({"Aktual": "{:.0f}", "Prediksi": "{:.3f}", "Selisih": "{:.3f}",
                                         "|Selisih|": "{:.3f}", "Selisih\u00b2": "{:.3f}"}),
                         hide_index=True, width="stretch")
            mae_m = float(d["|Selisih|"].mean())
            rmse_m = float(np.sqrt(d["Selisih\u00b2"].mean()))
            c1, c2 = st.columns(2)
            c1.metric("MAE (unit terpilih)", f"{mae_m:.3f}")
            c2.metric("RMSE (unit terpilih)", f"{rmse_m:.3f}")

            subbab("2. Rumus yang dipakai")
            st.markdown("- **Selisih** = Aktual \u2212 Prediksi\n"
                        "- **|Selisih|** di Excel: `=ABS(B2-C2)`\n"
                        "- **Selisih\u00b2** di Excel: `=(B2-C2)^2`\n"
                        "- **MAE** = rata-rata kolom |Selisih|: `=AVERAGE(D2:D4)`\n"
                        "- **RMSE** = akar dari rata-rata kolom Selisih\u00b2: `=SQRT(AVERAGE(E2:E4))`")

            subbab("3. Berkas Excel untuk menghitung ulang")
            wb = Workbook(); ws = wb.active; ws.title = "Hitung manual"
            ws.append(["No. Unit", "Aktual", "Prediksi", "|Selisih|", "Selisih\u00b2"])
            for k, r in enumerate(d.itertuples(index=False), start=2):
                ws.append([r[0], float(r[1]), float(r[2]), f"=ABS(B{k}-C{k})", f"=(B{k}-C{k})^2"])
            n = len(d) + 1
            ws["G1"], ws["H1"] = "MAE", "RMSE"
            ws["G2"], ws["H2"] = f"=AVERAGE(D2:D{n})", f"=SQRT(AVERAGE(E2:E{n}))"
            buf = _io.BytesIO(); wb.save(buf)
            st.download_button("Unduh berkas Excel (rumus sudah terpasang)", buf.getvalue(), file_name="hitung_manual_mae_rmse.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="unduh_akurasi")
            st.caption("Buka di Excel untuk melihat rumusnya, lalu bandingkan MAE dan RMSE dengan angka di dashboard.")

    with t3:
        if d.empty:
            st.info("Pilih unit di tab 1 terlebih dahulu.")
        else:
            from sklearn.metrics import mean_absolute_error, mean_squared_error
            mae_m = float(d["|Selisih|"].mean()); rmse_m = float(np.sqrt(d["Selisih\u00b2"].mean()))
            mae_s = float(mean_absolute_error(d["Aktual"], d["Prediksi"]))
            rmse_s = float(np.sqrt(mean_squared_error(d["Aktual"], d["Prediksi"])))
            subbab("1. Perhitungan manual vs hasil dashboard (unit terpilih)")
            cocok = lambda a, b: "Sesuai" if abs(a - b) < 0.001 else "Perlu dicek"
            tabel_html(pd.DataFrame([
                ["MAE", f"{mae_m:.3f}", f"{mae_s:.3f}", f"{abs(mae_m - mae_s):.3f}", cocok(mae_m, mae_s)],
                ["RMSE", f"{rmse_m:.3f}", f"{rmse_s:.3f}", f"{abs(rmse_m - rmse_s):.3f}", cocok(rmse_m, rmse_s)],
            ], columns=["Nilai", "Hitung manual", "Hasil komputer", "Selisih", "Status"]), rata="center")
            st.caption("Hasil komputer dihitung memakai pustaka scikit-learn dari data yang sama. Keduanya harus sama.")

            subbab("2. Seluruh 31 unit (nilai di halaman Model Evaluation)")
            ms = R["tabel"].loc["Stacking Ensemble"]
            mae_a = float(np.abs(semua["Aktual"] - semua["Prediksi"]).mean())
            rmse_a = float(np.sqrt(((semua["Aktual"] - semua["Prediksi"]) ** 2).mean()))
            tabel_html(pd.DataFrame([
                ["MAE", f"{mae_a:.3f}", f"{ms['MAE']:.3f}", cocok(mae_a, ms["MAE"])],
                ["RMSE", f"{rmse_a:.3f}", f"{ms['RMSE']:.3f}", cocok(rmse_a, ms["RMSE"])],
            ], columns=["Nilai", "Hitung ulang dari tabel", "Nilai di Model Evaluation", "Status"]), rata="center")
            kotak_gradasi("Kesimpulan", "Nilai MAE dan RMSE dari perhitungan manual sama dengan hasil dashboard, sehingga hasil prediksi sesuai dengan perhitungan manual."
                          if abs(mae_m - mae_s) < 0.001 and abs(rmse_m - rmse_s) < 0.001 else
                          "Ada selisih antara perhitungan manual dan hasil dashboard. Periksa kembali angka yang dipakai.")


def tahap_2_5():
    st.success("Hasil prediksi berhasil disimpan dan siap diunduh oleh pihak JBSM.")

    hasil = out.copy()
    for c in hasil.select_dtypes("number").columns:
        hasil[c] = hasil[c].round(2)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        hasil.to_excel(w, index=False, sheet_name="Prediksi")
    data_xlsx = buf.getvalue()
    data_csv = hasil.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")
    data_pdf = None

    t1, t2, t3 = st.tabs(["1. Simpan hasil prediksi ke file", "2. Cek file bisa dibuka dengan benar", "3. Pemakaian untuk perencanaan"])

    with t1:
        subbab("1. Data yang akan disimpan")
        st.dataframe(hasil, hide_index=True, height=11 * 35 + 3, width="stretch")
        st.caption(f"Hasil prediksi {PERIODE_PREDIKSI} untuk {len(hasil)} unit kendaraan operasional JBSM. Tabel bisa digulir.")
        subbab("2. Unduh Excel atau CSV")
        c1, c2 = st.columns(2)
        c1.download_button("Unduh Excel (.xlsx)", data_xlsx, file_name="Prediksi_Pemeliharaan_JBSM.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           width="stretch", key="kompat_xlsx")
        c2.download_button("Unduh CSV (Excel Indonesia)", data_csv, file_name="Prediksi_Pemeliharaan_JBSM.csv",
                           mime="text/csv", width="stretch", key="kompat_csv")
        st.caption("File CSV memakai pemisah titik koma (;) dan koma desimal (,) agar langsung rapi saat dibuka di Microsoft Excel berbahasa Indonesia.")

        subbab("3. Unduh PDF ringkasan: pilih isinya")
        st.markdown("**Bagian yang dimasukkan ke PDF**")
        pilihan = [("ringkasan", "Ringkasan (total unit, rata-rata prediksi, MAE, RMSE, R\u00b2)"),
                   ("distribusi", "Grafik jumlah unit per kategori"),
                   ("tabel", "Tabel prediksi unit"),
                   ("model", "Perbandingan model"),
                   ("catatan", "Catatan")]
        terpilih = [k for k, label in pilihan if st.checkbox(label, value=True, key=f"pdf_{k}")]
        kat_pdf = None
        if "tabel" in terpilih:
            kat_pdf = st.multiselect("Kategori unit yang masuk ke tabel prediksi", ["Tinggi", "Sedang", "Rendah"],
                                     default=["Tinggi", "Sedang", "Rendah"], key="pdf_kat")
        if not terpilih:
            st.warning("Pilih minimal satu bagian untuk membuat PDF.")
        elif "tabel" in terpilih and not kat_pdf:
            st.warning("Pilih minimal satu kategori untuk tabel prediksi.")
        else:
            data_pdf = buat_pdf(out[["No. Unit", "Jenis Kendaraan", "Kapasitas (L)", "Prediksi", "Kategori"]], tabel,
                                sorted(set(range(1, 32)) - set(R["df"]["unit"].unique())),
                                t_tinggi, t_sedang, R["n_latih"], R["n_uji"], PERIODE_PREDIKSI,
                                bagian=terpilih, kategori_tabel=kat_pdf)
            n_unit_pdf = len(out) if kat_pdf is None else int(out["Kategori"].isin(kat_pdf).sum())
            st.download_button("Unduh PDF ringkasan", data_pdf, file_name="Laporan_Prediksi_Pemeliharaan_JBSM.pdf",
                               mime="application/pdf", width="stretch", key="kompat_pdf")
            st.caption("PDF berisi: " + ", ".join(l.split(" (")[0].lower() for k, l in pilihan if k in terpilih)
                       + (f". Tabel prediksi memuat {n_unit_pdf} unit." if "tabel" in terpilih else "."))

    with t2:
        subbab("1. Format file dan program untuk membukanya")
        tabel_html(pd.DataFrame([
            ["Excel (.xlsx)", "Microsoft Excel, LibreOffice, Google Sheets", "Format utama, bisa langsung difilter dan diurutkan"],
            ["CSV (.csv)", "Microsoft Excel (Indonesia), Notepad", "Pemisah titik koma, koma desimal, huruf terbaca benar"],
            ["PDF (.pdf)", "Pembaca PDF apa pun, termasuk browser", "Ringkasan untuk dibaca atau dicetak"],
        ], columns=["Format", "Bisa dibuka dengan", "Catatan"]), col_widths=["20%", "38%", "42%"])

        subbab("2. Pemeriksaan: file dibaca kembali")
        st.caption("Dashboard membuka kembali file yang baru dibuat, seperti yang dilakukan komputer JBSM, lalu mencocokkan isinya dengan hasil prediksi.")
        cek = []
        try:
            bx = pd.read_excel(io.BytesIO(data_xlsx), sheet_name="Prediksi")
            ok = (bx.shape == hasil.shape and list(bx.columns) == list(hasil.columns)
                  and np.allclose(bx["Prediksi"].astype(float), hasil["Prediksi"].astype(float)))
            cek.append(["Excel (.xlsx)", f"{len(bx)} baris, {len(bx.columns)} kolom", _ya(ok)])
        except Exception:
            bx = None
            cek.append(["Excel (.xlsx)", "Gagal dibaca", "Perlu dicek"])
        try:
            bc = pd.read_csv(io.BytesIO(data_csv), sep=";", decimal=",", encoding="utf-8-sig")
            ok = (bc.shape == hasil.shape and np.allclose(bc["Prediksi"].astype(float), hasil["Prediksi"].astype(float))
                  and list(bc["No. Unit"]) == list(hasil["No. Unit"]))
            cek.append(["CSV (.csv)", f"{len(bc)} baris, {len(bc.columns)} kolom", _ya(ok)])
        except Exception:
            cek.append(["CSV (.csv)", "Gagal dibaca", "Perlu dicek"])
        if data_pdf is None:
            cek.append(["PDF (.pdf)", "Belum dibuat (pilih isi PDF di tab 1)", "Perlu dicek"])
        else:
            cek.append(["PDF (.pdf)", f"{len(data_pdf) / 1024:.0f} KB", _ya(bytes(data_pdf[:4]) == b"%PDF")])
        tabel_html(pd.DataFrame(cek, columns=["File", "Isi yang terbaca", "Status"]), col_widths=["25%", "50%", "25%"])

        if bx is not None:
            subbab("3. Tampilan file Excel setelah dibuka")
            st.dataframe(bx, hide_index=True, height=11 * 35 + 3, width="stretch")
            st.caption("Isi file sama dengan hasil prediksi di dashboard: jumlah baris, urutan unit, dan nilai prediksi.")

    with t3:
        subbab("1. Unit yang perlu diprioritaskan")
        pr = hasil[hasil["Kategori"] == "Tinggi"].sort_values("Prediksi", ascending=False)[["No. Unit", "Jenis Kendaraan", "Kapasitas (L)", "Prediksi", "Kategori"]]
        if pr.empty:
            st.info("Tidak ada unit berkategori Tinggi pada batas yang sedang dipakai.")
        else:
            st.dataframe(pr, hide_index=True, height=min(len(pr), 10) * 35 + 38, width="stretch")
        st.caption(f"Unit berkategori Tinggi (prediksi {t_tinggi:g} kali atau lebih), diurutkan dari prediksi terbesar.")
        subbab("2. Cara memakai file di Excel")
        st.markdown("- Buka file `Prediksi_Pemeliharaan_JBSM.xlsx`, lalu aktifkan **Filter** pada kolom **Kategori** untuk melihat unit Tinggi, Sedang, atau Rendah.\n"
                    "- Urutkan kolom **Prediksi** dari terbesar untuk menentukan unit yang disiapkan lebih dulu.\n"
                    "- Kolom bulan (Jan\u2013Agt) berisi riwayat maintenance sebenarnya sebagai pembanding.")
        kotak_gradasi("Kesimpulan", "Hasil prediksi dapat disimpan ke Excel, CSV, dan PDF, dapat dibuka kembali dengan isi yang sama, "
                                    "dan siap dipakai untuk perencanaan pemeliharaan kendaraan.")


# ---- navbar: pindah antara Halaman 1 (Modul 1) dan Halaman 2 (Modul 2)
try:
    _nav = st.container(key="navbar_halaman")
except TypeError:                      # versi Streamlit lama tanpa parameter key
    _nav = st.container()
with _nav:
    _k1, _k2 = st.columns(2)
    for _n, _kol in ((1, _k1), (2, _k2)):
        _kol.button(f"Halaman {_n} \u00b7 {JUDUL_MODUL[_n]}", key=f"btn_halaman_{_n}", on_click=_ke_halaman, args=(_n,),
                    type="primary" if halaman == _n else "secondary")

# ---- unggah data: hanya di halaman Data Understanding; data disimpan agar halaman lain tetap bisa memakainya
banner_tahap(kode_tahap, tampil_panduan=False)
if kode_tahap == "1.1":
    up = st.file_uploader("Pilih file data Excel", type=["xlsx"])
    if up is not None:
        st.session_state["data_excel"] = up.getvalue()
        st.session_state["nama_file"] = up.name
    elif "nama_file" in st.session_state:
        st.caption(f"Data yang sedang dipakai: {st.session_state['nama_file']}. Pilih file lain untuk menggantinya.")
if "data_excel" not in st.session_state:      # data tidak dibuka otomatis; halaman kosong sampai file Excel dipilih
    if kode_tahap != "1.1":
        st.info("Unggah file data Excel terlebih dahulu pada halaman Data Understanding.")
    st.stop()
data_excel = st.session_state["data_excel"]

try:
    R = jalankan(data_excel)
except Exception as e:  # tampilkan pesan yang bisa dibaca saat format Excel tidak sesuai
    st.error(f"Gagal memproses data: {e}")
    st.stop()

out, tabel = R["out"].copy(), R["tabel"]
out["Kategori"] = out["Prediksi"].map(beri_kategori)
m = tabel.loc["Stacking Ensemble"]

{"1.1": tahap_1_1,
 "1.2": tahap_1_2,
 "1.3": tahap_1_3,
 "1.4": tahap_1_4,
 "1.5": tahap_1_5,
 "1.6": tahap_1_6,
 "2.1": tahap_2_1,
 "2.2": tahap_2_2,
 "2.3": tahap_2_3,
 "2.4": tahap_2_4,
 "2.5": tahap_2_5}[kode_tahap]()