"""
Tab "Eksplorasi Data" + tabel persentase toleransi untuk dashboard prediksi pemeliharaan JBSM.
Simpan di folder yang sama dengan app.py (tidak perlu library tambahan).
"""
import contextlib
import io

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

NAMA_BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agt"]
BIRU = "#e0383f"   # merah tema JBSM (nama variabel lama dipertahankan)

# Penjelasan variabel (nama harus sama dengan kolom fitur pada app.py)
VARIABEL = [
    ("Target (y)", "Target", "Jumlah kejadian pemeliharaan (jumlah transaksi sparepart) satu unit pada bulan yang diprediksi."),
    ("kapasitas", "Input", "Kapasitas muatan kendaraan dalam liter (5.000 / 10.000 / 20.000)."),
    ("lag1_freq", "Input", "Jumlah maintenance unit pada 1 bulan sebelumnya."),
    ("lag2_freq", "Input", "Jumlah maintenance unit pada 2 bulan sebelumnya."),
    ("mean_freq", "Input", "Rata-rata jumlah maintenance per bulan sampai bulan terakhir yang diketahui."),
    ("max_freq", "Input", "Jumlah maintenance terbanyak dalam satu bulan pada riwayat unit."),
    ("lag1_item", "Input", "Jumlah jenis/baris barang sparepart pada 1 bulan sebelumnya."),
    ("lag1_qty", "Input", "Jumlah total barang sparepart pada 1 bulan sebelumnya."),
    ("lag1_n_kat", "Input", "Banyaknya kategori sparepart (ban, oli, filter, rem, listrik, lainnya) pada 1 bulan sebelumnya."),
    ("lag1_ban / lag1_oli / lag1_filter", "Input", "Jumlah item ban, oli, dan filter pada 1 bulan sebelumnya."),
    ("mean_item", "Input", "Rata-rata jumlah item sparepart per bulan pada riwayat unit."),
]


def excel_bytes(d, nama_sheet="Dataset bersih"):
    """DataFrame -> berkas Excel (.xlsx) dalam bentuk bytes, kolom dilebarkan agar mudah dibaca."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        d.to_excel(w, index=False, sheet_name=nama_sheet)
        ws = w.sheets[nama_sheet]
        for i, k in enumerate(d.columns, 1):
            lebar = min(max(len(str(k)), int(d[k].astype(str).str.len().quantile(0.9)) if len(d) else 0) + 2, 45)
            ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = lebar
        ws.freeze_panes = "A2"
    return buf.getvalue()


def _wadah(tabs, k):
    """Tab ke-k jika `tabs` diberikan, selain itu tanpa pembungkus (tampilan berurutan seperti biasa)."""
    return tabs[k] if tabs and tabs[k] is not None else contextlib.nullcontext()


def subbab(teks):
    """Judul bagian berupa pita merah transparan (gaya .subbab didefinisikan di app.py)."""
    st.markdown(f'<div class="subbab">{teks}</div>', unsafe_allow_html=True)



def kotak_gradasi(judul, isi_html):
    """Kotak ringkasan satu kolom: judul dan isi dalam satu kotak merah gelap transparan (gradasi)."""
    st.markdown(
        '<div style="background:linear-gradient(100deg,rgba(224,56,63,0.30) 0%,rgba(74,15,20,0.30) 55%,rgba(11,11,12,0.25) 100%);'
        'border-left:4px solid rgba(224,56,63,0.6);border-radius:8px;padding:14px 18px;margin-top:14px">'
        f'<div style="font-weight:700;margin-bottom:8px">{judul}</div>'
        f'<div style="font-weight:400;line-height:1.7">{isi_html}</div></div>', unsafe_allow_html=True)


def _bar(data, x, y, judul_x=None, horizontal=False, warna=BIRU, tinggi=260):
    if horizontal:
        c = alt.Chart(data).mark_bar(color=warna).encode(
            y=alt.Y(f"{y}:N", sort="-x", title=None), x=alt.X(f"{x}:Q", title=judul_x),
            tooltip=[y, x])
    else:
        c = alt.Chart(data).mark_bar(color=warna).encode(
            x=alt.X(f"{x}:N", sort=None, title=judul_x, axis=alt.Axis(labelAngle=0)),
            y=alt.Y(f"{y}:Q", axis=alt.Axis(tickMinStep=1)), tooltip=[x, y])
    return c.properties(height=tinggi)



def tabel_html(d, rata="left", hide_index=True, col_widths=None):
    """Tabel HTML (bukan st.dataframe): teks membungkus ke baris berikutnya dan tidak terpotong."""
    sty = d.style.format(escape="html")
    if hide_index:
        sty = sty.hide(axis="index")
    gaya = [
        {"selector": "", "props": "width:100%;border-collapse:collapse;font-size:0.95rem"},
        {"selector": "th", "props": f"text-align:{rata};padding:9px 12px;border:1px solid #2c2c31;color:#c9c9ce;font-weight:600;background:#18181b;vertical-align:top"},
        {"selector": "td", "props": f"text-align:{rata};padding:9px 12px;border:1px solid #2c2c31;vertical-align:top;white-space:normal;word-break:break-word"},
    ]
    
    # Pengaturan lebar kolom kustom jika diberikan
    if col_widths:
        for i, w in enumerate(col_widths):
            gaya.append({"selector": f"th:nth-child({i+1}), td:nth-child({i+1})", "props": f"width:{w}"})

    html = sty.set_table_styles(gaya).to_html()
    html = html.replace("<table", '<table style="width:100%;border-collapse:collapse"', 1)
    st.markdown("".join(b.strip() for b in html.splitlines()), unsafe_allow_html=True)


def bagian_kualitas(R, nomor=False, tabs=None):
    """Ringkasan data dan pemeriksaan kualitas (UAT-1.1 dan 1.2)."""
    df = R["df"]
    awal = R.get("df_awal", df)      # penulisan sebelum diseragamkan, untuk melihat apa yang dirapikan
    tampil0 = tabs is None or tabs[0] is not None
    with _wadah(tabs, 0):
        if tampil0:
            subbab("1. Pemeriksaan kualitas data" if nomor else "Kualitas data")
        kunci = ["unit", "bulan", "transaksi", "barang", "jumlah", "satuan"]
        n_dup = int(df.duplicated(subset=kunci).sum())
        kosong_barang = int(df["barang"].isna().sum())
        kosong_jumlah = int(df["jumlah"].isna().sum())
        kosong_satuan = int(df["satuan"].isna().sum())
        tgl_terisi = df["tanggal"].notna().mean() * 100
        tanpa_unit_bulan = int((df["unit"].isna() | df["bulan"].isna()).sum())
        nama_asli = awal["barang"].astype(str).str.strip()
        nama_norm = nama_asli.str.lower().str.replace(r"\s+", " ", regex=True)
        ragam_nama = nama_asli.groupby(nama_norm).agg(lambda s: sorted(set(s)))
        ragam_nama = ragam_nama[ragam_nama.map(len) > 1]
        ada = set(df["unit"].unique())
        tanpa_catatan = sorted(set(range(1, 32)) - ada)

        if tampil0:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Baris item sparepart", f"{len(df):,}".replace(",", "."))
            c2.metric("Jumlah transaksi", f"{df['transaksi'].nunique():,}".replace(",", "."))
            c3.metric("Unit punya catatan", f"{len(ada)} dari 31")
            c4.metric("Bulan tercakup", "Jan–Agt")

            cek = pd.DataFrame([
                ["Baris duplikat penuh (unit, bulan, transaksi, barang, jumlah, satuan sama)", n_dup,
                 "Sesuai" if n_dup == 0 else "Perlu dicek (bisa pembelian ganda yang sah)"],
                ["Nama barang kosong", kosong_barang, "Sesuai" if kosong_barang == 0 else "Perlu ditangani"],
                ["Jumlah barang kosong", kosong_jumlah, "Sesuai" if kosong_jumlah == 0 else "Perlu ditangani"],
                ["Satuan kosong", kosong_satuan, "Sesuai" if kosong_satuan == 0 else "Perlu ditangani"],
                ["Baris item tanpa nomor unit atau bulan (setelah kode non-JBSM dikecualikan)", tanpa_unit_bulan,
                 "Sesuai" if tanpa_unit_bulan == 0 else "Perlu ditangani"],
                ["Nama sparepart yang sama tetapi penulisannya berbeda (huruf besar/kecil atau spasi)", len(ragam_nama),
                 "Sesuai" if len(ragam_nama) == 0 else "Sudah diseragamkan pada dataset bersih (daftar di bawah)"],
                ["Tanggal terisi dan terbaca (%)", f"{tgl_terisi:.0f}%",
                 "Sesuai" if tgl_terisi >= 95 else "Analisis memakai label bulan, bukan tanggal"],
                ["Transaksi dengan kode bukan \"JBSM NN\" (dikecualikan)",
                 ", ".join(f"{k}: {v}" for k, v in df.attrs.get("dikecualikan", {}).items()) or "0",
                 "Sesuai" if not df.attrs.get("dikecualikan") else "Bukan unit JBSM, tidak dihitung. Mohon dikonfirmasi ke pemilik data"],
                ["Unit tanpa catatan", ", ".join(f"JBSM {u:02d}" for u in tanpa_catatan) or "-",
                 "Sesuai" if not tanpa_catatan else "Riwayat dianggap 0 (unit masih baru dan belum ada maintenance kendaraan)"],
            ], columns=["Pemeriksaan", "Hasil", "Status"])
            cek["Hasil"] = cek["Hasil"].astype(str)   # kolom campuran angka dan teks
            tabel_html(cek)
            st.caption("Data tidak dihapus atau diubah oleh pemeriksaan ini. Hasilnya dipakai sebagai catatan kualitas data.")

    with _wadah(tabs, 1):
        # ---- daftar satuan barang (langsung tampil)
        subbab(("2. " if nomor else "") + "Daftar satuan barang (sebelum diseragamkan)")
        s_asli = awal["satuan"].astype(str).str.strip()
        s_norm = s_asli.str.lower()
        jml = s_norm.value_counts()
        ragam = s_asli.groupby(s_norm).agg(lambda s: ", ".join(sorted(set(s))))
        tabel_satuan = pd.DataFrame({
            "Satuan": [u.capitalize() for u in jml.index],
            "Jumlah baris": [f"{n:,}".replace(",", ".") for n in jml.values],
            "Persentase": [f"{n / len(df) * 100:.1f}%" for n in jml.values],
            "Penulisan asli di data": [ragam[u] for u in jml.index],
        })
        tabel_html(tabel_satuan)
        st.caption(f"Ada {len(jml)} jenis satuan. Pada dataset bersih, penulisannya diseragamkan (huruf kecil, spasi dirapikan). "
                   "Jenis satuannya sendiri dibiarkan karena memang berbeda (pcs, set, botol, dan seterusnya).")

    with _wadah(tabs, 2):
        # ---- penulisan nama sparepart
        subbab(("3. " if nomor else "") + "Penulisan nama sparepart (sebelum diseragamkan)")
        if len(ragam_nama) == 0:
            st.success("Tidak ada nama sparepart yang sama dengan penulisan berbeda.")
        else:
            jumlah_baris = nama_norm.map(nama_norm.value_counts())
            tb = pd.DataFrame({
                "Nama sparepart": ragam_nama.index,
                "Ragam penulisan di data": [" | ".join(v) for v in ragam_nama.values],
                "Jumlah baris": [int((nama_norm == n).sum()) for n in ragam_nama.index],
            }).sort_values("Jumlah baris", ascending=False)
            tb["Jumlah baris"] = tb["Jumlah baris"].astype(str)
            st.dataframe(tb, hide_index=True, height=min(len(tb) + 1, 11) * 35 + 3)
            st.caption(f"{len(tb)} nama sparepart punya penulisan lebih dari satu. Pembaca data menganggap semuanya satu barang yang sama "
                       "saat mengelompokkan kategori. Pada dataset bersih, penulisannya sudah diseragamkan.")


def bagian_dataset_bersih(R, nomor=False, tabs=None):
    """Catatan proses cleaning dan dataset bersih yang dipakai tahap berikutnya (Feature Engineering)."""
    df, awal = R["df"], R.get("df_awal", R["df"])
    a = df.attrs
    n_dup = int(df.duplicated(subset=["unit", "bulan", "transaksi", "barang", "jumlah", "satuan"]).sum())
    tgl = df["tanggal"].notna().mean() * 100
    asing = a.get("dikecualikan", {})
    dibuang = a.get("baris_awal", len(df)) - len(df)
    tanpa_catatan = sorted(set(range(1, 32)) - set(df["unit"].unique()))
    rb = lambda n: f"{int(n):,}".replace(",", ".")

    with _wadah(tabs, 0):
        subbab(("4. " if nomor else "") + "Catatan proses cleaning")
        langkah = pd.DataFrame([
            ["Menyusun tiga blok kolom (Jan–Mar, Apr–Jun, Jul–Agt) menjadi satu tabel", f"{rb(a.get('baris_awal', len(df)))} baris item sparepart", "Selesai"],
            ["Mengisi sel gabungan (unit, bulan, tanggal, driver) ke bawah agar setiap baris lengkap", "Seluruh baris", "Selesai"],
            ["Menandai satu transaksi dari satu sel No. Unit yang terisi", f"{rb(a.get('transaksi_awal', df['transaksi'].nunique()))} transaksi", "Selesai"],
            ["Mengeluarkan kode selain \"JBSM NN\" karena bukan unit JBSM",
             (", ".join(f"{k}: {v} transaksi" for k, v in asing.items()) or "Tidak ada") + f" ({rb(dibuang)} baris dikeluarkan)", "Selesai"],
            ["Menyeragamkan penulisan nama barang (spasi dirapikan, huruf kecil)",
             f"Nama barang unik {rb(a.get('nama_sebelum', 0))} menjadi {rb(a.get('nama_sesudah', 0))} (penulisan yang hanya beda huruf besar/kecil atau spasi digabung)", "Selesai"],
            ["Menyeragamkan penulisan satuan (spasi dirapikan, huruf kecil)",
             f"Seluruh satuan ditulis huruf kecil. Jenis satuan {a.get('satuan_sebelum', '-')} menjadi {a.get('satuan_sesudah', '-')}", "Selesai"],
            ["Mengisi jumlah barang yang kosong dengan 1", f"{rb(a.get('jumlah_kosong_diisi', 0))} baris", "Selesai"],
            ["Mengambil bulan dari label \"Bulan …\" pada Excel", f"Tanggal hanya terbaca ±{tgl:.0f}%, jadi analisis memakai label bulan", "Catatan"],
            ["Pencilan (outlier) dicek dengan aturan IQR", "Ditandai dan dipertahankan karena merupakan pembelian nyata (lihat bagian Pencilan di tab ini)", "Catatan"],
            ["Baris duplikat dicek, tidak dihapus", f"{rb(n_dup)} baris (bisa pembelian ganda yang sah)", "Selesai"],
            ["Unit tanpa catatan sparepart", (", ".join(f"JBSM {u:02d}" for u in tanpa_catatan) or "Tidak ada") +
             (": datanya kosong karena unit masih baru dan belum ada maintenance kendaraan, riwayatnya dianggap 0" if tanpa_catatan else ""), "Catatan"],
        ], columns=["Langkah cleaning", "Hasil", "Status"])
        tabel_html(langkah, col_widths=["42%", "46%", "12%"])

    with _wadah(tabs, 1):
        subbab(("5. " if nomor else "") + "Dataset bersih (dipakai untuk tahap berikutnya)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Baris sebelum cleaning", rb(a.get("baris_awal", len(awal))))
        c2.metric("Baris dikeluarkan", rb(dibuang))
        c3.metric("Baris dataset bersih", rb(len(df)))
        c4.metric("Unit punya catatan", f"{df['unit'].nunique()} dari 31")
        bersih = df.drop(columns=["driver", "nopol"]).copy()
        bersih["tanggal"] = bersih["tanggal"].dt.strftime("%d-%m-%Y").fillna("-")
        st.dataframe(bersih, hide_index=True, height=11 * 35 + 3)
        st.caption("Kolom nama driver dan nomor polisi disembunyikan (data pribadi). Tabel bisa digulir. Dataset inilah yang diolah menjadi variabel pada tahap Feature Engineering.")
        st.download_button("Unduh dataset bersih (Excel)", excel_bytes(bersih),
                           file_name="dataset_bersih.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="unduh_bersih_dp")


def bagian_sebelum_cleaning(R):
    """Data hasil pembacaan Excel sebelum dibersihkan (penulisan nama dan satuan masih apa adanya)."""
    df, awal = R["df"], R.get("df_awal", R["df"])
    a = df.attrs
    rb = lambda n: f"{int(n):,}".replace(",", ".")
    subbab("Dataset gabungan seluruh unit")
    c1, c2, c3 = st.columns(3)
    c1.metric("Baris pada Excel", rb(a.get("baris_awal", len(awal))))
    c2.metric("Baris dibaca sebagai unit JBSM", rb(len(awal)))
    c3.metric("Nama barang unik (sebelum)", rb(a.get("nama_sebelum", awal["barang"].nunique())))
    mentah = awal.drop(columns=[c for c in ["driver", "nopol"] if c in awal.columns]).copy()
    if "tanggal" in mentah.columns:
        mentah["tanggal"] = pd.to_datetime(mentah["tanggal"], errors="coerce").dt.strftime("%d-%m-%Y").fillna("-")
    st.dataframe(mentah, hide_index=True, height=11 * 35 + 3)
    st.caption("Ini dataset gabungan seluruh unit: tiga blok kolom pada Excel sudah disusun menjadi satu tabel, tetapi belum dibersihkan (penulisan nama barang dan satuan masih apa adanya). "
               "Kolom nama driver dan nomor polisi disembunyikan. Tabel bisa digulir.")


def bagian_perbandingan_visual(R):
    """Perbandingan sebelum dan sesudah cleaning dalam grafik."""
    df, awal = R["df"], R.get("df_awal", R["df"])
    a = df.attrs
    SEB, SES = "Sebelum", "Sesudah"
    warna = alt.Scale(domain=[SEB, SES], range=["#f0a3a6", BIRU])

    subbab("Jumlah data sebelum dan sesudah cleaning")
    jml = pd.DataFrame([
        ["Baris item", SEB, a.get("baris_awal", len(awal))], ["Baris item", SES, len(df)],
        ["Transaksi", SEB, a.get("transaksi_awal", df["transaksi"].nunique())], ["Transaksi", SES, df["transaksi"].nunique()],
    ], columns=["Ukuran", "Kondisi", "Jumlah"])
    ch = alt.Chart(jml).mark_bar().encode(
        x=alt.X("Ukuran:N", title=None, axis=alt.Axis(labelAngle=0)), xOffset="Kondisi:N",
        y=alt.Y("Jumlah:Q"), color=alt.Color("Kondisi:N", scale=warna, title=None),
        tooltip=["Ukuran", "Kondisi", "Jumlah"]).properties(height=260)
    st.altair_chart(ch + ch.mark_text(dy=-8, fontWeight="bold").encode(text="Jumlah:Q", y="Jumlah:Q", color=alt.value("#ffffff")), width="stretch")
    st.caption("Selisihnya adalah baris dan transaksi dengan kode selain \"JBSM NN\" yang dikeluarkan karena bukan unit JBSM.")

    kiri, kanan = st.columns(2)
    with kiri:
        st.markdown("**Nama barang unik**")
        nb = pd.DataFrame({"Kondisi": [SEB, SES],
                           "Jumlah": [a.get("nama_sebelum", awal["barang"].nunique()), a.get("nama_sesudah", df["barang"].nunique())]})
        c = alt.Chart(nb).mark_bar().encode(x=alt.X("Kondisi:N", sort=[SEB, SES], title=None, axis=alt.Axis(labelAngle=0)),
                                            y=alt.Y("Jumlah:Q"), color=alt.Color("Kondisi:N", scale=warna, legend=None),
                                            tooltip=["Kondisi", "Jumlah"]).properties(height=240)
        st.altair_chart(c + c.mark_text(dy=-8, fontWeight="bold").encode(text="Jumlah:Q", color=alt.value("#ffffff")), width="stretch")
        st.caption("Penulisan yang hanya beda huruf besar/kecil atau spasi digabung.")
    with kanan:
        st.markdown("**Transaksi yang dikeluarkan menurut kode**")
        asing = a.get("dikecualikan", {})
        if asing:
            dk = pd.DataFrame({"Kode": list(asing.keys()), "Transaksi": list(asing.values())})
            c = alt.Chart(dk).mark_bar(color=BIRU).encode(x=alt.X("Kode:N", sort="-y", title=None, axis=alt.Axis(labelAngle=0)),
                                                         y=alt.Y("Transaksi:Q", axis=alt.Axis(tickMinStep=1)),
                                                         tooltip=["Kode", "Transaksi"]).properties(height=240)
            st.altair_chart(c + c.mark_text(dy=-8, fontWeight="bold").encode(text="Transaksi:Q", color=alt.value("#ffffff")), width="stretch")
            st.caption("Kode selain JBSM NN tidak dihitung sebagai unit JBSM.")
        else:
            st.caption("Tidak ada transaksi yang dikeluarkan.")

    subbab("Penulisan satuan barang sebelum dan sesudah")
    kunci = lambda x: x.astype(str).str.strip().str.lower()
    sa = awal.groupby(kunci(awal["satuan"])).agg(Jumlah=("satuan", "size"), Tulisan=("satuan", lambda x: " | ".join(sorted(set(x.astype(str).str.strip()))))).reset_index()
    sa.columns = ["Satuan", "Jumlah", "Tulisan"]
    sa["Kondisi"] = SEB
    ss = df.groupby(kunci(df["satuan"])).agg(Jumlah=("satuan", "size"), Tulisan=("satuan", lambda x: " | ".join(sorted(set(x.astype(str).str.strip()))))).reset_index()
    ss.columns = ["Satuan", "Jumlah", "Tulisan"]
    ss["Kondisi"] = SES
    sat = pd.concat([sa, ss], ignore_index=True)
    urut = sa.sort_values("Jumlah", ascending=False)["Satuan"].tolist()
    c = alt.Chart(sat).mark_bar().encode(
        x=alt.X("Satuan:N", sort=urut, title="Satuan barang", axis=alt.Axis(labelAngle=0)), xOffset=alt.XOffset("Kondisi:N", sort=[SEB, SES]),
        y=alt.Y("Jumlah:Q", title="Jumlah baris", scale=alt.Scale(type="sqrt")),
        color=alt.Color("Kondisi:N", scale=warna, title=None, sort=[SEB, SES]),
        tooltip=["Satuan", "Kondisi", alt.Tooltip("Tulisan:N", title="Penulisan"), "Jumlah"]).properties(height=280)
    st.altair_chart(c + c.mark_text(dy=-8, fontSize=10, fontWeight="bold").encode(text="Jumlah:Q", color=alt.value("#ffffff")), width="stretch")
    banding = sa[["Satuan", "Tulisan", "Jumlah"]].rename(columns={"Tulisan": "Penulisan sebelum"}).merge(
        ss[["Satuan", "Tulisan"]].rename(columns={"Tulisan": "Penulisan sesudah"}), on="Satuan", how="left").sort_values("Jumlah", ascending=False)
    banding = banding.rename(columns={"Satuan": "Satuan baku", "Jumlah": "Jumlah baris"})
    tabel_html(banding, rata="center", col_widths=["18%", "32%", "32%", "18%"])
    st.caption("Tinggi batang memakai skala akar agar satuan yang jarang tetap terlihat. Jumlah baris tiap satuan tidak berubah; "
               "yang diseragamkan adalah penulisannya (huruf besar/kecil dan spasi), sehingga satu satuan hanya punya satu penulisan.")

    subbab("Contoh nama sparepart yang penulisannya digabung")
    norm = awal["barang"].astype(str).str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
    tmp = pd.DataFrame({"asli": awal["barang"].astype(str).str.strip(), "baku": norm})
    grp = tmp.groupby("baku")["asli"].agg(lambda x: sorted(set(x)))
    grp = grp[grp.map(len) > 1]
    if grp.empty:
        st.caption("Tidak ada nama sparepart yang perlu digabung.")
    else:
        ct = pd.DataFrame({"Nama setelah cleaning": grp.index,
                           "Penulisan sebelum cleaning": [" | ".join(v) for v in grp.values],
                           "Jumlah variasi": grp.map(len).values}).sort_values("Jumlah variasi", ascending=False)
        st.dataframe(ct, hide_index=True, height=11 * 35 + 3)
        st.caption(f"{len(ct)} nama sparepart punya lebih dari satu penulisan sebelum cleaning. Tabel bisa digulir.")


def bagian_kosong_ganda(R):
    """UAT Data Preparation langkah 2: cek data kosong dan ganda."""
    df = R["df"]
    a = df.attrs
    kunci = ["unit", "bulan", "transaksi", "barang", "jumlah", "satuan"]
    n_dup = int(df.duplicated(subset=kunci).sum())
    awal_kosong = int(a.get("jumlah_kosong_diisi", 0))
    subbab("Data kosong dan data ganda")
    c1, c2, c3 = st.columns(3)
    c1.metric("Baris item sparepart", f"{len(df):,}".replace(",", "."))
    c2.metric("Baris ganda penuh", n_dup)
    c3.metric("Sel kosong (barang, jumlah, satuan)", int(df[["barang", "jumlah", "satuan"]].isna().sum().sum()))
    cek = pd.DataFrame([
        ["Baris duplikat penuh (unit, bulan, transaksi, barang, jumlah, satuan sama)", n_dup,
         "Sesuai" if n_dup == 0 else "Perlu dicek (bisa pembelian ganda yang sah)"],
        ["Nama barang kosong", int(df["barang"].isna().sum()), "Sesuai" if df["barang"].isna().sum() == 0 else "Perlu ditangani"],
        ["Jumlah barang kosong", int(df["jumlah"].isna().sum()),
         "Sesuai" + (f" ({awal_kosong} sel kosong sudah diisi 1 saat cleaning)" if awal_kosong else "") if df["jumlah"].isna().sum() == 0 else "Perlu ditangani"],
        ["Satuan kosong", int(df["satuan"].isna().sum()), "Sesuai" if df["satuan"].isna().sum() == 0 else "Perlu ditangani"],
    ], columns=["Pemeriksaan", "Hasil", "Status"])
    cek["Hasil"] = cek["Hasil"].astype(str)
    tabel_html(cek, col_widths=["52%", "12%", "36%"])
    st.caption("Baris duplikat tidak dihapus otomatis karena pembelian barang yang sama pada transaksi yang sama bisa saja sah.")


def bagian_format(R):
    """UAT Data Preparation langkah 3 (bagian tanggal): format tanggal terbaca."""
    df = R["df"]
    tgl = df["tanggal"].notna().mean() * 100
    subbab("Format tanggal")
    c1, c2 = st.columns(2)
    c1.metric("Tanggal terbaca", f"{tgl:.0f}%")
    c2.metric("Bulan terbaca", f"{df['bulan'].notna().mean() * 100:.0f}%")
    st.caption("Tanggal pada Excel baru terbaca sebagian, sedangkan bulan terbaca seluruhnya dari label \"Bulan \u2026\". "
               "Karena itu analisis dan model memakai bulan, bukan tanggal.")


def bagian_nomor_periode(R):
    """UAT Data Preparation langkah 4: setiap data punya nomor unit dan periode."""
    df = R["df"]
    tanpa = int((df["unit"].isna() | df["bulan"].isna()).sum())
    subbab("Nomor unit dan periode")
    c1, c2, c3 = st.columns(3)
    c1.metric("Baris tanpa nomor unit", int(df["unit"].isna().sum()))
    c2.metric("Baris tanpa periode (bulan)", int(df["bulan"].isna().sum()))
    c3.metric("Unit punya catatan", f"{df['unit'].nunique()} dari 31")
    if tanpa == 0:
        st.success("Setiap baris data punya nomor unit dan periode.")
    else:
        st.warning(f"{tanpa} baris belum punya nomor unit atau periode.")
    kiri, kanan = st.columns(2)
    with kiri:
        st.markdown("**Jumlah baris per bulan**")
        pb = df.groupby("bulan").size().reindex(range(1, 9)).fillna(0).astype(int).reset_index()
        pb.columns = ["no", "Jumlah baris"]
        pb["Bulan"] = NAMA_BULAN
        c = alt.Chart(pb).mark_bar(color=BIRU, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("Bulan:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("Jumlah baris:Q"),
            tooltip=["Bulan", "Jumlah baris"]).properties(height=240)
        st.altair_chart(c + c.mark_text(dy=-8, fontWeight="bold").encode(text="Jumlah baris:Q", color=alt.value("#ffffff")), width="stretch")
    with kanan:
        st.markdown("**Jumlah baris per unit**")
        pu = df.groupby("unit").size().reindex(range(1, 32)).fillna(0).astype(int).reset_index()
        pu.columns = ["unit", "Jumlah baris"]
        pu["No. Unit"] = pu["unit"].map(lambda u: f"JBSM {u:02d}")
        st.dataframe(pu[["No. Unit", "Jumlah baris"]], hide_index=True, height=11 * 35 + 3)
    kosong = sorted(set(range(1, 32)) - set(df["unit"].unique()))
    if kosong:
        st.caption(", ".join(f"JBSM {u:02d}" for u in kosong) + " tidak punya baris data karena unit masih baru dan belum ada maintenance kendaraan. Riwayatnya dianggap 0.")


def bagian_pencilan(R):
    """Pencilan (outlier) dengan aturan IQR: ditandai dan dipertahankan."""
    df = R["df"]
    data = _variabel_eda(R)
    subbab("Pencilan (outlier)")
    baris = []
    for nama, s in data.items():
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        bb, ba = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((s > ba) | (s < bb)).sum())
        baris.append([nama, _fmt(q1), _fmt(q3), _fmt(max(bb, s.min())), _fmt(ba), str(n_out), _fmt(s.max())])
    tabel_html(pd.DataFrame(baris, columns=["Data", "Q1", "Q3", "Batas bawah", "Batas atas", "Jumlah pencilan", "Nilai terbesar"]),
               rata="center", col_widths=["34%", "8%", "8%", "12%", "12%", "13%", "13%"])
    st.caption("Pencilan adalah nilai di atas Q3 + 1,5 \u00d7 IQR atau di bawah Q1 \u2212 1,5 \u00d7 IQR. "
               "Pada jumlah barang per baris hampir semua nilainya 1, sehingga batas atasnya rendah dan banyak baris tertandai; yang benar-benar ekstrem hanya beberapa baris di bawah ini.")
    st.markdown("**10 baris dengan jumlah barang terbesar**")
    top = df.nlargest(10, "jumlah")[["unit", "bulan", "barang", "jumlah", "satuan"]].copy()
    top["Unit"] = top["unit"].map(lambda u: f"JBSM {u:02d}")
    top["Bulan"] = top["bulan"].map(lambda b: NAMA_BULAN[int(b) - 1])
    top = top[["Unit", "Bulan", "barang", "jumlah", "satuan"]].rename(columns={"barang": "Nama sparepart", "jumlah": "Jumlah", "satuan": "Satuan"})
    top["Jumlah"] = top["Jumlah"].astype(float).map(_fmt)
    tabel_html(top, rata="center", col_widths=["14%", "12%", "44%", "15%", "15%"])
    kotak_gradasi("Keputusan penanganan",
                  "Pencilan ditandai dan dipertahankan, tidak dihapus dan tidak diubah. Data berasal dari pembelian sparepart yang nyata, "
                  "sehingga jumlah besar (misalnya pembelian banyak sekaligus) adalah kejadian sebenarnya. Menghapusnya akan menghilangkan riwayat maintenance. "
                  "Dengan begitu hasil model tidak berubah.")


def _modus(s):
    m = s.mode()
    return ", ".join(f"{v:g}" for v in m.head(2)) + (" dst" if len(m) > 2 else "")


def _arah(skew):
    if skew > 0.5:
        return "Condong ke kanan: sebagian kecil nilainya jauh lebih besar"
    if skew < -0.5:
        return "Condong ke kiri: sebagian kecil nilainya jauh lebih kecil"
    return "Cukup simetris"


def bagian_insight(R):
    """Ringkasan pola dalam kalimat sederhana (UAT: pola dan insight masuk akal menurut JBSM)."""
    df, panel = R["df"], R["panel"]
    per_bulan = panel.groupby("bulan")["freq"].sum()
    per_unit = panel.groupby("unit")["freq"].sum().sort_values(ascending=False)
    kat = df["kategori_barang"].value_counts()
    nama = df["barang"].astype(str).str.strip().str.lower().str.replace(r"\s+", " ", regex=True).value_counts()
    kat_utama = kat.drop("lainnya", errors="ignore")
    fm = panel["freq"].astype(float)
    b_max, b_min = int(per_bulan.idxmax()), int(per_bulan.idxmin())
    top3 = ", ".join(f"JBSM {u:02d} ({int(n)} kali)" for u, n in per_unit.head(3).items())
    baris = [
        f"Maintenance paling banyak terjadi pada **{NAMA_BULAN[b_max - 1]}** ({int(per_bulan[b_max])} kali) dan paling sedikit pada "
        f"**{NAMA_BULAN[b_min - 1]}** ({int(per_bulan[b_min])} kali).",
        f"Unit dengan maintenance terbanyak: {top3}. Rata-rata seluruh unit {per_unit.mean():.1f} kali selama Januari sampai Agustus.",
        f"Kategori sparepart yang paling sering dibeli adalah **{kat_utama.index[0]}** ({kat_utama.iloc[0] / kat.sum() * 100:.0f}% dari seluruh item). "
        f"Item di luar kategori utama (\"lainnya\") sebesar {kat.get('lainnya', 0) / kat.sum() * 100:.0f}%.",
        f"Barang yang paling sering dibeli: **{nama.index[0]}** ({int(nama.iloc[0])} kali).",
        f"Jumlah maintenance per unit per bulan: rata-rata {fm.mean():.2f}, median {fm.median():.0f}, paling sering {_modus(fm)} kali. "
        f"{_arah(fm.skew())}. Artinya kebanyakan unit hanya 1–2 kali maintenance dalam sebulan.",
    ]
    teks = "<br>".join("• " + b.replace("**", "") for b in baris)
    kotak_gradasi("Pola yang terlihat dari data", teks)


def _fmt(v):
    """Angka ringkas: 2 desimal, nol di belakang dibuang."""
    return f"{float(v):.2f}".rstrip("0").rstrip(".")


def _variabel_eda(R):
    """Empat kumpulan angka yang diringkas pada EDA (nama: deret angka)."""
    df, panel = R["df"], R["panel"]
    return {
        "Jumlah maintenance per unit per bulan": panel["freq"].astype(float),
        "Total maintenance per unit (Jan–Agt)": panel.groupby("unit")["freq"].sum().astype(float),
        "Jumlah item sparepart per transaksi": df.groupby("transaksi").size().astype(float),
        "Jumlah barang per baris item": df["jumlah"].astype(float),
    }


def bagian_statistik(R, nomor=False, tabs=None):
    """Pemusatan data, sebaran data, dan histogram (catatan dosen untuk EDA)."""
    data = _variabel_eda(R)
    n = lambda k: f"{k}. " if nomor else ""

    with _wadah(tabs, 0):
        # ---- 1. pemusatan data
        subbab(n(2) + "Pemusatan data (rata-rata, median, modus)")
        baris = []
        for nama, s in data.items():
            modus = ", ".join(_fmt(m) for m in s.mode().head(3))
            baris.append([nama, f"{len(s):,}".replace(",", "."), _fmt(s.mean()), _fmt(s.median()), modus])
        tabel_html(pd.DataFrame(baris, columns=["Data", "Jumlah data", "Rata-rata", "Median", "Modus"]),
                   rata="center", col_widths=["40%", "15%", "15%", "15%", "15%"])
        s0 = data["Jumlah maintenance per unit per bulan"]
        dekat = abs(s0.mean() - s0.median()) <= 0.25 * s0.std()
        st.caption(f"Pada data utama (jumlah maintenance per unit per bulan), rata-rata {_fmt(s0.mean())} kali dan median {_fmt(s0.median())} kali "
                   + ("berdekatan, jadi sebagian besar unit berada di sekitar nilai tengah ini." if dekat
                      else "berbeda cukup jauh, jadi ada unit atau bulan dengan nilai yang menarik rata-rata ke satu sisi."))

    with _wadah(tabs, 1):
        # ---- 2. sebaran data
        subbab(n(3) + "Sebaran data (rentang, simpangan baku, kuartil, pencilan)")
        baris = []
        for nama, s in data.items():
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            pencilan = int(((s > q3 + 1.5 * iqr) | (s < q1 - 1.5 * iqr)).sum())
            baris.append([nama, _fmt(s.min()), _fmt(q1), _fmt(q3), _fmt(s.max()), _fmt(s.max() - s.min()), _fmt(s.std()), _fmt(iqr), str(pencilan)])
        tabel_html(pd.DataFrame(baris, columns=["Data", "Minimum", "Q1", "Q3", "Maksimum", "Rentang", "Simpangan baku", "IQR", "Pencilan"]),
                   rata="center", col_widths=["28%", "8%", "7%", "7%", "10%", "9%", "13%", "8%", "10%"])
        st.caption("Q1 dan Q3 adalah batas 25% dan 75% data. IQR = Q3 − Q1. Pencilan adalah nilai yang jauh di luar kebanyakan data (di atas Q3 + 1,5 × IQR "
                   "atau di bawah Q1 − 1,5 × IQR). Semakin besar simpangan baku, semakin beragam datanya.")
        st.markdown("**Sebaran jumlah maintenance per unit pada tiap bulan (boxplot)**")
        pm = R["panel"].copy()
        pm["Bulan"] = pm["bulan"].map(lambda b: NAMA_BULAN[int(b) - 1])
        st.altair_chart(alt.Chart(pm).mark_boxplot(extent=1.5, color=BIRU, size=34).encode(
            x=alt.X("Bulan:N", sort=NAMA_BULAN, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("freq:Q", title="Jumlah maintenance per unit", axis=alt.Axis(tickMinStep=1), scale=alt.Scale(domainMin=0))
        ).properties(height=260), width="stretch")
        st.caption("Kotak berisi 50% unit di tengah, garis di dalam kotak adalah median, dan titik di luar garis panjang adalah pencilan.")

    with _wadah(tabs, 2):
        # ---- 3. histogram
        subbab(n(4) + "Histogram data")
        kiri, kanan = st.columns(2)
        atur = [
            ("Jumlah maintenance per unit per bulan", "Jumlah maintenance (kali)", 1, None),
            ("Total maintenance per unit (Jan–Agt)", "Total maintenance per unit (kali)", 4, None),
            ("Jumlah item sparepart per transaksi", "Jumlah item per transaksi", 1, None),
            ("Jumlah barang per baris item", "Jumlah barang per baris (dipotong sampai 10)", 1, 10),
        ]
        for i, (nama, judul_x, lebar, batas) in enumerate(atur):
            s = data[nama]
            tampil = s if batas is None else s[s <= batas]
            d = pd.DataFrame({"nilai": tampil.values})
            h = alt.Chart(d).mark_bar(color=BIRU, cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
                x=alt.X("nilai:Q", bin=alt.Bin(step=lebar), title=judul_x),
                y=alt.Y("count()", title="Jumlah data", axis=alt.Axis(tickMinStep=1)),
                tooltip=[alt.Tooltip("count()", title="Jumlah data")]).properties(height=240)
            with (kiri if i % 2 == 0 else kanan):
                st.markdown(f"**{nama}**")
                st.altair_chart(h, width="stretch")
                catatan = f"Rata-rata {_fmt(s.mean())}, median {_fmt(s.median())}, n = {len(s):,}".replace(",", ".")
                if batas is not None:
                    catatan += f". {int((s > batas).sum())} baris bernilai lebih dari {batas} tidak ditampilkan agar bentuknya terlihat"
                st.caption(catatan + ".")


def bagian_pola(R, nomor=False, peta_panas=False, sukses=True):
    """Grafik pola pemeliharaan (UAT-1.3 dan 2.2)."""
    df, panel = R["df"], R["panel"]
    
    # Pesan sukses sesuai hasil UAT
    if sukses:
        st.success("Pola pemeliharaan tiap unit tampil jelas dan dapat dipahami oleh pihak JBSM.")
    
    subbab(("1. " if nomor else "") + "Analisis Pola Pemeliharaan Kendaraan Operasional")
    st.caption("Grafik di bawah ini menyajikan tren bulanan, kategori sparepart, serta sebaran frekuensi pemeliharaan tiap unit kendaraan.")

    kiri, kanan = st.columns(2)
    with kiri:
        st.markdown("**Jumlah maintenance per bulan (seluruh unit)**")
        per_bulan = panel.groupby("bulan")["freq"].sum().reindex(range(1, 9)).reset_index()
        per_bulan["Bulan"] = NAMA_BULAN
        per_bulan.columns = ["no", "Jumlah maintenance", "Bulan"]
        
        # Grafik batang dengan label angka di atasnya agar mudah dibaca
        c_bln = alt.Chart(per_bulan).mark_bar(color=BIRU, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("Bulan:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Jumlah maintenance:Q", axis=alt.Axis(tickMinStep=1)),
            tooltip=["Bulan", "Jumlah maintenance"])
        lbl_bln = c_bln.mark_text(dy=-8, fontWeight="bold", color="#ffffff").encode(text="Jumlah maintenance:Q")
        st.altair_chart((c_bln + lbl_bln).properties(height=260), width="stretch")

    with kanan:
        st.markdown("**Kategori sparepart yang paling sering dibeli**")
        kat = df["kategori_barang"].value_counts().rename_axis("Kategori").reset_index(name="Jumlah item")
        c_kat = alt.Chart(kat).mark_bar(color=BIRU, cornerRadiusTopRight=3, cornerRadiusBottomRight=3).encode(
            y=alt.Y("Kategori:N", sort="-x", title=None),
            x=alt.X("Jumlah item:Q", title="Jumlah item"),
            tooltip=["Kategori", "Jumlah item"])
        lbl_kat = c_kat.mark_text(dx=15, fontWeight="bold", color="#ffffff").encode(text="Jumlah item:Q")
        st.altair_chart((c_kat + lbl_kat).properties(height=260), width="stretch")

    st.markdown("**Jumlah maintenance per unit (Januari–Agustus 2026)**")
    per_unit = panel.groupby("unit")["freq"].sum().reset_index()
    per_unit["Unit"] = per_unit["unit"].map(lambda u: f"JBSM {u:02d}")
    per_unit = per_unit.rename(columns={"freq": "Jumlah maintenance"})
    
    c_unit = alt.Chart(per_unit).mark_bar(color=BIRU, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("Unit:N", sort=None, title="Nomor Unit Kendaraan JBSM", axis=alt.Axis(labelAngle=-45)),
        y=alt.Y("Jumlah maintenance:Q", axis=alt.Axis(tickMinStep=1)),
        tooltip=["Unit", "Jumlah maintenance"])
    lbl_unit = c_unit.mark_text(dy=-8, fontSize=10, fontWeight="bold", color="#ffffff").encode(text="Jumlah maintenance:Q")
    st.altair_chart((c_unit + lbl_unit).properties(height=320), width="stretch")

    if peta_panas:      # hanya di tahap Analisis Pola Pemeliharaan
        peta_panas_unit(R)



def peta_panas_unit(R):
    panel = R["panel"]
    st.markdown("**Peta panas (heatmap) jumlah maintenance per unit per bulan** (semakin merah, semakin sering)")
    pm = panel.copy()
    pm["Unit"] = pm["unit"].map(lambda u: f"JBSM {u:02d}")
    pm["Bulan"] = pm["bulan"].map(lambda b: NAMA_BULAN[int(b) - 1])
    dasar = alt.Chart(pm).encode(
        x=alt.X("Bulan:N", sort=NAMA_BULAN, title=None, axis=alt.Axis(labelAngle=0, orient="top")),
        y=alt.Y("Unit:N", sort=None, title="Nomor Unit"))
    kotak = dasar.mark_rect(stroke="#0b0b0c", strokeWidth=1).encode(
        color=alt.Color("freq:Q", title="Kali", scale=alt.Scale(range=["#1c1416", "#e0383f"], domainMin=0),
                        legend=alt.Legend(tickMinStep=1)),
        tooltip=["Unit", "Bulan", alt.Tooltip("freq:Q", title="Jumlah maintenance")])
    angka = dasar.mark_text(fontSize=11, color="#ffffff").encode(text=alt.Text("freq:Q", format=".0f"))
    st.altair_chart((kotak + angka).properties(height=31 * 22), width="stretch")
    st.caption("Kotak gelap berarti unit tidak ada maintenance pada bulan itu. JBSM 31 kosong karena unit masih baru dan belum ada maintenance kendaraan.")


NAMA_SEDERHANA = {
    "Target (y)": "Jumlah maintenance bulan yang diprediksi",
    "kapasitas": "Kapasitas muatan kendaraan",
    "lag1_freq": "Maintenance 1 bulan lalu",
    "lag2_freq": "Maintenance 2 bulan lalu",
    "mean_freq": "Rata-rata maintenance per bulan",
    "max_freq": "Maintenance tertinggi dalam sebulan",
    "lag1_item": "Jenis barang sparepart bulan lalu",
    "lag1_qty": "Jumlah barang sparepart bulan lalu",
    "lag1_n_kat": "Ragam kategori sparepart bulan lalu",
    "lag1_ban / lag1_oli / lag1_filter": "Ban, oli, dan filter bulan lalu",
    "mean_item": "Rata-rata jenis barang per bulan",
}


def bagian_variabel():
    """Daftar variabel model (UAT: variabel input dan target jelas, bahasa sederhana)."""
    subbab("Variabel yang dipakai model")
    d = pd.DataFrame(VARIABEL, columns=["Variabel", "Peran", "Penjelasan sederhana"])
    d.insert(1, "Nama sederhana", d["Variabel"].map(NAMA_SEDERHANA))
    
    # Mengatur lebar kolom agar kolom "Peran" (kolom ke-3) lebih luas dan tidak terpotong
    tabel_html(d, col_widths=["20%", "25%", "12%", "43%"])
    
    st.caption("Usia kendaraan, kilometer, dan nomor unit tidak dipakai sebagai variabel. Usia dan kilometer datanya tidak lengkap untuk semua unit. "
               "Semua variabel input dihitung hanya dari bulan sebelum bulan yang diprediksi.")


def tab_eksplorasi(R):
    """Tab 'Eksplorasi Data': gabungan tiga bagian di atas."""
    bagian_kualitas(R)
    bagian_statistik(R)
    bagian_pola(R)
    bagian_variabel()


def tabel_toleransi(R, batas=1.0):
    """Persentase unit dengan selisih prediksi <= batas kali dari nilai aktual (data uji Agustus)."""
    yte = np.asarray(R["yte"], dtype=float)
    baris = {n: float((np.abs(yte - np.asarray(p)) <= batas).mean() * 100) for n, p in R["pred_uji"].items()}
    d = pd.DataFrame({"Model": list(baris.keys()),
                      "Persentase unit dengan selisih ≤ %g kali" % batas: list(baris.values())})
    # tabel HTML (bukan st.dataframe) supaya judul kolom dan angka rata tengah; Model jadi kolom biasa
    # agar tidak muncul baris judul tambahan untuk nama indeks
    gaya = [
        {"selector": "", "props": "width:100%;border-collapse:collapse"},
        {"selector": "th", "props": "text-align:center;padding:10px 12px;border:1px solid #2c2c31;color:#c9c9ce;font-weight:600;background:#18181b"},
        {"selector": "td", "props": "text-align:center;padding:10px 12px;border:1px solid #2c2c31"},
        {"selector": "td.col0", "props": "text-align:left"},
    ]
    html = (d.style.hide(axis="index").format({d.columns[1]: "{:.1f}%"}).set_table_styles(gaya).to_html())
    html = html.replace("<table", '<table style="width:100%;border-collapse:collapse"', 1)
    st.markdown("".join(b.strip() for b in html.splitlines()), unsafe_allow_html=True)
    st.caption(f"Dari {len(yte)} unit pada data uji, ini persentase unit yang prediksinya meleset paling banyak {batas:g} kali "
               "dari kejadian maintenance sebenarnya. Ukuran ini lebih mudah dipahami pengguna daripada R².")
    return baris