"""
Pembuat laporan PDF (A4, latar putih, siap cetak) untuk dashboard prediksi pemeliharaan JBSM.
Simpan di folder yang sama dengan app.py.  Library tambahan:  pip install reportlab
"""
import io
import math
from datetime import datetime
from xml.sax.saxutils import escape

from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import CondPageBreak, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

NAVY = colors.HexColor("#a51c24")   # merah JBSM (nama variabel lama dipertahankan)
GARIS = colors.HexColor("#c9d3e3")
ABU = colors.HexColor("#f3f6fb")
WARNA_KAT = {"Tinggi": colors.HexColor("#fde3e1"), "Sedang": colors.HexColor("#fdf0c2"), "Rendah": colors.HexColor("#d9f1e2")}
TEKS_KAT = {"Tinggi": colors.HexColor("#a8261c"), "Sedang": colors.HexColor("#7d5300"), "Rendah": colors.HexColor("#17653a")}
BAR_KAT = {"Tinggi": colors.HexColor("#e8776f"), "Sedang": colors.HexColor("#f0c24d"), "Rendah": colors.HexColor("#62b887")}


def _p(teks, gaya):
    return Paragraph(escape(str(teks)), gaya)


BAGIAN_PDF = ("ringkasan", "distribusi", "tabel", "model", "catatan")


def buat_pdf(out, tabel, kosong, t_tinggi, t_sedang, n_latih, n_uji, periode="September 2026",
             bagian=BAGIAN_PDF, kategori_tabel=None):
    """
    out    : DataFrame kolom 'No. Unit','Jenis Kendaraan','Kapasitas (L)','Prediksi','Kategori'
    tabel  : DataFrame perbandingan model (index = nama model; kolom MAE, RMSE, R2)
    kosong : daftar nomor unit yang tidak punya catatan (mis. [31])
    bagian : bagian laporan yang dimasukkan (ringkasan, distribusi, tabel, model, catatan)
    kategori_tabel : daftar kategori yang ditampilkan di tabel prediksi (None = semua)
    Mengembalikan isi PDF dalam bentuk bytes.
    """
    ss = getSampleStyleSheet()
    s_judul = ParagraphStyle("judul", parent=ss["Title"], fontSize=17, leading=21, textColor=colors.white, alignment=0, spaceAfter=2)
    s_sub = ParagraphStyle("sub", parent=ss["Normal"], fontSize=9.5, leading=12.5, textColor=colors.HexColor("#f6dcde"))
    s_h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12.5, leading=16, textColor=NAVY, spaceBefore=12, spaceAfter=5)
    s_n = ParagraphStyle("n", parent=ss["Normal"], fontSize=9.5, leading=13.5)
    s_kecil = ParagraphStyle("kecil", parent=ss["Normal"], fontSize=8.5, leading=11.5, textColor=colors.HexColor("#4a566e"))
    s_lbl = ParagraphStyle("lbl", parent=ss["Normal"], fontSize=8, leading=10, textColor=colors.HexColor("#5b6b84"), alignment=1)
    s_val = ParagraphStyle("val", parent=ss["Normal"], fontSize=14, leading=17, fontName="Helvetica-Bold", alignment=1)
    s_sel = ParagraphStyle("sel", parent=ss["Normal"], fontSize=8.5, leading=10.5)

    lebar = A4[0] - 3.6 * cm
    cerita = []

    # ---- pita judul
    kepala = Table([[[_p("Laporan Prediksi Pemeliharaan Kendaraan Operasional", s_judul),
                      _p("Model Stacking Ensemble (Random Forest + XGBoost Regression) - PT. Justin Bintang Samudera Mandiri", s_sub),
                      _p(f"Periode prediksi: {periode}   |   Dicetak: {datetime.now():%d-%m-%Y %H:%M}", s_sub)]]],
                   colWidths=[lebar])
    kepala.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), NAVY), ("LEFTPADDING", (0, 0), (-1, -1), 12),
                                ("RIGHTPADDING", (0, 0), (-1, -1), 12), ("TOPPADDING", (0, 0), (-1, -1), 11),
                                ("BOTTOMPADDING", (0, 0), (-1, -1), 11)]))
    cerita += [kepala, Spacer(1, 10)]

    # ---- ringkasan
    if "ringkasan" in bagian:
        m = tabel.loc["Stacking Ensemble"]
        kpi = [
            ("Total unit", f"{len(out)}"),
            ("Periode prediksi", periode),
            ("Rata-rata prediksi (kali/unit)", f"{out['Prediksi'].mean():.2f}"),
            ("MAE", f"{m['MAE']:.3f}"),
            ("RMSE", f"{m['RMSE']:.3f}"),
            ("R2", f"{m['R2']:.3f}"),
        ]
        lebar_kpi = [lebar * w for w in (0.12, 0.2, 0.22, 0.15, 0.15, 0.16)]
        t_kpi = Table([[_p(a, s_lbl) for a, _ in kpi], [_p(b, s_val) for _, b in kpi]], colWidths=lebar_kpi)
        t_kpi.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, GARIS), ("INNERGRID", (0, 0), (-1, -1), 0.4, GARIS),
                                   ("BACKGROUND", (0, 0), (-1, -1), ABU), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                                   ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
        cerita += [_p("Ringkasan", s_h2), t_kpi,
                   Spacer(1, 3), _p("MAE, RMSE, dan R2 dihitung dari data uji bulan Agustus 2026 (model Stacking Ensemble).", s_kecil)]

    # ---- distribusi kategori (grafik batang)
    if "distribusi" in bagian:
        urut = ["Tinggi", "Sedang", "Rendah"]
        jumlah = [int((out["Kategori"] == k).sum()) for k in urut]
        mx = max(jumlah + [1])
        d = Drawing(lebar * 0.55, 135)
        bc = VerticalBarChart()
        bc.x, bc.y, bc.width, bc.height = 34, 20, lebar * 0.55 - 50, 98
        bc.data = [jumlah]
        bc.categoryAxis.categoryNames = urut
        bc.categoryAxis.labels.fontSize = 8.5
        bc.valueAxis.valueMin = 0
        bc.valueAxis.valueMax = max(mx + 1, 4)
        bc.valueAxis.valueStep = max(1, math.ceil(mx / 5))
        bc.valueAxis.labels.fontSize = 8
        bc.valueAxis.strokeColor = GARIS
        bc.categoryAxis.strokeColor = GARIS
        bc.barLabelFormat = "%d"
        bc.barLabels.nudge = 7
        bc.barLabels.fontSize = 9
        bc.barLabels.fontName = "Helvetica-Bold"
        bc.barWidth = 28
        bc.groupSpacing = 20
        for i, k in enumerate(urut):
            bc.bars[(0, i)].fillColor = BAR_KAT[k]
            bc.bars[(0, i)].strokeColor = None
        d.add(bc)
        ket = [[_p("Batas kategori (kali per bulan)", s_n)],
               [_p(f"Tinggi: prediksi >= {t_tinggi:g}", s_kecil)],
               [_p(f"Sedang: prediksi >= {t_sedang:g}", s_kecil)],
               [_p("Rendah: di bawah batas Sedang", s_kecil)],
               [_p(f"Tinggi {jumlah[0]} unit, Sedang {jumlah[1]} unit, Rendah {jumlah[2]} unit", s_kecil)]]
        samping = Table(ket, colWidths=[lebar * 0.42])
        samping.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2)]))
        dist = Table([[d, samping]], colWidths=[lebar * 0.58, lebar * 0.42])
        dist.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
        cerita.append(KeepTogether([_p("Distribusi prediksi per kategori", s_h2), dist]))

    # ---- tabel prediksi semua unit
    if "tabel" in bagian:
        out_t = out if kategori_tabel is None else out[out["Kategori"].isin(kategori_tabel)]
        baris = [["No.", "No. Unit", "Jenis Kendaraan", "Kapasitas (L)", "Prediksi", "Kategori"]]
        for i, r in enumerate(out_t.itertuples(index=False), 1):
            baris.append([str(i), r[0], _p(r[1], s_sel), f"{int(r[2]):,}".replace(",", "."), f"{r[3]:.1f}", r[4]])
        cw = [lebar * w for w in (0.07, 0.15, 0.33, 0.17, 0.12, 0.16)]
        t_pred = Table(baris, colWidths=cw, repeatRows=1)
        gaya = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.3, GARIS), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (0, 0), (1, -1), "CENTER"), ("ALIGN", (3, 0), (4, -1), "RIGHT"), ("ALIGN", (5, 0), (5, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
        for i, r in enumerate(out_t.itertuples(index=False), 1):
            k = r[4]
            gaya += [("BACKGROUND", (5, i), (5, i), WARNA_KAT[k]), ("TEXTCOLOR", (5, i), (5, i), TEKS_KAT[k]),
                     ("FONTNAME", (5, i), (5, i), "Helvetica-Bold")]
            if i % 2 == 0:
                gaya.append(("BACKGROUND", (0, i), (4, i), ABU))
        t_pred.setStyle(TableStyle(gaya))
        cerita += [_p("Tabel prediksi pemeliharaan kendaraan", s_h2), t_pred]

    # ---- perbandingan model
    if "model" in bagian:
        nama = list(tabel.index)
        bm = [["Model", "MAE", "RMSE", "R2"]] + [[n, f"{tabel.loc[n, 'MAE']:.3f}", f"{tabel.loc[n, 'RMSE']:.3f}", f"{tabel.loc[n, 'R2']:.3f}"] for n in nama]
        t_m = Table(bm, colWidths=[lebar * w for w in (0.43, 0.19, 0.19, 0.19)])
        gm = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
              ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 9),
              ("GRID", (0, 0), (-1, -1), 0.3, GARIS), ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
              ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
        for kol, fn in ((1, "min"), (2, "min"), (3, "max")):
            seri = tabel[["MAE", "RMSE", "R2"][kol - 1]]
            terbaik = seri.idxmin() if fn == "min" else seri.idxmax()
            br = nama.index(terbaik) + 1
            gm += [("BACKGROUND", (kol, br), (kol, br), colors.HexColor("#d9f1e2")), ("FONTNAME", (kol, br), (kol, br), "Helvetica-Bold")]
        t_m.setStyle(TableStyle(gm))
        cerita.append(KeepTogether([
            _p("Perbandingan model pada data uji (Agustus 2026)", s_h2),
            _p(f"Data latih: {n_latih} baris (target Maret-Juli). Data uji: {n_uji} baris (target Agustus). "
               "Sel hijau menandai nilai terbaik pada tiap ukuran (MAE dan RMSE makin kecil makin baik, R2 makin besar makin baik).", s_kecil),
            Spacer(1, 4), t_m]))

    # ---- catatan
    if "catatan" in bagian:
        cat = [
            "Target prediksi adalah jumlah kejadian pemeliharaan (jumlah transaksi sparepart) per unit pada bulan berikutnya.",
            "Data bersumber dari catatan pembelian sparepart 31 unit kendaraan JBSM periode Januari-Agustus 2026.",
            "Pembagian data latih dan uji berdasarkan waktu, bukan acak, agar model tidak melihat data masa depan.",
            "Prediksi merupakan informasi pendukung perencanaan pemeliharaan, bukan keputusan otomatis.",
        ]
        if kosong:
            cat.append("Unit tanpa catatan sparepart: " + ", ".join(f"JBSM {u:02d}" for u in kosong) +
                       ". Riwayatnya dianggap nol sehingga prediksinya cenderung rendah.")
        cat.append("Data yang terbatas (8 bulan) membuat selisih antar model dapat berubah jika pembagian data diubah.")
        cerita.append(KeepTogether([_p("Catatan", s_h2)] + [_p("- " + c, s_kecil) for c in cat]))

    def kaki(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#6b7788"))
        canvas.drawString(1.8 * cm, 0.9 * cm, "Laporan Prediksi Pemeliharaan Kendaraan - PT. JBSM")
        canvas.drawRightString(A4[0] - 1.8 * cm, 0.9 * cm, f"Halaman {doc.page}")
        canvas.restoreState()

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm,
                      bottomMargin=1.6 * cm, title="Laporan Prediksi Pemeliharaan Kendaraan JBSM").build(
        cerita, onFirstPage=kaki, onLaterPages=kaki)
    return buf.getvalue()


# ====================================================================== laporan riwayat (pilih unit & bulan)
BULAN_PANJANG = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus"]
BULAN_PENDEK = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agt"]


def _bersih(teks):
    """Helvetica hanya mendukung aksara Latin-1/cp1252; karakter lain diganti agar tidak jadi kotak."""
    return str(teks).encode("cp1252", "replace").decode("cp1252").strip()


def buat_pdf_riwayat(df, unit_dipilih, bulan_dipilih, rincian=True, prediksi=None, periode="September 2026"):
    """
    df            : data sparepart rapi (kolom unit, bulan, transaksi, tanggal, barang, jumlah, satuan)
    unit_dipilih  : daftar nomor unit (angka), mis. [1, 5, 20]
    bulan_dipilih : daftar nomor bulan 1-8, mis. [2, 3]
    rincian       : True = sertakan daftar sparepart tiap transaksi
    prediksi      : (opsional) DataFrame kolom 'No. Unit','Prediksi','Kategori' untuk menambah kolom prediksi
    Mengembalikan isi PDF (bytes). Kolom driver dan nopol tidak dipakai.
    """
    ss = getSampleStyleSheet()
    s_judul = ParagraphStyle("judul2", parent=ss["Title"], fontSize=17, leading=21, textColor=colors.white, alignment=0, spaceAfter=2)
    s_sub = ParagraphStyle("sub2", parent=ss["Normal"], fontSize=9.5, leading=12.5, textColor=colors.HexColor("#f6dcde"))
    s_h2 = ParagraphStyle("h22", parent=ss["Heading2"], fontSize=12.5, leading=16, textColor=NAVY, spaceBefore=12, spaceAfter=5)
    s_h3 = ParagraphStyle("h32", parent=ss["Heading3"], fontSize=10.5, leading=14, textColor=NAVY, spaceBefore=10, spaceAfter=3)
    s_kecil = ParagraphStyle("kecil2", parent=ss["Normal"], fontSize=8.5, leading=11.5, textColor=colors.HexColor("#4a566e"))
    s_sel = ParagraphStyle("sel2", parent=ss["Normal"], fontSize=8.5, leading=10.5)

    lebar = A4[0] - 3.6 * cm
    unit_dipilih = sorted(set(int(u) for u in unit_dipilih))
    bulan_dipilih = sorted(set(int(b) for b in bulan_dipilih))
    nama_u = lambda u: f"JBSM {u:02d}"
    d = df[df["unit"].isin(unit_dipilih) & df["bulan"].isin(bulan_dipilih)].copy()

    cerita = []
    teks_unit = "Seluruh unit" if len(unit_dipilih) >= 31 else ", ".join(nama_u(u) for u in unit_dipilih)
    teks_bulan = (f"{BULAN_PANJANG[bulan_dipilih[0] - 1]} - {BULAN_PANJANG[bulan_dipilih[-1] - 1]} 2026"
                  if bulan_dipilih == list(range(bulan_dipilih[0], bulan_dipilih[-1] + 1)) and len(bulan_dipilih) > 1
                  else ", ".join(BULAN_PANJANG[b - 1] for b in bulan_dipilih) + " 2026")
    kepala = Table([[[_p("Laporan Riwayat Pemeliharaan Kendaraan Operasional", s_judul),
                      _p("PT. Justin Bintang Samudera Mandiri", s_sub),
                      _p(f"Unit: {teks_unit}", s_sub), _p(f"Bulan: {teks_bulan}", s_sub),
                      _p(f"Dicetak: {datetime.now():%d-%m-%Y %H:%M}", s_sub)]]], colWidths=[lebar])
    kepala.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), NAVY), ("LEFTPADDING", (0, 0), (-1, -1), 12),
                                ("RIGHTPADDING", (0, 0), (-1, -1), 12), ("TOPPADDING", (0, 0), (-1, -1), 11),
                                ("BOTTOMPADDING", (0, 0), (-1, -1), 11)]))
    cerita += [kepala, Spacer(1, 8)]

    # ---- ringkasan: jumlah maintenance (transaksi) per unit x bulan
    n_trx = d.groupby(["unit", "bulan"])["transaksi"].nunique()
    pk = None
    if prediksi is not None:
        pk = prediksi.set_index("No. Unit")
    kolom = ["No. Unit"] + [BULAN_PENDEK[b - 1] for b in bulan_dipilih] + ["Total"]
    if pk is not None:
        kolom += ["Prediksi " + periode.split()[0][:3], "Kategori"]
    baris = [kolom]
    total_kolom = [0] * len(bulan_dipilih)
    for u in unit_dipilih:
        isi = [int(n_trx.get((u, b), 0)) for b in bulan_dipilih]
        total_kolom = [a + b for a, b in zip(total_kolom, isi)]
        r = [nama_u(u)] + [str(x) for x in isi] + [str(sum(isi))]
        if pk is not None:
            if nama_u(u) in pk.index:
                r += [f"{pk.loc[nama_u(u), 'Prediksi']:.1f}", pk.loc[nama_u(u), "Kategori"]]
            else:
                r += ["-", "-"]
        baris.append(r)
    baris.append(["Total"] + [str(x) for x in total_kolom] + [str(sum(total_kolom))] + ([""] * 2 if pk is not None else []))
    n_kol = len(kolom)
    lebar_pertama = 0.14
    sisa = (1 - lebar_pertama) / (n_kol - 1)
    t_rk = Table(baris, colWidths=[lebar * lebar_pertama] + [lebar * sisa] * (n_kol - 1), repeatRows=1)
    gaya = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("GRID", (0, 0), (-1, -1), 0.3, GARIS), ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"), ("BACKGROUND", (0, -1), (-1, -1), ABU),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if pk is not None:
        kc = n_kol - 1
        for i, u in enumerate(unit_dipilih, 1):
            k = pk.loc[nama_u(u), "Kategori"] if nama_u(u) in pk.index else None
            if k in WARNA_KAT:
                gaya += [("BACKGROUND", (kc, i), (kc, i), WARNA_KAT[k]), ("TEXTCOLOR", (kc, i), (kc, i), TEKS_KAT[k]),
                         ("FONTNAME", (kc, i), (kc, i), "Helvetica-Bold")]
    t_rk.setStyle(TableStyle(gaya))
    cerita += [_p("Ringkasan jumlah maintenance", s_h2),
               _p("Satu maintenance = satu transaksi pembelian sparepart (satu sel No. Unit pada data Excel).", s_kecil),
               Spacer(1, 4), t_rk]

    # ---- rincian sparepart per unit & bulan
    if rincian:
        cerita.append(_p("Rincian sparepart per transaksi", s_h2))
        if d.empty:
            cerita.append(_p("Tidak ada catatan pada unit dan bulan yang dipilih.", s_kecil))
        for u in unit_dipilih:
            du = d[d["unit"] == u]
            if du.empty:
                continue
            jenis = du["jenis_mobil"].mode().iat[0] if "jenis_mobil" in du and len(du["jenis_mobil"].mode()) else ""
            for b in bulan_dipilih:
                x = du[du["bulan"] == b]
                if x.empty:
                    continue
                n = x["transaksi"].nunique()
                cerita.append(CondPageBreak(3.5 * cm))
                cerita.append(_p(f"{nama_u(u)} {('(' + _bersih(jenis) + ')') if jenis else ''} - {BULAN_PANJANG[b - 1]} 2026: {n} maintenance", s_h3))
                rows = [["No.", "Tanggal", "Barang", "Jumlah"]]
                span = []
                for k, (_, g) in enumerate(x.groupby("transaksi", sort=True), 1):
                    tgl = g["tanggal"].dropna()
                    tgl = f"{tgl.iloc[0]:%d-%m-%Y}" if len(tgl) else "-"
                    awal = len(rows)
                    for j, it in enumerate(g.itertuples(index=False)):
                        jml = float(it.jumlah)
                        jml_t = f"{int(jml)}" if jml == int(jml) else f"{jml:g}"
                        sat = "" if str(it.satuan) in ("nan", "None") else _bersih(it.satuan)
                        rows.append([str(k) if j == 0 else "", tgl if j == 0 else "", _p(_bersih(it.barang), s_sel), f"{jml_t} {sat}".strip()])
                    if len(g) > 1:
                        span.append(("LINEBELOW", (0, len(rows) - 1), (-1, len(rows) - 1), 0.6, GARIS))
                    else:
                        span.append(("LINEBELOW", (0, len(rows) - 1), (-1, len(rows) - 1), 0.6, GARIS))
                t = Table(rows, colWidths=[lebar * w for w in (0.07, 0.17, 0.58, 0.18)], repeatRows=1)
                t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                                       ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                                       ("VALIGN", (0, 0), (-1, -1), "TOP"), ("ALIGN", (0, 0), (1, -1), "CENTER"),
                                       ("ALIGN", (3, 0), (3, -1), "RIGHT"), ("INNERGRID", (0, 0), (-1, 0), 0.3, GARIS),
                                       ("BOX", (0, 0), (-1, -1), 0.3, GARIS),
                                       ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)] + span))
                cerita.append(t)
        cerita += [Spacer(1, 6), _p("Tanggal ditampilkan jika tercatat di data Excel; tanda - berarti tanggal tidak terisi atau tidak terbaca.", s_kecil)]

    def kaki(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#6b7788"))
        canvas.drawString(1.8 * cm, 0.9 * cm, "Laporan Riwayat Pemeliharaan Kendaraan - PT. JBSM")
        canvas.drawRightString(A4[0] - 1.8 * cm, 0.9 * cm, f"Halaman {doc.page}")
        canvas.restoreState()

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm,
                      bottomMargin=1.6 * cm, title="Laporan Riwayat Pemeliharaan Kendaraan JBSM").build(
        cerita, onFirstPage=kaki, onLaterPages=kaki)
    return buf.getvalue()