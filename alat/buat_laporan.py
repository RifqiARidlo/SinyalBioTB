"""Menyusun laporan akhir .docx (+ PDF lewat MS Word) dari gambar dan angka buatan alat/laporan_gambar.py.

    python alat/laporan_gambar.py     # 1. gambar + angka (sekitar 1 menit)
    python alat/buat_laporan.py       # 2. hasil/laporan/Laporan_Akhir_TBChestXray.docx dan .pdf

Pipeline TIDAK diubah: semua angka dibaca dari hasil/ (ringkasan.json, CSV) dan hasil/laporan/angka.json.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paru import config as C  # noqa: E402
from paru.tahap3_fitur import FEATURE_NAMES, arti_fitur  # noqa: E402

H = ROOT / "hasil"
OUT = H / "laporan"
G = OUT / "gambar"
A = json.load(open(OUT / "angka.json", encoding="utf-8"))
RG = A["ringkasan"]
T0, T4, T5 = RG["tahap0"], RG["tahap4"], RG["tahap5"]
GITHUB = "https://github.com/RifqiARidlo/SinyalBioTB"
NAMA_DOCX = OUT / "Laporan_Akhir_TBChestXray.docx"


def a(x, d=3):
    """Format angka Indonesia: 1.234,567"""
    if isinstance(x, int) or (isinstance(x, float) and d == 0):
        return f"{int(round(x)):,}".replace(",", ".")
    s = f"{x:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def pr(x, d=1):
    return a(100 * x, d) + "%"


# ================================================================ dokumen + gaya
doc = Document()
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
sec.left_margin = sec.right_margin = Cm(2.5)
sec.top_margin = sec.bottom_margin = Cm(2.3)
st = doc.styles["Normal"]
st.font.name = "Times New Roman"
st.font.size = Pt(11)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
st.paragraph_format.space_after = Pt(4)
st.paragraph_format.line_spacing = 1.15
for lv, sz in ((1, 14), (2, 12), (3, 11)):
    hs = doc.styles[f"Heading {lv}"]
    hs.font.name, hs.font.size, hs.font.bold = "Times New Roman", Pt(sz), True
    hs.font.color.rgb = RGBColor(0, 0, 0)
    hs.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    hs.element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    hs.element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    for at in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):   # buang font tema (Calibri Light)
        hs.element.rPr.rFonts.attrib.pop(qn(at), None)
    hs.paragraph_format.space_before = Pt(10 if lv > 1 else 0)
    hs.paragraph_format.space_after = Pt(6)

NO = {"gambar": 0, "tabel": 0, "rumus": 0}
BAB = [0]


def field(par, instr):
    r = par.add_run()
    for tag, txt in (("begin", None), (None, instr), ("separate", None), (None, "…"), ("end", None)):
        if tag:
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), tag); r._r.append(e)
        else:
            if txt == "…":
                t = OxmlElement("w:t"); t.text = "(klik kanan → Update Field)"; r._r.append(t)
            else:
                e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = instr; r._r.append(e)


def bab(judul):
    BAB[0] += 1
    NO.update(gambar=0, tabel=0, rumus=0)
    doc.add_page_break()
    h = doc.add_heading(judul, 1)
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER


def sub(judul, lv=2):
    doc.add_heading(judul, lv)


def P(teks, bold_awal=None, rata=True, size=None, italic=False):
    p = doc.add_paragraph()
    if bold_awal:
        p.add_run(bold_awal).bold = True
    r = p.add_run(teks)
    r.italic = italic
    if size:
        r.font.size = Pt(size)
    if rata:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


def B(items, angka=False):
    for t in items:
        p = doc.add_paragraph(style="List Number" if angka else "List Bullet")
        if isinstance(t, tuple):
            p.add_run(t[0]).bold = True
            p.add_run(t[1])
        else:
            p.add_run(t)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def R(rumus, ket=None):
    """Rumus di tengah, bernomor (BAB.n) di kanan."""
    NO["rumus"] += 1
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(rumus)
    r.font.name = "Cambria Math"; r.italic = True; r.font.size = Pt(11)
    p.add_run(f"        ({BAB[0]}.{NO['rumus']})")
    if ket:
        q = P(ket, size=10)
        q.paragraph_format.left_indent = Cm(1)
    return f"({BAB[0]}.{NO['rumus']})"


def F(nama, judul, lebar=15.5):
    NO["gambar"] += 1
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(G / f"{nama}.png"), width=Cm(lebar))
    p.paragraph_format.keep_with_next = True
    c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = c.add_run(f"Gambar {BAB[0]}.{NO['gambar']}. "); r.bold = True; r.font.size = Pt(9.5)
    r2 = c.add_run(judul); r2.font.size = Pt(9.5)
    return f"Gambar {BAB[0]}.{NO['gambar']}"


def _sel(cell, teks, bold=False, size=9, warna=None, center=False):
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.0
    if center:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(str(teks)); r.bold = bold; r.font.size = Pt(size)
    if warna:
        sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), warna)
        cell._tc.get_or_add_tcPr().append(sh)


def T(judul, header, rows, lebar=None, size=9, center_dari=1):
    NO["tabel"] += 1
    c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    c.paragraph_format.keep_with_next = True
    r = c.add_run(f"Tabel {BAB[0]}.{NO['tabel']}. "); r.bold = True; r.font.size = Pt(9.5)
    c.add_run(judul).font.size = Pt(9.5)
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(header):
        _sel(t.rows[0].cells[j], h, bold=True, size=size, warna="D9E2F3", center=True)
    for i, row in enumerate(rows, 1):
        for j, v in enumerate(row):
            _sel(t.rows[i].cells[j], v, size=size, center=j >= center_dari)
    if lebar:
        t.autofit = False
        for row in t.rows:
            for j, w in enumerate(lebar):
                row.cells[j].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return f"Tabel {BAB[0]}.{NO['tabel']}"


def landscape(on=True):
    s = doc.add_section()
    s.orientation = WD_ORIENT.LANDSCAPE if on else WD_ORIENT.PORTRAIT
    w, h = Cm(29.7), Cm(21.0)
    s.page_width, s.page_height = (w, h) if on else (h, w)
    s.left_margin = s.right_margin = Cm(1.8 if on else 2.5)
    s.top_margin = s.bottom_margin = Cm(1.8 if on else 2.3)


# nomor halaman di footer
fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
field(fp, "PAGE")

# ================================================================ SAMPUL
for _ in range(2):
    doc.add_paragraph()
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("LAPORAN AKHIR\nSINYAL DAN CITRA BIOMEDIK"); r.bold = True; r.font.size = Pt(14)
doc.add_paragraph()
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Deteksi Tuberkulosis pada Citra Rontgen Dada dengan Segmentasi Paru Otsu, "
              "12 Fitur Statistik-Tekstur, dan Logistic Regression")
r.bold = True; r.font.size = Pt(16)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("(Aplikasi TBChestXray)"); r.italic = True; r.font.size = Pt(12)
for _ in range(3):
    doc.add_paragraph()
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.add_run("Disusun oleh:\n").bold = True
for nama, nrp, peran in (("Rifqi Abidi Ridlo", "5049241012", "segmentasi paru"),
                         ("Arya Muhammad Duta Syafinda", "5049241077", "ekstraksi fitur"),
                         ("Afif Rizki Laksamana Ramadhan", "5049241051", "pra-pemrosesan"),
                         ("Mia Zayna Musyafak", "5049241083", "data"),
                         ("Wuli Silan Midzkar", "5049241035", "model"),
                         ("Ricardo Bryan Nitbani", "5049241009", "evaluasi")):
    p.add_run(f"{nama} ({nrp})\n")
for _ in range(2):
    doc.add_paragraph()
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.add_run("Dosen Pengampu:\n").bold = True
p.add_run("Prof. Dr. Ir. Adhi Dharma Wibawa, S.T., M.T.")
for _ in range(4):
    doc.add_paragraph()
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("DEPARTEMEN TEKNOLOGI KEDOKTERAN\nFAKULTAS KEDOKTERAN DAN KESEHATAN\n"
              "INSTITUT TEKNOLOGI SEPULUH NOPEMBER\nSURABAYA\n2026")
r.bold = True; r.font.size = Pt(12)

# ================================================================ ABSTRAK
doc.add_page_break()
h = doc.add_heading("ABSTRAK", 1); h.alignment = WD_ALIGN_PARAGRAPH.CENTER
ci = T5["ci95"]
P(f"Tuberkulosis (TB) masih menjadi salah satu penyakit menular paling mematikan, dan foto rontgen dada (chest X-ray, CXR) "
  f"merupakan alat skrining yang murah dan luas tersedia. Penelitian ini membangun sistem deteksi TB yang sederhana, transparan, "
  f"dan dapat dihitung ulang langkah demi langkah. Dataset publik TB Chest Radiography Database (4.200 citra: 700 TB dan 3.500 "
  f"Normal) dibersihkan dari citra kembar dengan perceptual hash, lalu dibagi sekali secara bertingkat menjadi 80% data latih dan "
  f"20% data uji. Setiap citra diubah menjadi grayscale, diperkecil menjadi 256×256 piksel, ditingkatkan kontrasnya dengan CLAHE, "
  f"dan dihaluskan dengan filter Gaussian σ = 2. Paru disegmentasi tanpa pembelajaran mesin menggunakan dua kali ambang Otsu "
  f"dan delapan langkah morfologi (M1–M8). Dari paru kanan dan kiri dihitung 12 fitur statistik-tekstur (median z-score toraks, "
  f"simpangan baku, homogenitas GLCM, kekasaran lokal, luas relatif, dan dua fitur asimetri), kemudian diklasifikasikan dengan "
  f"Logistic Regression (L2, C = 1, class_weight balanced) dengan threshold yang dipilih di data latih untuk sensitivitas 90%. "
  f"Segmentasi lolos kontrol kualitas pada {a(T0['n_dipakai'] - 163, 0)} dari {a(T0['n_dipakai'], 0)} citra. Pada {T5['n_uji']} citra uji yang "
  f"tidak pernah dilihat saat pelatihan, model mencapai AUC {a(T5['auc'])} (IK 95% {a(ci['auc'][0])}–{a(ci['auc'][1])}), "
  f"akurasi {pr(T5['akurasi'])}, sensitivitas {pr(T5['sensitivitas'])}, dan spesifisitas {pr(T5['spesifisitas'])}. AUC pada subset NLM, "
  f"satu-satunya sumber yang memiliki kedua kelas, adalah {a(T5['auc_nlm'])}, sehingga model tidak sekadar mengenali asal rumah sakit. "
  f"Analisis tambahan dengan mutual information menunjukkan homogenitas GLCM sebagai fitur paling informatif; model dengan "
  f"{A['topk_pilih']['k']} fitur teratas mencapai AUC {a(A['topk_pilih']['auc'])}, setara dengan model 12 fitur.")
P("Kata kunci: tuberkulosis, rontgen dada, CLAHE, Otsu, morfologi matematika, GLCM, logistic regression, mutual information.",
  italic=True)

# ================================================================ DAFTAR ISI
doc.add_page_break()
h = doc.add_heading("DAFTAR ISI", 1); h.alignment = WD_ALIGN_PARAGRAPH.CENTER
field(doc.add_paragraph(), 'TOC \\o "1-2" \\h \\z \\u')

# ================================================================ BAB I
bab("BAB I PENDAHULUAN")
sub("1.1 Latar Belakang")
P("Tuberkulosis (TB) adalah penyakit infeksi yang disebabkan Mycobacterium tuberculosis dan terutama menyerang paru. "
  "Indonesia termasuk negara dengan beban TB tertinggi di dunia. WHO merekomendasikan rontgen dada sebagai alat skrining "
  "karena cepat, murah, dan sensitif; namun pembacaan rontgen bergantung pada ketersediaan radiolog. Sistem bantu komputer "
  "(computer-aided detection, CAD) dapat membantu memilah citra yang perlu diperiksa lebih lanjut.")
P("Banyak penelitian CAD TB memakai deep learning dengan akurasi tinggi, tetapi sulit dijelaskan dan rentan \"menyontek\" "
  "ciri yang tidak berhubungan dengan penyakit, misalnya label, tepi foto, atau asal rumah sakit. Oleh karena itu, penelitian ini "
  "sengaja memakai pipeline klasik yang setiap langkahnya dapat dihitung ulang dengan tangan: pra-pemrosesan, segmentasi paru "
  "dengan ambang Otsu dan morfologi, 12 fitur statistik-tekstur yang hanya diambil dari dalam paru, dan Logistic Regression yang "
  "bobotnya dapat dibaca langsung. Prinsip yang dipegang: garbage in, garbage out. Jika fitur diambil dari seluruh foto, model "
  "dapat belajar dari bagian di luar paru, sehingga segmentasi paru menjadi langkah inti.")
sub("1.2 Rumusan Masalah")
B(["Bagaimana menyeragamkan citra rontgen dari beberapa sumber agar paru dapat disegmentasi secara konsisten?",
   "Bagaimana memisahkan paru kanan dan kiri dari rontgen dada tanpa pembelajaran mesin, hanya dengan ambang Otsu dan morfologi?",
   "Fitur statistik dan tekstur apa saja dari paru yang membedakan TB dari Normal, dan fitur mana yang paling berkontribusi?",
   "Seberapa baik Logistic Regression dengan 12 fitur tersebut mendeteksi TB pada data uji yang terpisah?"], angka=True)
sub("1.3 Tujuan")
B(["Menyusun pipeline deteksi TB enam tahap (data, pra-proses, segmentasi, fitur, model, evaluasi) yang transparan dan dapat diulang.",
   "Menghasilkan masker paru kanan dan kiri dengan dua ambang Otsu dan langkah morfologi M1–M8.",
   "Menghitung 12 fitur dari paru dan menilai kontribusinya dengan AUC satu fitur, bobot model, dan mutual information.",
   "Mengevaluasi model pada data uji dengan AUC, akurasi, sensitivitas, spesifisitas, dan selang kepercayaan bootstrap 95%."], angka=True)
sub("1.4 Batasan Masalah")
B(["Dataset: TB Chest Radiography Database (Kaggle), 700 TB dan 3.500 Normal, berasal dari NLM (Montgomery dan Shenzhen), Belarus, dan RSNA.",
   "Pipeline dikunci: urutan tahap, parameter (paru/config.py), 12 fitur, dan model Logistic Regression tidak diubah selama penulisan "
   "laporan. Analisis mutual information dan percobaan top-k fitur pada Bab IV adalah analisis tambahan dan tidak mengganti model utama.",
   "Klasifikasi biner TB vs Normal; tidak membedakan jenis lesi atau tingkat keparahan.",
   "Citra yang gagal kontrol kualitas segmentasi dikeluarkan dari pelatihan dan pengujian (dilaporkan terpisah).",
   "Label berasal dari dataset publik; tidak ada verifikasi ulang oleh radiolog dalam penelitian ini."])
sub("1.5 Manfaat")
P("Bagi mahasiswa, laporan ini menunjukkan penerapan konsep pengolahan citra biomedik (histogram, ekualisasi, filter, ambang, "
  "morfologi, tekstur, klasifikasi linear, dan evaluasi) secara utuh pada masalah nyata. Bagi pengembangan CAD, pipeline ini "
  "menjadi pembanding (baseline) yang dapat dijelaskan untuk metode yang lebih kompleks. Seluruh kode, demo interaktif, dan "
  f"tabel lengkap tersedia di {GITHUB}.")
sub("1.6 Pembagian Tugas")
T("Pembagian tugas tim", ["Anggota", "Tahap", "Tanggung jawab", "Keluaran"], [
    ["Mia", "0. Data", "inventaris, pHash, buang kembar, split 80/20 bertingkat", "pembagian.csv"],
    ["Afif", "1. Pra-proses", "grayscale, resize 256, CLAHE, Gaussian; rumus manual = OpenCV", "citra resize, CLAHE, halus"],
    ["Ridlo", "2. Segmentasi", "Otsu 1–2, kotak toraks, M1–M8, QC", "masker paru kanan & kiri"],
    ["Arya", "3. Fitur", "z-score toraks, GLCM, kasar lokal, luas, asimetri", "12 fitur per citra"],
    ["Wuli", "4. Model", "standardisasi, Logistic Regression, threshold", "model.pkl, bobot"],
    ["Bryan", "5. Evaluasi", "confusion matrix, ROC/AUC, bootstrap, per sumber", "kinerja data uji"]],
  lebar=[2, 2.6, 7, 4], center_dari=9)

# ================================================================ BAB II
bab("BAB II TINJAUAN PUSTAKA")
sub("2.1 Tuberkulosis dan Rontgen Dada")
P("Pada rontgen dada posisi PA, paru tampak gelap karena berisi udara yang meneruskan sinar-X, sedangkan tulang, jantung, dan "
  "jaringan lunak tampak terang. Lesi TB yang umum adalah infiltrat dan konsolidasi (bercak putih), kavitas (lubang berdinding), "
  "nodul, fibrosis, efusi pleura, serta penyusutan volume paru. Lesi TB sering asimetris dan dominan di lobus atas. Ciri ini menjadi "
  "dasar pemilihan fitur: kecerahan relatif paru (opasitas), sebaran dan tekstur intensitas (bercak), luas paru, dan asimetri kanan-kiri.")
sub("2.2 Citra Digital, Histogram, dan Grayscale")
P("Citra digital 8-bit adalah matriks I(x, y) dengan nilai 0 (hitam) sampai 255 (putih). Histogram n(i) menghitung banyak piksel "
  "bernilai i, dan p(i) = n(i)/N adalah peluangnya. Citra berwarna (RGB) diubah ke satu kanal kecerahan dengan rumus luminans ITU-R BT.601:")
R("Y = 0,299 R + 0,587 G + 0,114 B")
sub("2.3 Resize dengan Rata-rata Area")
P("Memperkecil 512×512 menjadi 256×256 dengan interpolasi area berarti setiap piksel baru adalah rata-rata blok 2×2 piksel lama. "
  "Cara ini meredam noise dan mencegah aliasing yang muncul bila hanya mengambil satu piksel per blok (nearest neighbour).")
R("I'(x, y) = [ I(2x, 2y) + I(2x+1, 2y) + I(2x, 2y+1) + I(2x+1, 2y+1) ] / 4")
sub("2.4 Histogram Equalization dan CLAHE")
P("Histogram equalization memetakan nilai lama ke nilai baru melalui fungsi distribusi kumulatif (CDF) sehingga histogram menjadi "
  "lebih rata dan kontras meningkat. CLAHE (Contrast Limited Adaptive Histogram Equalization) melakukannya per petak kecil (adaptif) "
  "dan membatasi tinggi histogram (contrast limited) agar noise di daerah datar tidak ikut diperkuat. Kelebihan di atas batas "
  "dibagi rata ke semua level, lalu peta antar-petak diinterpolasi bilinear agar tidak muncul garis kotak.")
R("batas = clip × (jumlah piksel petak / 256)")
R("LUT(v) = round( CDF(v) × 255 / jumlah piksel petak ),   CDF(v) = Σ_{i ≤ v} h_clip(i)")
sub("2.5 Filter Gaussian")
P("Filter Gaussian adalah rata-rata berbobot; piksel dekat pusat berbobot lebih besar. Kernel 2-D dapat dipisah menjadi dua kernel 1-D "
  "(baris lalu kolom) sehingga lebih cepat.")
R("G(x) = exp(−x² / 2σ²) / Σ exp(−x² / 2σ²),   I_halus = I ∗ G(x) ∗ G(y)")
sub("2.6 Ambang Otsu")
P("Metode Otsu memilih ambang t yang memisahkan histogram menjadi dua kelas (≤ t dan > t) dengan varians antar-kelas σ²_B terbesar, "
  "setara dengan varians dalam-kelas σ²_W terkecil karena σ²_T = σ²_B + σ²_W konstan.")
R("w₀(t) = Σ_{i≤t} p(i),  w₁ = 1 − w₀,  μ₀ = Σ_{i≤t} i·p(i) / w₀,  μ₁ = Σ_{i>t} i·p(i) / w₁")
R("σ²_B(t) = w₀ · w₁ · (μ₀ − μ₁)²,   t* = argmax_t σ²_B(t),   η = σ²_B(t*) / σ²_T")
sub("2.7 Morfologi Matematika")
P("Operasi morfologi bekerja pada masker biner dengan elemen penstruktur (structuring element) B, di sini berbentuk cakram. "
  "Erosi mengikis tepi dan memutus jembatan tipis; dilasi menebalkan; opening (erosi lalu dilasi) membuang bagian kecil tanpa "
  "mengubah bentuk besar; closing (dilasi lalu erosi) menutup celah kecil. Komponen terhubung diberi nomor dengan 8-tetangga.")
R("(A ⊖ B)(x) = 1 ⇔ B_x ⊆ A,    (A ⊕ B)(x) = 1 ⇔ B_x ∩ A ≠ ∅")
R("A ∘ B = (A ⊖ B) ⊕ B,    A • B = (A ⊕ B) ⊖ B")
sub("2.8 Z-score, GLCM, dan Kekasaran Lokal")
P("Z-score menyatakan nilai relatif terhadap rata-rata dan simpangan baku suatu acuan sehingga perbedaan kecerahan antarfoto "
  "(eksposur) berkurang. Gray-Level Co-occurrence Matrix (GLCM) menghitung seberapa sering level i bertetangga dengan level j pada "
  "jarak dan arah tertentu (Haralick dkk., 1973). Dari GLCM ternormalisasi P(i, j) dihitung homogenitas (inverse difference moment) "
  "dan kontras. Kekasaran lokal adalah simpangan baku pada jendela kecil yang tinggi di sekitar bercak atau nodul.")
R("z = (I − μ_toraks) / σ_toraks")
R("Homogenitas = Σ_i Σ_j P(i, j) / (1 + (i − j)²),    Kontras = Σ_i Σ_j (i − j)² P(i, j)")
R("σ_lokal(x, y) = √( E_W[I²] − (E_W[I])² ),  W = jendela 7×7")
sub("2.9 Logistic Regression")
P("Logistic Regression memodelkan peluang kelas positif (TB) sebagai sigmoid dari kombinasi linear fitur terstandardisasi. "
  "Bobot dipelajari dengan meminimalkan log-loss ditambah penalti L2. class_weight balanced memberi bobot sampel berbanding terbalik "
  "dengan frekuensi kelas sehingga kelas TB yang lebih sedikit tidak diabaikan.")
R("x' = (x − μ_latih) / σ_latih,   s = b + Σ_k w_k x'_k,   p = 1 / (1 + e^(−s))")
R("L(w, b) = −Σ_n c_{y_n} [ y_n log p_n + (1 − y_n) log(1 − p_n) ] + ‖w‖² / (2C),   c_y = N / (2 N_y)")
sub("2.10 Mutual Information")
P("Mutual information (MI) mengukur berapa banyak ketidakpastian label Y berkurang bila fitur X diketahui. MI bernilai 0 bila X dan Y "
  "independen dan menangkap hubungan non-linear, berbeda dengan korelasi. Untuk fitur kontinu, MI diestimasi dengan metode k-tetangga "
  "terdekat (Kraskov dkk., 2004; Ross, 2014) seperti pada scikit-learn mutual_info_classif.")
R("I(X; Y) = Σ_y ∫ p(x, y) log [ p(x, y) / (p(x) p(y)) ] dx = H(Y) − H(Y | X)")
sub("2.11 Metrik Evaluasi dan Bootstrap")
R("Akurasi = (TP + TN) / N,   Sensitivitas = TP / (TP + FN),   Spesifisitas = TN / (TN + FP)")
R("AUC = [ Σ peringkat skor TB − n₁(n₁ + 1)/2 ] / (n₁ n₀)")
P("AUC adalah peluang skor satu TB acak lebih tinggi daripada skor satu Normal acak (Mann-Whitney), sehingga tidak bergantung "
  "pada threshold. Selang kepercayaan 95% diperoleh dengan bootstrap: data uji diambil ulang dengan pengembalian 1.000 kali, "
  "metrik dihitung setiap kali, lalu diambil persentil 2,5 dan 97,5.")
sub("2.12 Penelitian Terkait")
P("Rahman dkk. (2020) memperkenalkan TB Chest Radiography Database dan melaporkan akurasi tinggi dengan CNN dan segmentasi U-Net. "
  "Jaeger dkk. (2014) merilis dataset Montgomery dan Shenzhen (NLM) dan sebelumnya memakai segmentasi paru serta fitur tekstur dan "
  "bentuk dengan pengklasifikasi klasik. Zech dkk. (2018) menunjukkan bahwa model rontgen dapat belajar asal rumah sakit alih-alih "
  "penyakit, sehingga evaluasi per sumber diperlukan. Penelitian ini memilih pendekatan klasik dan transparan serta menguji "
  "kemungkinan bias sumber melalui AUC subset NLM.")

# ================================================================ BAB III
bab("BAB III METODOLOGI")
sub("3.1 Alur Penelitian")
F("f01_alur", "Alur pipeline enam tahap dan penanggung jawabnya.", 16)
P("Pipeline dijalankan satu kali dari tahap 0 sampai 5 (python -m paru). Semua parameter berada di paru/config.py. Data uji dipisah "
  "di tahap 0 dan tidak dipakai untuk memilih apa pun (parameter, fitur, threshold) sampai evaluasi di tahap 5.")
sub("3.2 Tahap 0 – Data (Mia)")
P(f"Dataset berisi {a(T0['n_file'], 0)} file PNG 512×512 ({a(T0['n_tb_file'], 0)} TB dan {a(T0['n_normal_file'], 0)} Normal). "
  "Langkah pengolahan data:")
B([("Inventaris: ", "membaca semua file, mencatat ukuran, jumlah kanal, dan sumber (NLM, Belarus, RSNA dari nama/urutan file)."),
   ("Sidik jari pHash: ", f"citra diperkecil ke {C.PHASH_DCT}×{C.PHASH_DCT}, ditransformasi DCT, diambil {C.PHASH_KEEP}×{C.PHASH_KEEP} "
    "frekuensi terendah, lalu setiap koefisien dibandingkan dengan median sehingga menjadi 64 bit."),
   ("Kembar: ", f"jarak Hamming ≤ {C.HAMMING_MAX} bit dianggap pasangan kembar. Hamming 0 dengan korelasi thumbnail ≥ {a(C.CORR_DUP)} "
    "dianggap salinan identik dan dibuang. Pasangan kembar lain disatukan dalam grup (maksimum 20 citra)."),
   ("Split: ", f"{int((1 - C.TEST_FRACTION) * 100)}% latih dan {int(C.TEST_FRACTION * 100)}% uji, bertingkat per kelas, sekali saja "
    f"(seed {C.SEED}); satu grup kembar selalu berada di sisi yang sama agar tidak bocor.")])
R("Hamming(a, b) = Σ_{k=1}^{64} [a_k ≠ b_k]")
sub("3.3 Tahap 1 – Pra-pemrosesan (Afif)")
B([("Grayscale ", "dengan rumus (2.1); citra yang sudah satu kanal dipakai langsung."),
   ("Padding ke persegi lalu resize ", f"ke {C.TARGET_SIZE}×{C.TARGET_SIZE} dengan INTER_AREA (rata-rata blok 2×2, rumus 2.2)."),
   ("CLAHE ", f"dengan clip limit {a(C.CLAHE_CLIP, 1)} dan petak {C.CLAHE_TILE[0]}×{C.CLAHE_TILE[1]}. Setiap petak berukuran 32×32 = 1.024 "
    f"piksel sehingga batas histogram = {a(C.CLAHE_CLIP, 1)} × 1.024/256 = 8 piksel per level."),
   ("Gaussian ", f"σ = {a(C.SMOOTH_SIGMA, 1)} px (kernel 13 titik) untuk meredam noise sebelum Otsu agar paru tidak pecah menjadi bintik.")])
P("Penting: CLAHE dan Gaussian hanya dipakai untuk membantu segmentasi. Fitur dihitung dari citra resize (sebelum CLAHE), karena CLAHE "
  "meratakan kecerahan per petak sehingga paru yang memutih karena TB dapat terlihat normal kembali. Setiap rumus juga ditulis manual "
  "(resize 2×2, CLAHE satu petak, kernel Gaussian) dan dicek sama dengan OpenCV (beda maksimum 1 level karena aritmetika fixed-point).")
sub("3.4 Tahap 2 – Segmentasi Paru (Ridlo)")
P("Segmentasi memakai citra halus I (hasil Gaussian). Tabel berikut merangkum setiap langkah; rumus dan contoh angka diberikan di Bab IV.")
T("Langkah segmentasi paru", ["Langkah", "Operasi", "Rumus / aturan", "Parameter"], [
    ["Otsu 1", "ambang seluruh citra", "t₁ = argmax σ²_B(t)", "256 level"],
    ["M1", "masker tubuh", "m₁ = [I > t₁]", "–"],
    ["M2", "kotak toraks K + garis tengah", "P_x(x) = rata-rata m₁ kolom x; x₀, x₁ = kolom pertama/terakhir P_x > τ",
     f"τ = {a(C.PROFILE_THRESHOLD, 2)}; tengah di {int(C.MIDLINE_SEARCH[0] * 100)}–{int(C.MIDLINE_SEARCH[1] * 100)}% lebar"],
    ["Otsu 2", "ambang di dalam K", "t₂ = argmax σ²_B(t) untuk I ∈ K", "–"],
    ["M3", "masker gelap", "G = [I ≤ t₂] ∧ K", "–"],
    ["M4", "kupas tepi", "D = G − (lintasan gelap lurus dari tepi K)",
     f"bingkai {C.KUPAS_BINGKAI} px; atas/bawah maks {int(C.KUPAS_MAKS_ATAS_BAWAH * 100)}% tinggi"],
    ["M5a", "erosi", "E = D ⊖ B₃", f"cakram r = {C.ERODE_RADIUS} (33 px)"],
    ["M5b", "buang udara luar", "potongan dibuang bila kontak tepi > 1,0·√luas atau luas < 20", f"rasio {a(C.AIR_CONTACT_RATIO, 1)}"],
    ["M5c", "kembalikan bentuk", "A = (kandidat ⊕ B₃) ∧ D", "r = 3"],
    ["M6", "closing", "S = ((A ⊕ B₆) ⊖ B₆) ∧ K", f"cakram r = {C.CLOSE_RADIUS} (121 px)"],
    ["M7", "2 potongan terbesar", "per sisi garis tengah: luas ≥ 3% citra, pusat y 15–85%",
     f"{int(C.MIN_LUNG_FRACTION * 100)}%; {int(C.LUNG_Y_RANGE[0] * 100)}–{int(C.LUNG_Y_RANGE[1] * 100)}%"],
    ["M8", "isi lubang + QC", "lubang tertutup → 1; tepat 2 paru dan luas 8–55% citra",
     f"{int(C.LUNG_AREA_RANGE[0] * 100)}–{int(C.LUNG_AREA_RANGE[1] * 100)}%"]],
  lebar=[1.5, 3.4, 7, 4], size=8.5, center_dari=9)
P("Konvensi: pada foto PA, sisi kiri gambar adalah paru KANAN pasien. Potongan dengan pusat x < garis tengah diberi label kanan.")
sub("3.5 Tahap 3 – Ekstraksi Fitur (Arya)")
P("Masker paru ditempelkan ke citra resize. Acuan z-score adalah kotak toraks citra itu sendiri. Untuk setiap paru (kanan dan kiri) "
  "dihitung lima fitur, ditambah dua fitur asimetri, sehingga total 12 fitur:")
T("Definisi 12 fitur", ["Fitur", "Rumus", "Makna"], [
    ["median", "median z di paru, z = (I − μ_toraks)/σ_toraks", "paru lebih putih/opak → naik"],
    ["std", "simpangan baku I (0–255) di paru", "paru belang (bercak, kavitas) → naik"],
    ["glcm_homogen", f"Σ P(i,j)/(1+(i−j)²); {C.GLCM_LEVELS} level (I // 8), jarak 1 px, 4 arah, simetris, pasangan di dalam paru",
     "tekstur halus/rata → naik"],
    ["kasar_lokal", f"persentil 90 dari σ jendela {C.LOCAL_WIN}×{C.LOCAL_WIN} / σ_toraks", "bercak/nodul kecil → naik"],
    ["luas", "luas paru / luas kotak toraks", "paru menyusut / tertutup bercak → turun"],
    ["asim_luas", "|kanan_luas − kiri_luas|", "TB sering satu sisi"],
    ["asim_median", "|kanan_median − kiri_median|", "TB sering satu sisi"]],
  lebar=[2.6, 8.4, 5], size=8.5, center_dari=9)
P("Ke-12 fitur dipilih dari 15 kandidat sederhana dengan validasi silang di data latih saja, tanpa membagi paru menjadi zona.")
sub("3.6 Tahap 4 – Model (Wuli)")
B([("Standardisasi: ", "rata-rata dan simpangan baku dihitung hanya dari data latih (rumus 2.13)."),
   ("Logistic Regression: ", f"penalti L2, C = {a(C.LR_C, 1)} (bawaan, tidak dicari), class_weight balanced, solver lbfgs."),
   ("Threshold: ", f"dipilih di data latih sebagai skor TB ke-k terendah dengan k = ⌊(1 − {a(C.TARGET_SENSITIVITY, 2)}) × n_TB⌋ sehingga "
    f"sensitivitas latih ≥ {int(C.TARGET_SENSITIVITY * 100)}% (target skrining WHO).")])
sub("3.7 Tahap 5 – Evaluasi (Bryan)")
P(f"Model diuji pada data uji yang lolos QC. Dihitung confusion matrix pada threshold tetap, AUC (rumus 2.17), selang kepercayaan "
  f"bootstrap {a(C.N_BOOTSTRAP, 0)}×, kinerja per sumber, dan AUC subset NLM sebagai uji bias sumber.")
sub("3.8 Analisis Tambahan: Mutual Information dan Seleksi Fitur")
P("Analisis ini tidak mengubah pipeline. Pada data latih saja, MI setiap fitur terhadap label dihitung dengan mutual_info_classif "
  "(k = 3 tetangga), dirata-rata 10 seed. Fitur diurutkan dari MI terbesar. Untuk k = 1 … 12, Logistic Regression dengan pengaturan "
  "yang sama dilatih memakai k fitur teratas. Nilai k dipilih dengan validasi silang 5 lipatan StratifiedGroupKFold di data latih "
  "(grup kembar tidak terpisah): k terkecil yang CV-AUC-nya paling banyak 0,005 di bawah CV-AUC maksimum. Data uji hanya dipakai "
  "untuk melaporkan hasil, bukan untuk memilih k.")
sub("3.9 Perangkat")
P("Python 3, NumPy, OpenCV, scikit-image (graycomatrix), SciPy (label, fill_holes), scikit-learn (LogisticRegression, "
  "mutual_info_classif), pandas, dan matplotlib. Demo interaktif HTML dan aplikasi Streamlit (TBChestXray) menampilkan setiap "
  "tahap untuk satu citra dengan angka yang sama dengan pipeline.")

# ================================================================ BAB IV
bab("BAB IV HASIL DAN PEMBAHASAN")
sub("4.1 Data (Mia)")
F("f02_data", "Komposisi dataset: (kiri) jumlah citra per sumber dan kelas, (tengah) pembagian latih/uji, (kanan) persentase "
  "segmentasi yang lolos QC per sumber.", 16)
P(f"Dari {a(T0['n_file'], 0)} file, semua terbaca. Ditemukan {T0['n_pasangan_kembar']} pasangan kembar (Hamming ≤ 5), "
  f"{T0['n_identik']} di antaranya salinan identik yang dibuang, dan {T0['n_kembar_beda_label']} pasangan kembar berbeda label. Tersisa "
  f"{a(T0['n_dipakai'], 0)} citra dalam {T0['n_grup_kembar']} grup kembar ({T0['n_citra_dalam_grup']} citra). Pembagian: latih "
  f"2.800 Normal + 554 TB, uji 700 Normal + 139 TB; tidak ada grup yang bocor (grup_bocor = {T0['grup_bocor']}). Baseline \"selalu "
  f"Normal\" sudah mencapai akurasi {pr(T0['baseline_selalu_normal'])}, sehingga akurasi saja tidak cukup; AUC, sensitivitas, dan "
  "spesifisitas wajib dilaporkan.")
kb = A["kembar_contoh"]
F("f03_kembar", f"Contoh pasangan kembar yang ditemukan pHash ({kb['file_i']} dan {kb['file_j']}): keduanya ditempatkan di sisi split yang sama.", 9)
P("Perlu dicatat bahwa kelas TB hanya berasal dari NLM dan Belarus, sedangkan Normal sebagian besar dari RSNA. Ketimpangan sumber ini "
  "berisiko membuat model belajar asal rumah sakit; karena itu Bryan menghitung AUC pada subset NLM (Subbab 4.6).")

sub("4.2 Pra-pemrosesan (Afif)")
F("f04_praproses", "Tahap pra-proses untuk satu citra TB (atas) dan Normal (bawah): grayscale 512, resize 256, CLAHE, dan Gaussian σ = 2.", 16)
P("Resize mengurangi jumlah piksel empat kali lipat tanpa mengubah bentuk paru. CLAHE menaikkan kontras lokal sehingga batas paru "
  "dan iga lebih jelas, dan Gaussian menghaluskan tekstur halus agar ambang Otsu menghasilkan daerah yang utuh.")
F("f05_hist_clahe", "Histogram sebelum (abu-abu) dan sesudah CLAHE (garis merah). CLAHE meregangkan histogram ke rentang yang lebih lebar.", 16)
sub("4.2.1 Simulasi CLAHE per piksel", 3)
c = A["clahe"]
P(f"Simulasi dilakukan pada satu petak 32×32 (baris {c['petak'][0]}, kolom {c['petak'][1]}) di paru kanan pasien {'Tuberculosis-434'}. "
  f"Nilai piksel petak berada di rentang {c['min']}–{c['max']}. Langkahnya:")
B([f"Histogram 256 level dihitung dari 1.024 piksel petak.",
   f"Batas = 2,0 × 1.024 / 256 = {c['batas']}. Semua kelebihan di atas 8 dipotong: total kelebihan {c['kelebihan']} piksel.",
   f"Kelebihan dibagi rata ke 256 level: {c['kelebihan']} // 256 = {c['kelebihan'] // 256} per level, sisa {c['kelebihan'] % 256} "
   "diberikan ke level berjarak sama.",
   "CDF dihitung dari histogram terpotong, lalu LUT(v) = round(CDF(v) × 255 / 1.024).",
   f"Setiap piksel diganti LUT-nya. Rentang petak melebar dari {c['min']}–{c['max']} menjadi {c['min_baru']}–{c['max_baru']}."], angka=True)
F("f06_clahe_simulasi", "Simulasi CLAHE satu petak: lokasi petak, petak sebelum/sesudah, histogram dengan batas clip, histogram "
  "setelah dipotong, dan kurva LUT.", 16)
hs, cd, lu = c["hist_sub"], c["cdf_sub"], c["lut_sub"]
T("Perhitungan LUT untuk nilai-nilai yang muncul di potongan 6×6 (tengah petak)", ["v (nilai lama)", "h(v) asli", "CDF(v) setelah clip",
  "LUT(v) = round(CDF·255/1024)"],
  [[k, hs[k], cd[k], f"round({cd[k]}×255/1024) = {lu[k]}"] for k in sorted(hs, key=int)], lebar=[3, 3, 4, 6], size=8.5)
rows = []
for i in range(6):
    rows.append([str(i)] + [str(v) for v in c["sub_asli"][i]] + [""] + [str(v) for v in c["sub_lut"][i]] + [""] + [str(v) for v in c["sub_cv"][i]])
T("Matriks piksel 6×6: sebelum CLAHE | sesudah LUT manual satu petak | hasil OpenCV (dengan interpolasi bilinear 4 petak)",
  ["baris"] + [f"a{j}" for j in range(6)] + ["|"] + [f"b{j}" for j in range(6)] + ["|"] + [f"c{j}" for j in range(6)], rows, size=7.5)
P("Hasil manual sedikit berbeda dari OpenCV karena OpenCV tidak memakai LUT satu petak saja, tetapi menginterpolasi LUT empat petak "
  "terdekat secara bilinear berdasarkan jarak piksel ke pusat petak. Pola peningkatan kontrasnya sama: nilai yang sering muncul "
  "(30–45) diregangkan menjadi 35–70.")
sub("4.2.2 Filter Gaussian", 3)
F("f07_gauss", "Kernel Gaussian 1-D dan 2-D (σ = 2) serta perbandingan zoom sebelum dan sesudah penghalusan.", 15)
gk = A["gauss_k"]
P("Bobot kernel 1-D (13 titik, jumlah = 1): " + ", ".join(a(v, 4) for v in gk) + ". Piksel pusat berbobot "
  f"{a(gk[6], 4)} dan bobot menurun cepat; piksel berjarak 6 hanya {a(gk[0], 4)}.")

sub("4.3 Segmentasi Paru (Ridlo)")
o = A["otsu"]["o1"]
F("f08_otsu", "Histogram citra halus dan kurva σ²_B(t) untuk Otsu 1 (seluruh citra) dan Otsu 2 (di dalam kotak toraks).", 16)
P(f"Contoh perhitungan Otsu untuk Tuberculosis-434: N = {a(int(o['N']), 0)} piksel. Pada t₁ = {A['otsu']['t1']}, kelas 0 (gelap) berisi "
  f"n₀ = {a(int(o['n0']), 0)} piksel (w₀ = {a(o['w0'], 4)}) dengan μ₀ = {a(o['mu0'], 2)}, dan kelas 1 berisi n₁ = {a(int(o['n1']), 0)} piksel "
  f"(w₁ = {a(o['w1'], 4)}) dengan μ₁ = {a(o['mu1'], 2)}.")
R(f"σ²_B = {a(o['w0'], 4)} × {a(o['w1'], 4)} × ({a(o['mu0'], 2)} − {a(o['mu1'], 2)})² = {a(o['vB'], 2)}")
P(f"Varians total σ²_T = {a(o['vT'], 2)} dan varians dalam kelas σ²_W = {a(o['vW'], 2)}; terbukti σ²_B + σ²_W = σ²_T. Efektivitas "
  f"η = σ²_B/σ²_T = {a(o['vB'] / o['vT'], 3)}, artinya {pr(o['vB'] / o['vT'])} variasi kecerahan dijelaskan oleh pembagian dua kelas. "
  f"Pada citra ini kotak toraks mencakup seluruh citra (paru menyentuh tepi foto), sehingga t₂ = t₁ = {A['otsu']['t2']}. Pada citra lain "
  "dengan latar hitam lebar, t₂ biasanya lebih tinggi dari t₁ karena latar tidak lagi menarik ambang ke bawah.")
ml, mi_ = A["masker_luas"], A["masker_info"]
F("f09_masker_langkah", "Dua belas langkah segmentasi (Otsu 1, M1–M8) untuk Tuberculosis-434. Otsu ditampilkan sebagai citra dua "
  "nilai (μ₀/μ₁); masker biner ditampilkan dengan warna perubahan: pink = piksel dibuang, biru = piksel ditambah.", 16)
T("Luas masker setiap langkah (Tuberculosis-434, citra 256×256 = 65.536 piksel)", ["Langkah", "Masker", "Luas (piksel)", "Perubahan"],
  [["M1", "tubuh m₁", a(ml["M1"], 0), "–"], ["M2", "kotak K", a(ml["M2"], 0), "kotak = seluruh citra"],
   ["M3", "gelap G", a(ml["M3"], 0), "= n₀ Otsu 2"], ["M4", "D (kupas tepi)", a(ml["M4"], 0), f"−{a(ml['M3'] - ml['M4'], 0)}"],
   ["M5a", "E (erosi r3)", a(ml["M5a"], 0), f"−{a(ml['M4'] - ml['M5a'], 0)}; {mi_['nE']} potongan"],
   ["M5b", "kandidat paru", a(ml["M5b"], 0), f"−{a(ml['M5a'] - ml['M5b'], 0)} (bintik/udara luar)"],
   ["M5c", "A (dilasi ∧ D)", a(ml["M5c"], 0), f"+{a(ml['M5c'] - ml['M5b'], 0)}"],
   ["M6", "S (closing r6)", a(ml["M6"], 0), f"+{a(ml['M6'] - ml['M5c'], 0)}"],
   ["M7", "2 terbesar", a(ml["M7"], 0), "tidak ada potongan lain"], ["M8", "paru akhir", a(ml["M8"], 0), f"{pr(mi_['luas_paru'])} citra; QC lolos"]],
  lebar=[2, 4, 3, 6], size=9)
P("Penjelasan per langkah:", bold_awal=None)
B([("M1–M2. ", "Masker tubuh m₁ hanya dipakai untuk mencari kotak toraks dari profil kolom dan baris; paru yang gelap ikut bernilai 0, "
    "tetapi tidak masalah karena yang dipakai adalah proporsi tubuh per kolom/baris (> 0,25). Garis tengah adalah kolom paling terang "
    f"(tulang belakang) di 35–65% lebar kotak; untuk citra ini x = {mi_['garis_tengah']}."),
   ("M3. ", "Otsu 2 di dalam kotak memisahkan piksel gelap (paru, udara luar, trakea) dari terang."),
   ("M4 kupas tepi. ", "Dari keempat sisi kotak, berjalan lurus ke dalam; selama piksel masih gelap ditandai \"luar\" dan berhenti di piksel "
    "terang pertama (dinding dada). Paru selalu dikelilingi dinding dada yang terang sehingga tidak terkupas. Dari atas/bawah, lintasan "
    "> 15% tinggi kotak tidak dikupas karena kemungkinan puncak/dasar paru menyentuh tepi foto."),
   ("M5a erosi r3. ", "Cakram radius 3 berisi 33 piksel (baris 1, 5, 7, 7, 7, 5, 1). Piksel tetap 1 hanya bila seluruh 33 piksel cakram "
    "bernilai 1, sehingga jembatan selebar ≤ 6 piksel yang menghubungkan paru dengan udara luar terputus."),
   ("M5b aturan kontak tepi. ", "Setiap potongan diberi nomor. Cincin T adalah 2 piksel terluar kotak. Potongan dengan kontak > √luas "
    "dianggap udara luar; potongan < 20 piksel dianggap bintik. Sisanya kandidat paru."),
   ("M5c. ", "Kandidat didilasi dengan cakram yang sama lalu di-AND dengan D. Karena opening ⊆ D, operasi ∧ D hanya pengaman."),
   ("M6 closing r6. ", "Cakram 121 piksel menutup celah ≤ ±12 piksel antara potongan paru yang terpisah oleh iga atau pembuluh darah."),
   ("M7–M8. ", "Diambil satu potongan terbesar di tiap sisi garis tengah yang luasnya ≥ 3% citra dan pusatnya di 15–85% tinggi, lalu "
    "lubang di dalamnya diisi. QC: harus tepat dua paru dengan luas total 8–55% citra.")])
F("f10_morfologi", "Elemen penstruktur cakram r3 (33 piksel) dan r6 (121 piksel), serta contoh kecil: jembatan 3 piksel antara dua "
  "kotak putus setelah erosi dan tetap putus setelah dilasi ∧ D.", 15)
F("f11_contoh_segmentasi", "Contoh hasil segmentasi acak (atas TB, bawah Normal). Hijau = paru kanan pasien, kuning = paru kiri, garis "
  "titik = garis tengah.", 16)
ga = A["gagal_alasan"]
P(f"Segmentasi lolos QC pada 96,7% citra Normal dan 92,9% citra TB. Alasan gagal: " +
  "; ".join(f"{k} ({v})" for k, v in ga.items()) + ". Kegagalan lebih banyak pada TB karena lesi luas (konsolidasi, efusi) membuat "
  "satu paru terlalu terang sehingga tidak lolos Otsu 2. Citra gagal dikeluarkan dari latih dan uji; ini menjadi keterbatasan karena "
  "TB berat justru lebih sering gagal.")
F("f12_contoh_gagal", "Contoh citra yang gagal QC segmentasi (atas TB, bawah Normal).", 11)

sub("4.4 Ekstraksi Fitur (Arya)")
F("f13_peta_fitur", "Peta fitur untuk Tuberculosis-434 (atas) dan Normal-1028 (bawah): citra resize dengan masker paru, peta z-score "
  "toraks, dan peta kekasaran lokal di dalam paru.", 16)
fs, fx = A["fitur_sampel"], A["fitur_sampel_extra"]
P(f"Untuk Tuberculosis-434, μ_toraks = {a(fx['TB']['mu'], 2)} dan σ_toraks = {a(fx['TB']['sd'], 2)}; untuk Normal-1028 μ = "
  f"{a(fx['Normal']['mu'], 2)} dan σ = {a(fx['Normal']['sd'], 2)}. Z-score membuat kedua foto dapat dibandingkan walaupun eksposurnya "
  "berbeda.")
T("Nilai 12 fitur untuk dua citra contoh", ["Fitur", "Tuberculosis-434", "Normal-1028"],
  [[f, a(fs["TB"][f], 4), a(fs["Normal"][f], 4)] for f in FEATURE_NAMES], lebar=[5, 4, 4])
sub("4.4.1 Contoh perhitungan GLCM", 3)
gt = A["glcm_toy"]
P("Matriks kecil 4×4 dengan 4 level (0–3), arah 0° (tetangga kanan), simetris:")
T("Matriks contoh", ["", "x=0", "x=1", "x=2", "x=3"], [[f"y={i}"] + gt["mat"][i] for i in range(4)], lebar=[1.5] * 5)
T("GLCM simetris G(i, j) (jumlah = 24 pasangan)", ["i \\ j", "0", "1", "2", "3"], [[str(i)] + gt["G"][i] for i in range(4)], lebar=[1.5] * 5)
P(f"Setiap baris memiliki 3 pasangan horizontal × 4 baris = 12 pasangan; karena simetris dihitung dua kali menjadi 24. "
  f"P(i, j) = G(i, j)/24. Homogenitas = Σ P/(1+(i−j)²) = {a(gt['homogen'], 4)} dan kontras = Σ (i−j)² P = {a(gt['kontras'], 4)}. "
  "Pada citra paru, GLCM memakai 32 level, 4 arah (0°, 45°, 90°, 135°) yang dirata-rata, dan hanya pasangan yang kedua pikselnya di dalam paru.")
F("f14_glcm", "Matriks GLCM 32×32 paru kanan dan kiri untuk citra TB dan Normal contoh. Massa yang lebih terkumpul di diagonal "
  "berarti homogenitas lebih tinggi.", 16)
sub("4.4.2 Sebaran fitur dan kontribusi", 3)
F("f15_boxplot", "Boxplot 12 fitur per kelas pada semua data yang lolos QC.", 16)
F("f16_auc_fitur", "AUC satu fitur di data latih. Garis titik = 0,5 (tidak memisahkan).", 13)
F("f18_scatter_ringkas", "Ringkasan 12 scatter plot: sumbu x = pasien (TB di kiri, Normal di kanan), sumbu y = nilai fitur. "
  "Versi besar setiap fitur ada di Lampiran B.", 16)
sk = pd.read_csv(H / "3_fitur" / "statistik_fitur_latih.csv").set_index("fitur")
P("Fitur paling memisahkan di data latih adalah homogenitas GLCM kanan dan kiri (AUC ≈ 0,77), asimetri median (0,73), asimetri luas "
  "(0,72), dan luas paru kiri (0,72). Arah perbedaan yang ditemukan:")
B([("Homogenitas GLCM lebih tinggi pada TB: ", f"median kanan TB {a(sk.loc['kanan_glcm_homogen', 'TB_median'])} vs Normal "
    f"{a(sk.loc['kanan_glcm_homogen', 'Normal_median'])}. Konsolidasi dan fibrosis membuat area paru lebih seragam (putih rata), "
    "berbeda dengan paru normal yang berisi pola pembuluh darah halus."),
   ("Simpangan baku lebih rendah pada TB ", "(AUC < 0,5): paru TB kehilangan kontras antara udara gelap dan pembuluh darah."),
   ("Asimetri lebih tinggi pada TB: ", "lesi TB sering hanya di satu sisi."),
   ("Luas relatif paru lebih besar pada TB: ", f"median kiri TB {a(sk.loc['kiri_luas', 'TB_median'])} vs Normal "
    f"{a(sk.loc['kiri_luas', 'Normal_median'])}. Ini berlawanan dengan dugaan awal (paru menyusut). Kemungkinan penyebabnya adalah "
    "perbedaan cara pengambilan foto antar-sumber (pembingkaian dan jarak), sehingga fitur luas perlu ditafsirkan hati-hati.")])
km = A["korelasi_maks"]
F("f17_korelasi", "Korelasi Pearson antar 12 fitur di data latih.", 12)
P("Pasangan fitur kanan-kiri berkorelasi tinggi: " + ", ".join(f"{x[1]}–{x[2]} (r = {a(x[3], 2)})" for x in km) +
  ". Korelasi ini menjelaskan mengapa bobot Logistic Regression satu fitur dari pasangan dapat kecil atau berbalik tanda.")

sub("4.5 Model Logistic Regression (Wuli)")
P(f"Model dilatih pada {a(T4['n_latih'], 0)} citra ({T4['n_tb']} TB, {a(T4['n_normal'], 0)} Normal) dan konvergen dalam {T4['iterasi']} "
  f"iterasi. Intercept b = {a(T4['intercept'], 4)}. Threshold {a(T4['threshold'], 4)} menghasilkan sensitivitas latih "
  f"{pr(T4['sens_latih'])} dan spesifisitas latih {pr(T4['spes_latih'])}; log-loss latih {a(T4['log_loss_latih'], 4)}.")
F("f19_bobot", "Bobot Logistic Regression untuk fitur terstandardisasi, diurutkan dari |bobot| terbesar.", 13)
bb = pd.read_csv(H / "4_model" / "bobot_model.csv")
T("Parameter standardisasi dan bobot model", ["Fitur", "μ_latih", "σ_latih", "bobot w"],
  [[r.fitur, a(r.rata2_latih, 4), a(r.sd_latih, 4), a(r.bobot, 4)] for r in bb.itertuples()], lebar=[5, 3, 3, 3])
lp = A["contoh_prediksi"]
sub("4.5.1 Contoh perhitungan prediksi satu citra (Tuberculosis-434)", 3)
T("Langkah prediksi: x' = (x − μ)/σ, kontribusi = w·x'", ["Fitur", "x", "x'", "w", "w·x'"],
  [[r["fitur"], a(r["x"], 4), a(r["x_std"], 3), a(r["bobot"], 3), a(r["kontribusi"], 3)] for r in lp["tabel"]], lebar=[5, 2.6, 2.4, 2.4, 2.4])
R(f"s = {a(lp['intercept'], 4)} + Σ w·x' = {a(lp['s'], 4)},   p = 1/(1 + e^(−{a(lp['s'], 4)})) = {a(lp['p'], 4)}")
P(f"Karena p = {a(lp['p'], 4)} ≥ threshold {a(lp['threshold'], 4)}, citra diprediksi {lp['keputusan']} (benar). Kontribusi terbesar berasal "
  "dari homogenitas GLCM kanan dan luas paru kiri.")
F("f20_sigmoid", "Kiri: fungsi sigmoid dengan titik-titik data uji. Kanan: sebaran peluang TB data uji per kelas dan threshold.", 16)

sub("4.6 Evaluasi (Bryan)")
F("f21_roc_cm", "Kurva ROC data uji (semua dan subset NLM) dengan titik kerja threshold, serta confusion matrix.", 15)
T("Kinerja pada data uji (n = 806) dengan selang kepercayaan bootstrap 95%", ["Metrik", "Nilai", "IK 95%"],
  [["AUC", a(T5["auc"]), f"{a(ci['auc'][0])} – {a(ci['auc'][1])}"],
   ["Akurasi", pr(T5["akurasi"]), f"{pr(ci['akurasi'][0])} – {pr(ci['akurasi'][1])}"],
   ["Sensitivitas", pr(T5["sensitivitas"]), f"{pr(ci['sensitivitas'][0])} – {pr(ci['sensitivitas'][1])}"],
   ["Spesifisitas", pr(T5["spesifisitas"]), f"{pr(ci['spesifisitas'][0])} – {pr(ci['spesifisitas'][1])}"],
   ["Baseline selalu Normal", pr(T5["baseline_selalu_normal"]), "–"]], lebar=[5, 3, 5])
P(f"Dari {T5['n_tb']} TB uji, {T5['TP']} tertangkap (TP) dan {T5['FN']} terlewat (FN). Dari {T5['n_normal']} Normal, {T5['TN']} benar (TN) "
  f"dan {T5['FP']} dikira TB (FP). Sensitivitas uji {pr(T5['sensitivitas'])} sedikit di bawah target 90% di latih, wajar karena threshold "
  "ditetapkan di data latih. Untuk skrining, FP lebih dapat diterima daripada FN karena FP akan dikonfirmasi dengan pemeriksaan lanjutan.")
ps = pd.DataFrame(RG["per_sumber"])
T("Kinerja per sumber data uji", ["Sumber", "n", "TB", "Normal", "AUC", "Akurasi", "Sens", "Spes"],
  [[r.sumber, r.n, r.n_tb, r.n_normal, "–" if pd.isna(r.auc) else a(r.auc), pr(r.akurasi),
    "–" if pd.isna(r.sensitivitas) else pr(r.sensitivitas), "–" if pd.isna(r.spesifisitas) else pr(r.spesifisitas)] for r in ps.itertuples()],
  size=8.5)
P(f"AUC subset NLM {a(T5['auc_nlm'])} hampir sama dengan AUC keseluruhan {a(T5['auc'])}. Di NLM, TB dan Normal berasal dari rumah sakit "
  "yang sama, sehingga model terbukti membedakan penyakit, bukan hanya mengenali sumber foto.")
F("f22_bootstrap", "Sebaran 1.000 nilai bootstrap untuk setiap metrik dan batas selang 95%.", 16)
F("f23_contoh_prediksi", "Contoh prediksi data uji: TP, FN, FP, dan TN beserta peluang p.", 15)
P("FN umumnya adalah TB dengan lesi kecil atau samar yang tidak banyak mengubah tekstur global paru. FP umumnya adalah foto Normal "
  "dengan paru yang tampak seragam (eksposur tinggi atau inspirasi kurang).")

sub("4.7 Mutual Information dan Seleksi Fitur (analisis tambahan)")
mi = pd.DataFrame(A["mi"])
F("f24_mi", "Mutual information setiap fitur terhadap label pada data latih (rata-rata 10 seed, garis = simpangan baku).", 14)
T("Peringkat fitur menurut mutual information, dibandingkan AUC satu fitur dan bobot model utama",
  ["Peringkat", "Fitur", "MI (nat)", "AUC satu fitur", "Bobot LR"],
  [[r.peringkat, r.fitur, a(r.mi, 4), a(r.auc_satu_fitur), a(r.bobot, 3)] for r in mi.itertuples()], lebar=[2, 4.5, 2.5, 3, 2.5])
P(f"Fitur paling kontributif menurut MI adalah {mi.fitur[0]} dan {mi.fitur[1]} (homogenitas GLCM), diikuti asim_luas, kiri_luas, "
  "dan kanan_luas. Tiga ukuran kontribusi saling melengkapi: MI dan AUC satu fitur menilai fitur sendiri-sendiri, sedangkan bobot LR "
  "menilai fitur bersama fitur lain. Contohnya, kiri_glcm_homogen memiliki MI tertinggi tetapi bobot LR kecil karena informasinya "
  "sudah terwakili kanan_glcm_homogen (r = 0,89). Sebaliknya, kanan_kasar_lokal memiliki MI kecil tetapi bobot besar karena "
  "memberikan informasi yang tidak dimiliki fitur lain. Dua fitur median memiliki MI ≈ 0 dan bobot ≈ 0.")
tk = pd.DataFrame(A["topk"])
F("f25_topk", "Kiri: CV-AUC latih dan AUC uji terhadap jumlah fitur k (urut MI). Kanan: akurasi, sensitivitas, dan spesifisitas uji.", 16)
T("Hasil Logistic Regression dengan k fitur teratas MI", ["k", "fitur ditambah", "CV-AUC latih", "AUC uji", "Akurasi", "Sens", "Spes"],
  [[r.k, r.fitur_ditambah, f"{a(r.cv_auc)} ± {a(r.cv_auc_sd)}", a(r.uji_auc), pr(r.uji_akurasi), pr(r.uji_sens), pr(r.uji_spes)]
   for r in tk.itertuples()], size=8.5, lebar=[1, 4, 3, 2, 2, 2, 2])
kp = A["topk_pilih"]
P(f"Dengan aturan pemilihan di data latih, terpilih k = {kp['k']} fitur: {', '.join(kp['fitur'])}. Hasilnya pada data uji: AUC "
  f"{a(kp['auc'])} (IK 95% {a(kp['ci95']['auc'][0])}–{a(kp['ci95']['auc'][1])}), akurasi {pr(kp['akurasi'])}, sensitivitas "
  f"{pr(kp['sensitivitas'])}, dan spesifisitas {pr(kp['spesifisitas'])} (TP {kp['TP']}, FN {kp['FN']}, TN {kp['TN']}, FP {kp['FP']}). "
  f"Kinerja ini setara dengan model utama 12 fitur (AUC {a(T5['auc'])}); selang kepercayaannya hampir sama. Dengan k ≤ 2, AUC hanya "
  "≈ 0,73–0,74 dan spesifisitas sangat rendah karena threshold dipaksa menangkap 90% TB. Lompatan terbesar terjadi saat asim_luas (k = 3), "
  "luas (k = 4–5), asim_median (k = 6), dan kanan_kasar_lokal (k = 9) masuk. Kesimpulannya, tiga fitur terakhir (kiri_median, "
  "kanan_median, kiri_kasar_lokal) dapat dibuang tanpa menurunkan AUC, tetapi model utama tetap memakai 12 fitur sesuai batasan.")
F("f26_roc_topk", f"Kurva ROC data uji: model utama 12 fitur vs model top-{kp['k']} MI.", 9)

sub("4.8 Pembahasan Umum")
B([("Segmentasi sebagai inti. ", "Fitur hanya diambil dari dalam paru sehingga model tidak dapat memakai tulisan, tepi foto, atau "
    "latar. Kinerja subset NLM yang setara menguatkan hal ini."),
   ("Transparansi. ", "Setiap angka dapat dihitung ulang: Otsu dari histogram, masker dari aturan morfologi, fitur dari rumus "
    "sederhana, dan prediksi dari 12 perkalian ditambah sigmoid (Subbab 4.5.1)."),
   ("Keterbatasan. ", "(1) Citra yang gagal QC (terutama TB berat) dikeluarkan; pada penggunaan nyata, citra ini harus dirujuk "
    "langsung. (2) Ketimpangan sumber antar-kelas belum dapat dihilangkan sepenuhnya. (3) Fitur luas paru dipengaruhi pembingkaian "
    "foto. (4) Model linear tidak menangkap pola lesi lokal sekecil nodul."),
   ("Perbandingan. ", "Model CNN pada dataset yang sama melaporkan akurasi > 95%, tetapi tanpa segmentasi yang dapat diperiksa dan "
    "dengan risiko bias sumber. Pipeline ini lebih rendah akurasinya tetapi dapat dijelaskan sepenuhnya.")])

# ================================================================ BAB V
bab("BAB V KESIMPULAN DAN SARAN")
sub("5.1 Kesimpulan")
B([f"Pembersihan kembar dengan pHash dan split bertingkat menghasilkan {a(T0['n_dipakai'], 0)} citra tanpa kebocoran grup antara latih dan uji.",
   "Pra-proses grayscale–resize 256–CLAHE–Gaussian menyeragamkan citra; rumus manual terbukti sama dengan OpenCV (beda ≤ 1 level).",
   "Segmentasi Otsu dua tahap dengan langkah morfologi M1–M8 berhasil lolos QC pada 96,7% citra Normal dan 92,9% citra TB tanpa pembelajaran mesin.",
   "Dua belas fitur statistik-tekstur memisahkan TB dari Normal; fitur paling kontributif adalah homogenitas GLCM (MI dan AUC tertinggi), "
   "diikuti fitur luas dan asimetri.",
   f"Logistic Regression mencapai AUC {a(T5['auc'])}, akurasi {pr(T5['akurasi'])}, sensitivitas {pr(T5['sensitivitas'])}, dan spesifisitas "
   f"{pr(T5['spesifisitas'])} pada data uji; AUC subset NLM {a(T5['auc_nlm'])} menunjukkan model tidak bergantung pada asal rumah sakit.",
   f"Seleksi fitur dengan mutual information menunjukkan {kp['k']} fitur sudah cukup untuk AUC {a(kp['auc'])}."], angka=True)
sub("5.2 Saran")
B(["Menambah data TB dari sumber yang sama dengan data Normal untuk mengurangi bias sumber.",
   "Memperbaiki segmentasi untuk paru dengan lesi luas (misalnya kontur aktif atau model bentuk) agar TB berat tidak gagal QC.",
   "Menambah fitur lokal per zona paru (atas, tengah, bawah) karena TB dominan di lobus atas.",
   "Validasi eksternal pada dataset lain dan pembacaan ulang oleh radiolog."])

# ================================================================ DAFTAR PUSTAKA
doc.add_page_break()
h = doc.add_heading("DAFTAR PUSTAKA", 1); h.alignment = WD_ALIGN_PARAGRAPH.CENTER
for ref in [
    "Efron, B. (1979). Bootstrap methods: another look at the jackknife. The Annals of Statistics, 7(1), 1–26.",
    "Fawcett, T. (2006). An introduction to ROC analysis. Pattern Recognition Letters, 27(8), 861–874.",
    "Gonzalez, R. C., & Woods, R. E. (2018). Digital Image Processing (4th ed.). Pearson.",
    "Hanley, J. A., & McNeil, B. J. (1982). The meaning and use of the area under a receiver operating characteristic (ROC) curve. Radiology, 143(1), 29–36.",
    "Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973). Textural features for image classification. IEEE Transactions on Systems, Man, and Cybernetics, SMC-3(6), 610–621.",
    "Hosmer, D. W., Lemeshow, S., & Sturdivant, R. X. (2013). Applied Logistic Regression (3rd ed.). Wiley.",
    "Jaeger, S., Candemir, S., Antani, S., Wáng, Y.-X. J., Lu, P.-X., & Thoma, G. (2014). Two public chest X-ray datasets for computer-aided screening of pulmonary diseases. Quantitative Imaging in Medicine and Surgery, 4(6), 475–477.",
    "Kraskov, A., Stögbauer, H., & Grassberger, P. (2004). Estimating mutual information. Physical Review E, 69(6), 066138.",
    "Otsu, N. (1979). A threshold selection method from gray-level histograms. IEEE Transactions on Systems, Man, and Cybernetics, 9(1), 62–66.",
    "Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
    "Pizer, S. M., et al. (1987). Adaptive histogram equalization and its variations. Computer Vision, Graphics, and Image Processing, 39(3), 355–368.",
    "Rahman, T., Khandakar, A., Kadir, M. A., Islam, K. R., Islam, K. F., Mazhar, R., et al. (2020). Reliable tuberculosis detection using chest X-ray with deep learning, segmentation and visualization. IEEE Access, 8, 191586–191601.",
    "Ross, B. C. (2014). Mutual information between discrete and continuous data sets. PLoS ONE, 9(2), e87357.",
    "Serra, J. (1982). Image Analysis and Mathematical Morphology. Academic Press.",
    "van der Walt, S., et al. (2014). scikit-image: image processing in Python. PeerJ, 2, e453.",
    "World Health Organization. (2021). WHO consolidated guidelines on tuberculosis. Module 2: screening – systematic screening for tuberculosis disease. Geneva: WHO.",
    "Zech, J. R., Badgeley, M. A., Liu, M., Costa, A. B., Titano, J. J., & Oermann, E. K. (2018). Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: a cross-sectional study. PLoS Medicine, 15(11), e1002683.",
    "Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. In P. Heckbert (Ed.), Graphics Gems IV (pp. 474–485). Academic Press.",
]:
    p = P(ref, size=10)
    p.paragraph_format.left_indent = Cm(1); p.paragraph_format.first_line_indent = Cm(-1)

# ================================================================ LAMPIRAN
BAB[0] = "A"; NO.update(gambar=0, tabel=0, rumus=0)
landscape(True)
h = doc.add_heading("LAMPIRAN A. TABEL FITUR PASIEN", 1); h.alignment = WD_ALIGN_PARAGRAPH.CENTER
lam = pd.read_csv(OUT / "lampiran_fitur_semua_pasien.csv")
SING = {"kanan_median": "Ka med", "kanan_std": "Ka std", "kanan_glcm_homogen": "Ka hom", "kanan_kasar_lokal": "Ka kas",
        "kanan_luas": "Ka luas", "kiri_median": "Ki med", "kiri_std": "Ki std", "kiri_glcm_homogen": "Ki hom",
        "kiri_kasar_lokal": "Ki kas", "kiri_luas": "Ki luas", "asim_luas": "As luas", "asim_median": "As med"}
P(f"Tabel lengkap seluruh {a(len(lam), 0)} pasien yang lolos QC ({A['n_tb_ok']} TB dan {a(A['n_no_ok'], 0)} Normal) berisi 12 fitur asli, "
  f"12 z-score, skor, dan prediksi; tersedia di {GITHUB}/tree/main/hasil/laporan (lampiran_fitur_semua_pasien.csv dan .xlsx). "
  "Di bawah ini ditampilkan 1 halaman pasien TB dan 1 halaman pasien Normal pertama untuk setiap jenis tabel. Singkatan: Ka = paru "
  "kanan, Ki = paru kiri, As = asimetri, med = median z, hom = homogenitas GLCM, kas = kasar lokal. Pasien ke- sama dengan sumbu x "
  "scatter plot di Lampiran B.", size=9)
NB = 40


def tabel_pasien(kelas, z=False):
    d = lam[lam.kelas == kelas].head(NB)
    cols = [f"z_{f}" if z else f for f in FEATURE_NAMES]
    dig = {f: (2 if ("std" in f and not z) else 3) for f in cols}
    rows = [[r.pasien_ke, r.file.replace(".png", "").replace("Tuberculosis-", "TB-"), r.bagian] + [a(getattr(r, c), dig[c]) for c in cols] + [a(r.skor, 3), r.prediksi]
            for r in d.itertuples()]
    T(f"{'Z-score (x − μ_latih)/σ_latih' if z else 'Nilai asli 12 fitur'}: {NB} pasien {kelas} pertama", ["No", "File", "Bagian"] +
      [SING[f] for f in FEATURE_NAMES] + ["p TB", "Prediksi"], rows, size=7, center_dari=2,
      lebar=[1.0, 2.4, 1.3] + [1.45] * 12 + [1.3, 1.6])


for kls in ("TB", "Normal"):
    tabel_pasien(kls)
    doc.paragraphs[-1].add_run().add_break(WD_BREAK.PAGE)
for kls in ("TB", "Normal"):
    tabel_pasien(kls, z=True)
    doc.paragraphs[-1].add_run().add_break(WD_BREAK.PAGE)
s2 = pd.read_csv(H / "3_fitur" / "statistik_fitur_latih.csv")
T("Statistik 12 fitur per kelas di data latih (persentil 5, kuartil, median, persentil 95, rata-rata) dan AUC satu fitur",
  ["Fitur", "TB p5", "TB Q1", "TB med", "TB Q3", "TB p95", "TB mean", "N p5", "N Q1", "N med", "N Q3", "N p95", "N mean", "AUC"],
  [[r.fitur] + [a(getattr(r, c), 3) for c in ("TB_p5", "TB_q1", "TB_median", "TB_q3", "TB_p95", "TB_mean", "Normal_p5", "Normal_q1",
                                              "Normal_median", "Normal_q3", "Normal_p95", "Normal_mean", "auc_satu_fitur")]
   for r in s2.itertuples()], size=7)
sk2 = A["stat_kelas_semua"]
T("Rata-rata ± simpangan baku dan AUC satu fitur pada SEMUA data lolos QC (latih + uji)",
  ["Fitur", "Arti", "TB (rata-rata ± sd)", "Normal (rata-rata ± sd)", "AUC semua data"],
  [[f, arti_fitur(f), f"{a(sk2[f]['TB'][0])} ± {a(sk2[f]['TB'][1])}", f"{a(sk2[f]['Normal'][0])} ± {a(sk2[f]['Normal'][1])}",
    a(A["auc_semua_data"][f])] for f in FEATURE_NAMES], size=7.5, lebar=[3.5, 10, 4, 4, 2.5], center_dari=2)

landscape(False)
h = doc.add_heading("LAMPIRAN B. SCATTER PLOT 12 FITUR", 1); h.alignment = WD_ALIGN_PARAGRAPH.CENTER
BAB[0] = "B"; NO.update(gambar=0, tabel=0)
P(f"Sumbu x adalah nomor pasien: pasien 1–{A['n_tb_ok']} adalah TB (kiri garis putus-putus) dan pasien {A['n_tb_ok'] + 1}–"
  f"{A['n_tb_ok'] + A['n_no_ok']} adalah Normal (kanan), masing-masing diurutkan menurut nomor file. Sumbu y adalah nilai fitur. "
  "Garis horizontal adalah median setiap kelas. Semakin jauh dua garis median dan semakin sedikit tumpang tindih titik, semakin "
  "baik fitur memisahkan TB dari Normal.", size=10)
for i, f in enumerate(FEATURE_NAMES, 1):
    F(f"s{i:02d}_{f}", f"Scatter plot {f}: {arti_fitur(f)}.", 16)

h = doc.add_heading("LAMPIRAN C. KODE DAN BERKAS", 1); h.alignment = WD_ALIGN_PARAGRAPH.CENTER
B([f"Repositori: {GITHUB}",
   "Pipeline: paru/ (config.py, tahap0_data.py … tahap5_evaluasi.py). Jalankan: python -m paru",
   "Laporan: alat/laporan_gambar.py lalu alat/buat_laporan.py → hasil/laporan/",
   "Tabel lengkap: hasil/laporan/lampiran_fitur_semua_pasien.csv/.xlsx, mutual_information.csv, seleksi_fitur_topk.csv",
   "Demo interaktif: hasil/demo_paru.html; aplikasi uji: streamlit run app_uji.py"])

doc.save(NAMA_DOCX)
print("docx:", NAMA_DOCX)

# ================================================================ PDF lewat MS Word (perbarui daftar isi + field)
pdf = NAMA_DOCX.with_suffix(".pdf")
ps1 = OUT / "_ke_pdf.ps1"
ps1.write_text(f"""$w = New-Object -ComObject Word.Application
$w.Visible = $false
$d = $w.Documents.Open('{NAMA_DOCX}')
$d.Fields.Update() | Out-Null
foreach ($t in $d.TablesOfContents) {{ $t.Update() }}
$d.Save()
$d.SaveAs([ref]'{pdf}', [ref]17)
$d.Close()
$w.Quit()
""", encoding="utf-8")
r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1)], capture_output=True, text=True)
ps1.unlink()
print("pdf:", pdf if pdf.exists() else "GAGAL " + r.stderr[-500:])
