"""Tab Pipeline, tahap 5–9 (Ridlo): setiap tahap dirinci menjadi langkah yang SAMA dengan tab Ridlo.

Tab Pipeline meringkas segmentasi menjadi 5 tahap, sedangkan tab Ridlo, animasi, dan buku hitung memakai 12 langkah
(Otsu 1, M1, M2, Otsu 2, M3, M4, M5a, M5b, M5c, M6, M7, M8). Isinya sama, hanya pengelompokannya yang beda:

  tahap 5  Otsu 1 → batas toraks          = Otsu 1 + M1 + M2      (segmentasi() langkah 1)
  tahap 6  Otsu 2 → piksel gelap          = Otsu 2 + M3           (segmentasi() langkah 2)
  tahap 7  Kupas tepi + buang udara luar  = M4 + M5a + M5b + M5c  (segmentasi() langkah 3a dan 3b)
  tahap 8  Closing + 2 terbesar           = M6 + M7               (segmentasi() langkah 4)
  tahap 9  Isi lubang → masker paru       = M8                    (segmentasi() langkah 5 + QC)

Modul ini hanya MENAMBAH rincian di bawah tahap 5–9 (demo HTML dan aplikasi): untuk setiap langkah ada gambar
SEBELUM, SESUDAH, dan PERUBAHAN, angka rontgen ini, aturan, serta hitungan di titik yang diklik.
Tidak mengubah pipeline: masker perantara dihitung ulang oleh animasi_masking.jejak() (fungsi dan parameter sama,
dicek sama dengan keluaran segmentasi()).
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

import animasi_masking as AM
from materi import KENAPA_TAHAP
from paru import config as C
from paru.tahap2_segmentasi import _label, _lingkaran
from rincian_ridlo import a, otsu_kelas

PETA = {5: ["Otsu 1", "M1", "M2"], 6: ["Otsu 2", "M3"], 7: ["M4", "M5a", "M5b", "M5c"], 8: ["M6", "M7"], 9: ["M8"]}
NAMA_TAHAP = {5: "Otsu 1 → batas toraks", 6: "Otsu 2 → piksel gelap", 7: "Kupas tepi + buang udara luar",
              8: "Closing + 2 terbesar", 9: "Isi lubang → masker paru"}
KODE_PY = {5: "langkah 1 (batas_toraks)", 6: "langkah 2", 7: "langkah 3a (kupas_tepi) dan 3b", 8: "langkah 4", 9: "langkah 5 + QC"}

# kode -> (judul, label SEBELUM, label SESUDAH, jenis)   jenis: abu (0–255 → 0–255), abu-biner (0–255 → 0/1), biner (0/1 → 0/1)
LANGKAH = {
    "Otsu 1": ("Otsu 1 · pilih t₁ dari histogram SELURUH citra", "citra halus I (0–255, banyak nilai)",
               "setiap piksel diganti rata-rata kelasnya μ₀ / μ₁ (tinggal 2 nilai)", "abu"),
    "M1": ("M1 · masker tubuh m₁ = [I > t₁]", "citra halus I", "m₁: 1 = tubuh, 0 = latar + bagian gelap", "abu-biner"),
    "M2": ("M2 · kotak toraks K + garis tengah", "m₁ (masker tubuh)", "kotak K: 1 = di dalam kotak dada", "biner"),
    "Otsu 2": ("Otsu 2 · pilih t₂ dari histogram DI DALAM kotak K", "citra halus I di dalam K",
               "di dalam K: piksel diganti μ₀ / μ₁ Otsu 2; di luar K tidak dihitung (hitam)", "abu"),
    "M3": ("M3 · masker gelap G = [I ≤ t₂] ∧ K", "citra halus I", "G: 1 = gelap di dalam kotak", "abu-biner"),
    "M4": ("M4 · kupas tepi → D", "G (masker gelap)", "D = G tanpa gelap yang tersambung lurus ke tepi kotak", "biner"),
    "M5a": ("M5a · erosi cakram r = 3 → E", "D", "E = D ⊖ cakram r3 (jembatan tipis putus)", "biner"),
    "M5b": ("M5b · aturan kontak tepi: buang udara luar", "E (semua potongan)", "hanya potongan kandidat paru", "biner"),
    "M5c": ("M5c · kembalikan bentuk → A", "kandidat (masih tererosi)", "A = (kandidat ⊕ cakram r3) ∧ D", "biner"),
    "M6": ("M6 · closing r = 6 → S", "A", "S = ((A ⊕ B₆) ⊖ B₆) ∧ K", "biner"),
    "M7": ("M7 · pilih 1 potongan terbesar per sisi garis tengah", "S (semua potongan)", "2 potongan: paru kanan + kiri pasien", "biner"),
    "M8": ("M8 · isi lubang + QC → masker paru", "2 potongan terpilih", "masker paru akhir (lubang terisi)", "biner"),
}
SUB = {k: f"{no}{'abcd'[i]}" if len(ks) > 1 else str(no) for no, ks in PETA.items() for i, k in enumerate(ks)}

ATURAN = {
    "Otsu 1": ["Hitung histogram n(i) semua piksel I.", "Coba setiap t = 0 … 255: kelas 0 = I ≤ t, kelas 1 = I > t.",
               "σ²_B(t) = w₀·w₁·(μ₀ − μ₁)²; t₁ = t dengan σ²_B terbesar.",
               "Gambar SESUDAH: setiap piksel diganti rata-rata kelasnya. Varians gambar ini = σ²_B, jadi Otsu memilih t yang membuat gambar 2 nilai ini paling beragam (paling mirip aslinya)."],
    "M1": ["Setiap piksel: I > t₁ → 1 (tubuh), selainnya 0.", "Paru yang gelap ikut 0; tidak masalah karena M2 hanya butuh proporsi tubuh per kolom/baris."],
    "M2": [f"P_x(x) = proporsi piksel tubuh di kolom x; P_y(y) sama untuk baris.",
           f"x₀/x₁ = kolom pertama/terakhir dengan P_x > τ = {a(C.PROFILE_THRESHOLD, 2)}; y₀/y₁ dari P_y. K = semua piksel di dalam kotak itu.",
           f"Garis tengah = kolom paling terang (rata-rata I, dihaluskan 9 kolom) di {int(C.MIDLINE_SEARCH[0] * 100)}–{int(C.MIDLINE_SEARCH[1] * 100)}% lebar kotak.",
           "PERUBAHAN: pink = tubuh di luar kotak (tidak dipakai lagi), biru = bukan tubuh tetapi di dalam kotak (paru gelap ikut masuk)."],
    "Otsu 2": ["Rumus sama dengan Otsu 1.", "Data masuk hanya piksel I di dalam K, jadi latar tidak menarik ambang.",
               "Gambar SESUDAH di dalam K: piksel diganti μ₀ / μ₁ Otsu 2."],
    "M3": [f"Piksel di dalam K dengan I ≤ t₂ → 1; di luar K → 0.", "G masih berisi udara luar, ketiak, trakea; M4–M7 membersihkannya."],
    "M4": [f"Bingkai {C.KUPAS_BINGKAI} px paling luar kotak dianggap gelap.",
           "Dari tepi kiri, kanan, atas, bawah kotak berjalan lurus ke dalam; selama gelap → 'luar'; berhenti di piksel terang pertama.",
           "Kiri/kanan: tanpa batas panjang.",
           f"Atas/bawah: bila lintasan gelap > {int(C.KUPAS_MAKS_ATAS_BAWAH * 100)}% tinggi kotak, kolom itu TIDAK dikupas sama sekali (dianggap puncak/dasar paru yang menyentuh tepi foto).",
           "D = G − luar. PERUBAHAN: pink = dikupas."],
    "M5a": [f"Erosi dengan cakram radius {C.ERODE_RADIUS} (33 piksel): E = 1 hanya bila SEMUA piksel D di dalam cakram bernilai 1.",
            "Di luar citra dianggap 1 (aturan OpenCV untuk erosi).", f"Jembatan ≤ {2 * C.ERODE_RADIUS} px putus; tepi setiap potongan terkikis {C.ERODE_RADIUS} px."],
    "M5b": ["Beri nomor setiap potongan E (8 tetangga).", "Cincin T = 2 px paling luar kotak K.",
            f"kontak = banyak piksel potongan di T; batas = {a(C.AIR_CONTACT_RATIO, 1)} × √luas.",
            "Luas < 20 px → bintik, dibuang. kontak > batas → udara luar, dibuang. Selainnya → kandidat paru."],
    "M5c": [f"Dilasi kandidat dengan cakram yang sama (r = {C.ERODE_RADIUS}): 1 bila ADA piksel kandidat di dalam cakram.",
            "Lalu ∧ D: tidak boleh melebar keluar dari D.", "PERUBAHAN: biru = bentuk yang dikembalikan."],
    "M6": [f"Dilasi A dengan cakram r = {C.CLOSE_RADIUS} (121 piksel): celah ≤ ~{2 * C.CLOSE_RADIUS} px tertutup.",
           "Erosi dengan cakram yang sama: tepi luar kembali, celah yang sudah tertutup tetap tertutup.", "∧ K. PERUBAHAN: biru = ditambah closing."],
    "M7": [f"Beri nomor potongan S. Syarat: luas ≥ {int(C.MIN_LUNG_FRACTION * 100)}% citra dan pusat y di {int(C.LUNG_Y_RANGE[0] * 100)}–{int(C.LUNG_Y_RANGE[1] * 100)}% tinggi.",
           "Sisi: pusat x < garis tengah → paru KANAN pasien (kiri gambar), selainnya KIRI pasien.",
           "Dari yang lolos, ambil 1 yang paling luas di setiap sisi. PERUBAHAN: pink = potongan dibuang."],
    "M8": ["Setiap paru: daerah 0 yang terkurung penuh (tidak tersambung ke tepi citra) = lubang → 1.",
           f"QC: tepat 2 paru dan luas {int(C.LUNG_AREA_RANGE[0] * 100)}–{int(C.LUNG_AREA_RANGE[1] * 100)}% citra.",
           "PERUBAHAN: biru = lubang yang diisi."],
}


# ================================================================ hitung
def _komponen(mask: np.ndarray):
    lab, n = _label(mask)
    if n == 0:
        return lab, n, np.zeros(1), np.zeros(1), np.zeros(1)
    idx = np.arange(1, n + 1)
    luas = np.bincount(lab.ravel(), minlength=n + 1).astype(float)
    cy = np.asarray(ndi.mean(np.indices(mask.shape)[0], lab, idx))
    cx = np.asarray(ndi.mean(np.indices(mask.shape)[1], lab, idx))
    return lab, n, luas, np.r_[0, cy], np.r_[0, cx]


def hitung(pre: dict, seg: dict) -> dict:
    """Semua masker perantara + angka setiap langkah (dicek sama dengan pipeline)."""
    J = AM.jejak(pre, seg)
    I, K = J["I"], J["K"]
    H, W = I.shape
    o1, o2 = J["o1"], J["o2"]
    k1, k2 = otsu_kelas(o1["hist"], o1["t"]), otsu_kelas(o2["hist"], o2["t"])
    mu1 = np.where(I <= o1["t"], k1["mu0"], k1["mu1"])
    mu2 = np.where(K, np.where(I <= o2["t"], k2["mu0"], k2["mu1"]), 0.0)
    assert abs(mu1.mean() - k1["muT"]) < 1e-6 and abs(mu1.var() - k1["vB"]) < 1e-6 * k1["vB"]
    assert abs(mu2[K].mean() - k2["muT"]) < 1e-6 and abs(mu2[K].var() - k2["vB"]) < 1e-6 * max(1, k2["vB"])
    se3, se6 = _lingkaran(C.ERODE_RADIUS), _lingkaran(C.CLOSE_RADIUS)
    dil6 = cv2.dilate(J["A"].astype(np.uint8), se6) > 0
    S_ = (cv2.erode(dil6.astype(np.uint8), se6) > 0) & K
    assert np.array_equal(S_, J["S"]), "closing tidak sama dengan pipeline"
    labE, nE, luasE, _, _ = _komponen(J["E"])
    kontakE = np.bincount(labE[J["T"]], minlength=nE + 1) if nE else np.zeros(1)
    labS, nS, luasS, cyS, cxS = _komponen(J["S"])
    return {**J, "k1": k1, "k2": k2, "mu1": mu1, "mu2": mu2, "se3": se3, "se6": se6, "dil6": dil6,
            "labE": labE, "nE": nE, "luasE": luasE, "kontakE": kontakE, "labS": labS, "nS": nS, "luasS": luasS, "cyS": cyS, "cxS": cxS,
            "H": H, "W": W, "toraks_cari": seg["toraks"]["cari"],
            "profil_kolom": seg["toraks"]["profil_kolom"], "profil_baris": seg["toraks"]["profil_baris"]}


def pasangan(R: dict, kode: str) -> tuple[np.ndarray, np.ndarray]:
    """(SEBELUM, SESUDAH) untuk satu langkah."""
    return {"Otsu 1": (R["I"], R["mu1"]), "M1": (R["I"], R["tubuh"]), "M2": (R["tubuh"], R["K"]),
            "Otsu 2": (np.where(R["K"], R["I"], 0), R["mu2"]), "M3": (R["I"], R["G"]), "M4": (R["G"], R["D"]),
            "M5a": (R["D"], R["E"]), "M5b": (R["E"], R["E_kand"]), "M5c": (R["E_kand"], R["A"]), "M6": (R["A"], R["S"]),
            "M7": (R["S"], R["dua"]), "M8": (R["dua"], R["paru"])}[kode]


def _otsu_teks(k: dict, nama: str, sim: str, data: str) -> str:
    return (f"{nama}: data = {data}, N = {a(k['N'])} piksel\n"
            f"  t{sim} = {k['t']}  (dari 256 calon t, σ²_B terbesar)\n"
            f"  kelas 0 (I ≤ {k['t']}): n₀ = {a(k['n0'])}, μ₀ = {a(k['mu0'], 2)}, σ₀² = {a(k['v0'], 2)}\n"
            f"  kelas 1 (I > {k['t']}): n₁ = {a(k['n1'])}, μ₁ = {a(k['mu1'], 2)}, σ₁² = {a(k['v1'], 2)}\n"
            f"  total: μ_T = {a(k['muT'], 2)}, σ_T² = {a(k['vT'], 2)}\n"
            f"  σ²_W = w₀σ₀² + w₁σ₁² = {a(k['w0'], 4)}·{a(k['v0'], 2)} + {a(k['w1'], 4)}·{a(k['v1'], 2)} = {a(k['vW'], 2)}\n"
            f"  σ²_B = w₀w₁(μ₀ − μ₁)² = {a(k['w0'], 4)}·{a(k['w1'], 4)}·({a(k['mu0'], 2)} − {a(k['mu1'], 2)})² = {a(k['vB'], 2)}\n"
            f"  cek σ²_W + σ²_B = {a(k['vW'] + k['vB'], 2)} = σ_T² ✓\n\n"
            f"SEBELUM → SESUDAH (setiap piksel diganti μ kelasnya)\n"
            f"  rata-rata: {a(k['muT'], 2)} → w₀μ₀ + w₁μ₁ = {a(k['w0'] * k['mu0'] + k['w1'] * k['mu1'], 2)}  (TETAP sama)\n"
            f"  varians  : σ_T² = {a(k['vT'], 2)} → σ²_B = {a(k['vB'], 2)}  ({a(100 * k['vB'] / k['vT'], 1)}% keragaman tersimpan;"
            f" yang hilang = σ²_W = {a(k['vW'], 2)}, keragaman DI DALAM kelas)\n"
            f"  banyak nilai berbeda: {k['nilai']} → 2")


def teks(R: dict, kode: str) -> dict:
    """Angka langkah ini (rontgen ini) + tabel opsional."""
    H, W = R["H"], R["W"]
    x0, x1, y0, y1 = R["kotak"]
    K, mid = R["K"], R["mid"]
    n = lambda m: int(np.asarray(m, bool).sum())  # noqa: E731
    tabel = None
    if kode == "Otsu 1":
        k = {**R["k1"], "t": R["o1"]["t"], "nilai": len(np.unique(R["I"]))}
        h = _otsu_teks(k, "Otsu 1", "₁", f"semua piksel citra halus ({H}×{W})")
    elif kode == "Otsu 2":
        k = {**R["k2"], "t": R["o2"]["t"], "nilai": len(np.unique(R["I"][K]))}
        h = _otsu_teks(k, "Otsu 2", "₂", f"piksel di dalam K ({x1 - x0 + 1}×{y1 - y0 + 1})")
        if R["o1"]["t"] == R["o2"]["t"]:
            h += "\n  t₂ = t₁ karena kotak K = seluruh citra (foto terpotong rapat)."
    elif kode == "M1":
        h = (f"m₁ = [I > {R['o1']['t']}]\n  piksel 1 (tubuh) = {a(n(R['tubuh']))} dari {a(H * W)} = {a(100 * R['tubuh'].mean(), 1)}%  (= n₁ Otsu 1 ✓)\n"
             f"  piksel 0 = {a(H * W - n(R['tubuh']))} (latar + bagian gelap paru)")
        assert n(R["tubuh"]) == R["k1"]["n1"]
    elif kode == "M2":
        lo, hi = R["toraks_cari"]
        h = (f"P_x > τ = {a(C.PROFILE_THRESHOLD, 2)}: kolom x {x0}–{x1};  P_y > τ: baris y {y0}–{y1}\n"
             f"  K = {x1 - x0 + 1} × {y1 - y0 + 1} = {a(n(K))} piksel = {a(100 * K.mean(), 1)}% citra\n"
             f"  tubuh di luar K (dibuang) = {a(n(R['tubuh'] & ~K))} px;  bukan tubuh tetapi di dalam K (ikut) = {a(n(~R['tubuh'] & K))} px\n"
             f"  garis tengah: dicari di kolom x {lo}–{max(hi, lo + 1) - 1} ({int(C.MIDLINE_SEARCH[0] * 100)}–{int(C.MIDLINE_SEARCH[1] * 100)}% lebar kotak) → x = {mid}"
             + ("\n  K = seluruh citra: foto terpotong rapat, jadi kotak tidak membuang apa pun." if n(K) == H * W else ""))
    elif kode == "M3":
        h = (f"G = [I ≤ {R['o2']['t']}] ∧ K\n  piksel 1 = {a(n(R['G']))} = {a(100 * n(R['G']) / n(K), 1)}% piksel kotak  (= n₀ Otsu 2 ✓)\n"
             f"  potongan terpisah (8 tetangga) = {R['n_G']}")
    elif kode == "M4":
        h = (f"L_max atas/bawah = {a(C.KUPAS_MAKS_ATAS_BAWAH, 2)} × tinggi kotak {R['tinggi']} = {a(R['lmax'], 1)} px;  kiri/kanan tanpa batas\n"
             f"  dikupas (luar) = {a(n(R['luar']))} px;  langkah kupas terjauh = {int(R['waktu'].max())} px dari tepi\n"
             f"  D = G − luar = {a(n(R['G']))} − {a(n(R['luar']))} = {a(n(R['D']))} px")
    elif kode == "M5a":
        h = (f"E = D ⊖ cakram r{C.ERODE_RADIUS}: {a(n(R['D']))} → {a(n(R['E']))} px (terkikis {a(n(R['D'] & ~R['E']))} px)\n"
             f"  potongan E = {R['n_E']};  cincin tepi T = {a(n(R['T']))} px")
    elif kode == "M5b":
        h = (f"{R['n_E']} potongan dinilai:\n  udara luar (kontak > √luas) = {R['n_udara']} potongan, {a(n(R['E_udara']))} px → dibuang\n"
             f"  bintik (< 20 px) = {R['n_kecil']} potongan, {a(n(R['E_kecil']))} px → dibuang\n"
             f"  kandidat paru = {R['n_kand']} potongan, {a(n(R['E_kand']))} px"
             + ("\n  T kosong (kotak = seluruh citra): aturan kontak tidak bisa bekerja, hanya M4 yang membuang udara." if n(R["T"]) == 0 else ""))
        urut = np.argsort(-R["luasE"][1:])[:10] + 1 if R["nE"] else []
        rows = []
        for j in urut:
            lu, kt = int(R["luasE"][j]), int(R["kontakE"][j])
            kep = "bintik, dibuang" if lu < 20 else ("UDARA LUAR, dibuang" if kt > C.AIR_CONTACT_RATIO * np.sqrt(lu) else "kandidat paru")
            rows.append([len(rows) + 1, a(lu), a(kt), a(C.AIR_CONTACT_RATIO * np.sqrt(lu), 1), kep])
        tabel = {"judul": "potongan E (terbesar dulu, maks 10)", "kolom": ["no", "luas", "kontak T", "batas √luas", "keputusan"], "baris": rows}
    elif kode == "M5c":
        h = (f"A = (kandidat ⊕ cakram r{C.ERODE_RADIUS}) ∧ D\n  kandidat {a(n(R['E_kand']))} → A {a(n(R['A']))} px (dikembalikan {a(n(R['A'] & ~R['E_kand']))} px)\n"
             f"  dibanding D: {a(n(R['D']))} → {a(n(R['A']))} px, hilang {a(n(R['D'] & ~R['A']))} px (udara luar + bintik)")
    elif kode == "M6":
        h = (f"S = ((A ⊕ B₆) ⊖ B₆) ∧ K\n  A = {a(n(R['A']))} px, {_label(R['A'])[1]} potongan  →  S = {a(n(R['S']))} px, {R['n_S']} potongan\n"
             f"  ditambah closing = {a(n(R['S'] & ~R['A']))} px")
    elif kode == "M7":
        lmin = C.MIN_LUNG_FRACTION * H * W
        rows = []
        for j in (np.argsort(-R["luasS"][1:])[:10] + 1 if R["nS"] else []):
            lu, cy, cx = int(R["luasS"][j]), R["cyS"][j], R["cxS"][j]
            sisi = "kanan" if cx < mid else "kiri"
            pilih = bool(R["dua"][R["labS"] == j].any())
            kep = (f"DIPILIH ({sisi})" if pilih else "dibuang: luas < 3%" if lu < lmin else
                   "dibuang: pusat y di luar 15–85%" if not (C.LUNG_Y_RANGE[0] * H <= cy <= C.LUNG_Y_RANGE[1] * H) else f"dibuang: ada yang lebih besar di sisi {sisi}")
            rows.append([len(rows) + 1, a(lu), a(100 * lu / (H * W), 2), a(cy, 1), a(cx, 1), sisi, kep])
        tabel = {"judul": "potongan S (terbesar dulu, maks 10)", "kolom": ["no", "luas", "% citra", "pusat y", "pusat x", "sisi pasien", "keputusan"], "baris": rows}
        h = (f"syarat luas ≥ {a(lmin)} px; pusat y {a(C.LUNG_Y_RANGE[0] * H, 1)}–{a(C.LUNG_Y_RANGE[1] * H, 1)}; garis tengah x = {mid}\n"
             f"  S = {R['nS']} potongan → dipilih kanan {a(n(R['dua'] & R['kanan']))} px + kiri {a(n(R['dua'] & R['kiri']))} px = {a(n(R['dua']))} px\n"
             f"  dibuang = {R['nS'] - int(R['kanan'].any()) - int(R['kiri'].any())} potongan, {a(n(R['S'] & ~R['dua']))} px")
    else:  # M8
        lub = R["paru"] & ~R["dua"]
        lo_q, hi_q = C.LUNG_AREA_RANGE
        h = (f"lubang diisi: kanan +{a(n(lub & R['kanan']))} px, kiri +{a(n(lub & R['kiri']))} px\n"
             f"  paru = {a(n(R['dua']))} + {a(n(lub))} = {a(n(R['paru']))} px = {a(100 * R['paru'].mean(), 1)}% citra (syarat {int(lo_q * 100)}–{int(hi_q * 100)}%)\n"
             f"  jumlah paru = {int(R['kanan'].any()) + int(R['kiri'].any())} (syarat 2) → QC {'LOLOS' if R['ok'] else 'GAGAL: ' + R['alasan']}")
    kn, dt = KENAPA_TAHAP["ridlo"]["langkah"][kode]
    j, la, lb, jenis = LANGKAH[kode]
    return {"kode": kode, "sub": SUB[kode], "judul": j, "lab_a": la, "lab_b": lb, "jenis": jenis, "kenapa": kn, "data": dt,
            "aturan": ATURAN[kode], "hitung": h, "tabel": tabel}


def _cakram_count(m: np.ndarray, se: np.ndarray, x: int, y: int, luar: int) -> tuple[int, int]:
    """(banyak piksel 1, banyak piksel di cakram) di sekitar (x, y); di luar citra = luar."""
    r = se.shape[0] // 2
    H, W = m.shape
    satu = 0
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if not se[dy + r, dx + r]:
                continue
            yy, xx = y + dy, x + dx
            satu += luar if not (0 <= yy < H and 0 <= xx < W) else int(m[yy, xx])
    return satu, int(se.sum())


def titik(R: dict, kode: str, x: int, y: int) -> str:
    """Hitungan di titik (x, y) untuk langkah ini (sama dengan versi JS di demo)."""
    I, K = R["I"], R["K"]
    v, ik = int(I[y, x]), bool(K[y, x])
    h = f"titik (x={x}, y={y}): I = {v}, {'di dalam' if ik else 'di luar'} kotak K\n"
    if kode in ("Otsu 1", "Otsu 2"):
        k = R["k1"] if kode == "Otsu 1" else R["k2"]
        t = (R["o1"] if kode == "Otsu 1" else R["o2"])["t"]
        if kode == "Otsu 2" and not ik:
            return h + "di luar K → tidak ikut histogram Otsu 2 (hitam di gambar sesudah)"
        c = 0 if v <= t else 1
        return h + f"{v} {'≤' if c == 0 else '>'} {t} → kelas {c} → diganti μ{'₀' if c == 0 else '₁'} = {a(k['mu0' if c == 0 else 'mu1'], 2)} → {int(round(k['mu0' if c == 0 else 'mu1']))}"
    if kode == "M1":
        return h + f"[{v} > {R['o1']['t']}] = {int(v > R['o1']['t'])} → m₁ = {int(R['tubuh'][y, x])}"
    if kode == "M2":
        px, py = float(R["profil_kolom"][x]), float(R["profil_baris"][y])
        tau = C.PROFILE_THRESHOLD
        return h + (f"m₁ = {int(R['tubuh'][y, x])};  P_x({x}) = {a(px, 3)} {'>' if px > tau else '≤'} τ;  P_y({y}) = {a(py, 3)} {'>' if py > tau else '≤'} τ\n"
                    f"x di {R['kotak'][0]}–{R['kotak'][1]} dan y di {R['kotak'][2]}–{R['kotak'][3]}? → K = {int(ik)};  sisi garis tengah: x {'<' if x < R['mid'] else '≥'} {R['mid']}")
    if kode == "M3":
        return h + f"[{v} ≤ {R['o2']['t']}] = {int(v <= R['o2']['t'])} ∧ K = {int(ik)} → G = {int(R['G'][y, x])}"
    if kode == "M4":
        g, w = int(R["G"][y, x]), int(R["waktu"][y, x])
        if not g:
            return h + "G = 0 → bukan gelap, tidak ikut dikupas; D = 0"
        if w:
            return h + f"G = 1 dan lintasan gelap lurus dari tepi kotak sampai sini (langkah ke-{w}) → luar = 1 → D = 0 (dikupas)"
        return h + "G = 1, tetapi dari keempat tepi lintasannya terhalang piksel terang (atau > L_max dari atas/bawah) → luar = 0 → D = 1"
    if kode == "M5a":
        s1, nn = _cakram_count(R["D"], R["se3"], x, y, 1)
        return h + f"D = {int(R['D'][y, x])}; cakram r{C.ERODE_RADIUS} berisi {nn} piksel, yang D = 1: {s1}, yang 0: {nn - s1}\nE = 1 hanya bila semuanya 1 → E = {int(R['E'][y, x])}"
    if kode == "M5b":
        j = int(R["labE"][y, x])
        if not j:
            return h + "E = 0 → bukan bagian potongan mana pun"
        lu, kt = int(R["luasE"][j]), int(R["kontakE"][j])
        b = C.AIR_CONTACT_RATIO * np.sqrt(lu)
        kep = "bintik (< 20 px) → dibuang" if lu < 20 else ("udara luar → dibuang" if kt > b else "kandidat paru → tetap")
        return h + f"potongan yang diklik: luas = {a(lu)}, kontak T = {a(kt)}, batas = {a(C.AIR_CONTACT_RATIO, 1)}·√{a(lu)} = {a(b, 1)}\n{a(kt)} {'>' if kt > b else '≤'} {a(b, 1)} → {kep}"
    if kode == "M5c":
        s1, nn = _cakram_count(R["E_kand"], R["se3"], x, y, 0)
        return h + (f"kandidat di cakram r{C.ERODE_RADIUS}: {s1} dari {nn} → dilasi = {int(s1 > 0)};  D = {int(R['D'][y, x])}\n"
                    f"A = {int(s1 > 0)} ∧ {int(R['D'][y, x])} = {int(R['A'][y, x])}")
    if kode == "M6":
        s1, nn = _cakram_count(R["A"], R["se6"], x, y, 0)
        s2, _ = _cakram_count(R["dil6"], R["se6"], x, y, 1)
        return h + (f"A = {int(R['A'][y, x])};  dilasi: A = 1 di cakram r{C.CLOSE_RADIUS}: {s1} dari {nn} → {int(s1 > 0)}\n"
                    f"erosi: hasil dilasi = 1 di cakram: {s2} dari {nn} → {int(s2 == nn)};  ∧ K = {int(ik)} → S = {int(R['S'][y, x])}")
    if kode == "M7":
        j = int(R["labS"][y, x])
        if not j:
            return h + "S = 0 → bukan potongan"
        lu, cy, cx = int(R["luasS"][j]), R["cyS"][j], R["cxS"][j]
        lmin = C.MIN_LUNG_FRACTION * R["H"] * R["W"]
        ok_y = C.LUNG_Y_RANGE[0] * R["H"] <= cy <= C.LUNG_Y_RANGE[1] * R["H"]
        sisi = "kanan" if cx < R["mid"] else "kiri"
        return h + (f"potongan yang diklik: luas {a(lu)} {'≥' if lu >= lmin else '<'} {a(lmin)};  pusat y = {a(cy, 1)} ({'di' if ok_y else 'di luar'} 15–85%);"
                    f"  pusat x = {a(cx, 1)} {'<' if cx < R['mid'] else '≥'} {R['mid']} → sisi {sisi} pasien\n"
                    f"→ {'DIPILIH (terbesar di sisinya)' if R['dua'][y, x] else 'dibuang'}")
    p, d = bool(R["paru"][y, x]), bool(R["dua"][y, x])
    sisi = "kanan" if R["kanan"][y, x] else "kiri" if R["kiri"][y, x] else ""
    return h + ("lubang terkurung di paru " + sisi + " → diisi 1" if p and not d else
                f"sudah 1 (paru {sisi}) → tetap 1" if p else "0 dan tersambung ke tepi citra (bukan lubang) → tetap 0")


# ================================================================ untuk demo HTML (gambar dibuat JS dari masker yang sudah ada)
def untuk_demo(pre: dict, seg: dict) -> dict:
    R = hitung(pre, seg)
    return {"peta": {str(k): v for k, v in PETA.items()}, "nama": {str(k): v for k, v in NAMA_TAHAP.items()},
            "kode_py": {str(k): v for k, v in KODE_PY.items()},
            "langkah": {k: teks(R, k) for k in LANGKAH},
            "mu": [[round(R["k1"]["mu0"], 4), round(R["k1"]["mu1"], 4)], [round(R["k2"]["mu0"], 4), round(R["k2"]["mu1"], 4)]],
            "cakram3": R["se3"].astype(int).tolist(), "cakram6": R["se6"].astype(int).tolist()}


# ================================================================ untuk aplikasi Streamlit (tab 0, tahap 5–9)
def _rgb(g):
    g = np.asarray(g)
    g = g.astype(np.uint8) * 255 if g.dtype == bool else np.clip(np.round(g), 0, 255).astype(np.uint8)
    return np.dstack([g] * 3)


def gambar_perubahan(sb, ss, jenis: str, I: np.ndarray) -> np.ndarray:
    if jenis == "abu":
        d = np.round(ss).astype(int) - np.round(sb).astype(int)
        im = np.full(d.shape + (3,), 30, np.uint8)
        im[d > 0] = (np.array([232, 64, 127]) * np.clip(d[d > 0] / 40, .25, 1)[:, None]).astype(np.uint8)
        im[d < 0] = (np.array([47, 107, 240]) * np.clip(-d[d < 0] / 40, .25, 1)[:, None]).astype(np.uint8)
        return im
    if jenis == "abu-biner":
        im = _rgb(I).astype(float)
        im[ss] = im[ss] * .5 + np.array([232, 64, 127]) * .5
        return im.astype(np.uint8)
    a_, b_ = sb.astype(bool), ss.astype(bool)
    im = np.full(a_.shape + (3,), 15, np.uint8)
    im[a_ & b_] = (216, 219, 232)
    im[a_ & ~b_] = (232, 64, 127)
    im[~a_ & b_] = (47, 107, 240)
    return im


def _sesudah_rgb(R, kode, ss):
    im = _rgb(ss)
    if kode in ("M7", "M8"):
        im[ss & R["kanan"]] = (80, 80, 235)
        im[ss & R["kiri"]] = (235, 140, 50)
    return im


def tampilkan_st(no: int, pre: dict, seg: dict, X: int, Y: int, klik_img, titik_fn, kotak_fn, legenda) -> None:
    """Rincian tahap `no` (5–9) per langkah M, di bawah tampilan tahap yang sudah ada."""
    import pandas as pd
    import streamlit as st

    R = hitung(pre, seg)
    ks = PETA[no]
    st.markdown(f"#### 🔍 Tahap {no} dirinci menjadi langkah tab Ridlo: {' → '.join(ks)}")
    st.caption(f"Tab Pipeline meringkas segmentasi menjadi 5 tahap (5–9); tab Ridlo, animasi, dan buku hitung memakai 12 langkah. Isinya sama, "
               f"hanya dikelompokkan: tahap {no} \"{NAMA_TAHAP[no]}\" = {' + '.join(ks)} (di paru/tahap2_segmentasi.py: segmentasi() {KODE_PY[no]}). "
               "Setiap langkah: SEBELUM → SESUDAH → PERUBAHAN, angka rontgen ini, dan hitungan di titik yang dipilih (klik gambar).")
    with st.expander("Peta tahap Pipeline ↔ langkah tab Ridlo (semua)"):
        st.table(pd.DataFrame([[f"{n} · {NAMA_TAHAP[n]}", " → ".join(f"{SUB[k]} {k}" for k in v), KODE_PY[n]] for n, v in PETA.items()],
                              columns=["tahap Pipeline", "langkah tab Ridlo", "segmentasi()"]).set_index("tahap Pipeline"))
    for kode in ks:
        T = teks(R, kode)
        sb, ss = pasangan(R, kode)
        with st.expander(f"{T['sub']} · {T['judul']}", expanded=True):
            st.success(f"🎯 **Kenapa langkah ini?** {T['kenapa']}")
            st.info(f"📥 **Data yang dihitung:** {T['data']}")
            pakai_kotak = kode not in ("Otsu 1", "M1")
            gb = lambda im: titik_fn(kotak_fn(im, seg, kode in ("M2", "M7", "M8")) if pakai_kotak else im, X, Y)  # noqa: E731
            c1, c2, c3 = st.columns(3)
            klik_img(c1, gb(_rgb(sb)), caption=f"{T['sub']} SEBELUM · {T['lab_a']}")
            klik_img(c2, gb(_sesudah_rgb(R, kode, ss)), caption=f"{T['sub']} SESUDAH · {T['lab_b']}")
            klik_img(c3, gb(gambar_perubahan(sb, ss, T["jenis"], R["I"])), caption=f"{T['sub']} PERUBAHAN")
            legenda({"abu": [("box", "rgb(232,64,127)", "naik (lebih terang)"), ("box", "rgb(47,107,240)", "turun (lebih gelap)"), ("box", "#1e1e1e", "sama")],
                     "abu-biner": [("box", "rgb(232,64,127)", "piksel yang menjadi 1")],
                     "biner": [("box", "#d8dbe8", "tetap 1"), ("box", "rgb(232,64,127)", "dibuang (1 → 0)"), ("box", "rgb(47,107,240)", "ditambah (0 → 1)")]}[T["jenis"]]
                    + ([("box", "rgb(80,80,235)", "paru kanan pasien"), ("box", "rgb(235,140,50)", "paru kiri pasien")] if kode in ("M7", "M8") else [])
                    + ([("ring", "#ffd23c", "kotak K")] if pakai_kotak else []) + [("ring", "#ff4d6d", "titik yang diperiksa")])
            if T["jenis"] == "biner":
                a_, b_ = sb.astype(bool), ss.astype(bool)
                st.markdown(f"piksel 1: **{a(a_.sum())} → {a(b_.sum())}** · dibuang **{a((a_ & ~b_).sum())}** · ditambah **{a((~a_ & b_).sum())}**")
            d1, d2 = st.columns(2)
            with d1:
                st.markdown("**📏 Aturan**\n" + "\n".join(f"{j + 1}. {t}" for j, t in enumerate(T["aturan"])))
                st.markdown(f"**📍 Hitungan di titik ({X}, {Y})**")
                st.code(titik(R, kode, X, Y), language=None)
            with d2:
                st.markdown("**🧮 Angka rontgen ini**")
                st.code(T["hitung"], language=None)
            if T["tabel"]:
                st.caption(T["tabel"]["judul"])
                st.dataframe(pd.DataFrame(T["tabel"]["baris"], columns=T["tabel"]["kolom"]).astype(str), hide_index=True, width="stretch")
