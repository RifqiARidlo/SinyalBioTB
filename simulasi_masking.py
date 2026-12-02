"""Simulasi mini masking M1–M8 yang bisa dihitung tangan: rontgen buatan 28×28 piksel.

Setiap langkah memakai rumus yang SAMA dengan paru/tahap2_segmentasi.py (Otsu dari fungsi otsu() pipeline,
erosi/dilasi/closing OpenCV, komponen 8 tetangga, isi lubang SciPy). Karena citranya kecil, beberapa ukuran
diperkecil sebanding dan ditulis jelas di PARAM_MINI (mis. cakram radius 1, bukan 3 dan 6).
Dipakai demo HTML (paru/demo.py) dan aplikasi Streamlit (belajar.py). Tidak mengubah pipeline.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

from paru import config as C
from paru.tahap2_segmentasi import _label, _lingkaran, otsu

M = 28
LATAR, TUBUH, TULANG, PARU, IGA, BERCAK, UDARA = 12, 175, 225, 70, 150, 165, 45

# parameter versi mini: (nama, nilai mini, nilai pipeline 256×256, alasan)
PARAM_MINI = [
    ("τ (batas profil)", C.PROFILE_THRESHOLD, C.PROFILE_THRESHOLD, "sama"),
    ("bingkai kupas", 0, C.KUPAS_BINGKAI, "citra mini tidak punya garis/label putih di pinggir"),
    ("L_max atas/bawah", f"{C.KUPAS_MAKS_ATAS_BAWAH:.0%} tinggi kotak", f"{C.KUPAS_MAKS_ATAS_BAWAH:.0%} tinggi kotak", "sama"),
    ("cakram erosi B", "radius 1 (3×3)", f"radius {C.ERODE_RADIUS} (7×7)", "diperkecil sebanding dengan ukuran citra"),
    ("cincin tepi T", "K ∧ ¬(K ⊖ 5×5), 2 px", "K ∧ ¬(K ⊖ 5×5), 2 px", "sama"),
    ("aturan kontak", f"> {C.AIR_CONTACT_RATIO:.1f}·√luas", f"> {C.AIR_CONTACT_RATIO:.1f}·√luas", "sama"),
    ("potongan diabaikan", "< 2 px", "< 20 px", "diperkecil"),
    ("cakram closing", "radius 1 (3×3)", f"radius {C.CLOSE_RADIUS} (13×13)", "diperkecil"),
    ("luas minimal 1 paru", f"{C.MIN_LUNG_FRACTION:.0%} citra", f"{C.MIN_LUNG_FRACTION:.0%} citra", "sama"),
    ("pusat y paru", f"{C.LUNG_Y_RANGE[0]:.0%}–{C.LUNG_Y_RANGE[1]:.0%} tinggi", f"{C.LUNG_Y_RANGE[0]:.0%}–{C.LUNG_Y_RANGE[1]:.0%} tinggi", "sama"),
]


def citra_mini() -> np.ndarray:
    """Rontgen buatan 28×28: latar gelap, tubuh terang, tulang belakang, 2 paru gelap dibatasi dinding dada,
    bayangan iga, bercak TB 3×3, udara ketiak yang tersambung ke tepi kotak, udara di atas bahu yang menempel di tepi atas
    (tersambung ke paru lewat jembatan 1 px), dan bintik gelap kecil."""
    I = np.full((M, M), LATAR, np.uint8)
    I[1:28, 2:26] = TUBUH                       # tubuh (baris 1–27, kolom 2–25)
    I[1:28, 13:15] = TULANG                     # tulang belakang = garis tengah
    I[7:24, 5:12] = PARU                        # paru kanan pasien (kiri gambar), dinding dada di kolom 4
    I[7:24, 16:25] = PARU                       # paru kiri pasien (kanan gambar), dinding dada di kolom 25
    I[15, 5:12] = IGA                           # bayangan iga memotong paru kanan → 2 potongan
    I[11:14, 19:22] = BERCAK                    # bercak TB 3×3 di dalam paru kiri → lubang
    I[19:26, 2:4] = UDARA                       # udara ketiak kanan: tersambung ke tepi kiri kotak
    I[1:6, 17:23] = UDARA                       # udara di atas bahu kiri: menempel di tepi atas, lebih panjang dari L_max
    I[6, 19] = UDARA                            # jembatan 1 px ke paru kiri (akan diputus erosi)
    I[25, 8] = PARU                             # bintik gelap kecil (noise)
    return I


def _g(a) -> list:
    return np.asarray(a).astype(int).tolist()


def _otsu_tabel(vals: np.ndarray) -> dict:
    o = otsu(vals)
    h = o["hist"]
    lv = np.arange(256)
    rows = []
    for t in sorted(set(int(v) for v in np.unique(vals))):
        n0, n1 = h[:t + 1].sum(), h[t + 1:].sum()
        if n1 == 0:
            continue
        s0, s1 = (lv[:t + 1] * h[:t + 1]).sum(), (lv[t + 1:] * h[t + 1:]).sum()
        w0, w1, m0, m1 = n0 / h.sum(), n1 / h.sum(), s0 / n0, s1 / n1
        rows.append({"t": t, "n0": int(n0), "n1": int(n1), "w0": round(float(w0), 4), "w1": round(float(w1), 4), "mu0": round(float(m0), 2),
                     "mu1": round(float(m1), 2), "sb2": round(float(w0 * w1 * (m0 - m1) ** 2), 1)})
    nilai = {int(v): int(h[v]) for v in np.unique(vals)}
    return {"t": o["t"], "tabel": rows, "nilai": nilai, "N": int(h.sum()), "sT2": round(o["sigma_total2"], 1), "eta": round(o["eta"], 4)}


def hitung() -> dict:
    I = citra_mini()
    # Otsu 1 + M1
    o1 = _otsu_tabel(I)
    m1 = I > o1["t"]
    # M2 kotak dan garis tengah (rumus sama dengan batas_toraks)
    Px, Py = m1.mean(axis=0), m1.mean(axis=1)
    xs, ys = np.where(Px > C.PROFILE_THRESHOLD)[0], np.where(Py > C.PROFILE_THRESHOLD)[0]
    x0, x1, y0, y1 = int(xs[0]), int(xs[-1]), int(ys[0]), int(ys[-1])
    K = np.zeros_like(m1)
    K[y0:y1 + 1, x0:x1 + 1] = True
    Ibar = I[y0:y1 + 1, x0:x1 + 1].astype(float).mean(axis=0)
    lo, hi = int(C.MIDLINE_SEARCH[0] * (x1 - x0)), int(C.MIDLINE_SEARCH[1] * (x1 - x0))
    mid = x0 + lo + int(np.argmax(Ibar[lo:max(hi, lo + 1)]))
    # Otsu 2 + M3
    o2 = _otsu_tabel(I[K])
    G = (I <= o2["t"]) & K
    # M4 kupas tepi (rumus kupas_tepi, bingkai 0)
    g = G[y0:y1 + 1, x0:x1 + 1].astype(np.uint8)
    hh, ww = g.shape
    mh = C.KUPAS_MAKS_ATAS_BAWAH * hh

    def jalan(arr, axis, maks):
        run = np.cumprod(arr, axis=axis)
        ok = (run > 0) & (run.sum(axis=axis, keepdims=True) <= maks)
        pos = np.cumsum(np.ones_like(arr, dtype=int), axis=axis)
        return np.where(ok, pos, 999), run

    arah = {}
    for nama, (arr, ax, mx, balik) in {"kiri": (g, 1, ww, None), "kanan": (g[:, ::-1], 1, ww, "x"),
                                        "atas": (g, 0, mh, None), "bawah": (g[::-1], 0, mh, "y")}.items():
        w_, run = jalan(arr, ax, mx)
        if balik == "x":
            w_, run = w_[:, ::-1], run[:, ::-1]
        elif balik == "y":
            w_, run = w_[::-1], run[::-1]
        arah[nama] = (w_, run)
    waktu_k = np.minimum.reduce([w for w, _ in arah.values()])
    waktu_k = np.where((g > 0) & (waktu_k < 999), waktu_k, 0)
    waktu = np.zeros((M, M), int)
    waktu[y0:y1 + 1, x0:x1 + 1] = waktu_k
    luar = waktu > 0
    D = G & ~luar
    # contoh 1 baris untuk kupas dari kiri
    yb = 21
    run_kiri = arah["kiri"][1]
    contoh = {"y": yb, "G": _g(G[yb, x0:x1 + 1]), "run": _g(run_kiri[yb - y0]), "x0": x0}
    # M5 erosi, komponen, aturan kontak
    B1 = _lingkaran(1)
    E = cv2.erode(D.astype(np.uint8), B1) > 0
    labE, nE = _label(E)
    T = K & ~(cv2.erode(K.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    komp_E, kand = [], []
    for k in range(1, nE + 1):
        m = labE == k
        a, kt = int(m.sum()), int((m & T).sum())
        bts = C.AIR_CONTACT_RATIO * np.sqrt(a)
        kep = "diabaikan (< 2 px)" if a < 2 else ("udara luar, dibuang" if kt > bts else "kandidat paru")
        if kep == "kandidat paru":
            kand.append(k)
        komp_E.append({"id": k, "luas": a, "kontak": kt, "batas": round(float(bts), 2), "keputusan": kep})
    A = (cv2.dilate(np.isin(labE, kand).astype(np.uint8), B1) > 0) & D
    # M6 closing
    dil = cv2.dilate(A.astype(np.uint8), B1) > 0
    S = (cv2.erode(dil.astype(np.uint8), B1) > 0) & K
    # M7 pilih per sisi
    labS, nS = _label(S)
    komp_S, terbaik = [], {"kanan pasien": (0, 0), "kiri pasien": (0, 0)}
    for k in range(1, nS + 1):
        m = labS == k
        a = int(m.sum())
        cy, cx = ndi.center_of_mass(m)
        ok_l, ok_y = a >= C.MIN_LUNG_FRACTION * M * M, C.LUNG_Y_RANGE[0] * M <= cy <= C.LUNG_Y_RANGE[1] * M
        sisi = "kanan pasien" if cx < mid else "kiri pasien"
        if ok_l and ok_y:
            terbaik[sisi] = max(terbaik[sisi], (a, k))
        komp_S.append({"id": k, "luas": a, "cy": round(float(cy), 1), "cx": round(float(cx), 1), "sisi": sisi, "ok_l": ok_l, "ok_y": ok_y})
    pilih = {k for _, k in terbaik.values() if k}
    for r in komp_S:
        r["keputusan"] = "DIPILIH" if r["id"] in pilih else "dibuang"
        r["alasan"] = (f"terbesar di sisi {r['sisi']}" if r["id"] in pilih else
                       f"luas < {C.MIN_LUNG_FRACTION:.0%}·{M}² = {C.MIN_LUNG_FRACTION * M * M:.1f} px" if not r["ok_l"] else
                       "pusat di luar 15–85% tinggi" if not r["ok_y"] else "bukan yang terbesar")
        del r["ok_l"], r["ok_y"]
    dua = np.isin(labS, list(pilih))
    kanan = ndi.binary_fill_holes(labS == terbaik["kanan pasien"][1]) if terbaik["kanan pasien"][1] else np.zeros_like(dua)
    kiri = ndi.binary_fill_holes(labS == terbaik["kiri pasien"][1]) if terbaik["kiri pasien"][1] else np.zeros_like(dua)
    paru = kanan | kiri
    luas = paru.sum() / (M * M)
    return {"M": M, "I": _g(I), "otsu1": o1, "m1": _g(m1), "Px": [round(float(v), 3) for v in Px], "Py": [round(float(v), 3) for v in Py],
            "kotak": [x0, x1, y0, y1], "mid": mid, "Ibar": [round(float(v), 1) for v in Ibar], "cari": [x0 + lo, x0 + hi],
            "otsu2": o2, "G": _g(G), "waktu": _g(waktu), "luar": _g(luar), "D": _g(D), "contoh_kupas": contoh, "lmax": round(mh, 2),
            "E": _g(E), "labE": _g(labE), "T": _g(T), "komp_E": komp_E, "A": _g(A), "dil": _g(dil), "S": _g(S),
            "labS": _g(labS), "komp_S": komp_S, "dua": _g(dua), "kanan": _g(kanan), "kiri": _g(kiri), "paru": _g(paru),
            "isi": _g(paru & ~dua), "luas": round(float(luas), 4), "qc": bool(kanan.any() and kiri.any() and C.LUNG_AREA_RANGE[0] <= luas <= C.LUNG_AREA_RANGE[1]),
            "param": PARAM_MINI}


# ---------------------------------------------------------------- teks langkah (SAMA untuk demo HTML dan aplikasi)
NAMA_NILAI = {LATAR: "latar (di luar tubuh)", TUBUH: "tubuh / jaringan lunak", TULANG: "tulang belakang", PARU: "paru (udara)",
              IGA: "bayangan iga", BERCAK: "bercak TB", UDARA: "udara di luar paru (ketiak/bahu)"}


def _baris_otsu(o: dict) -> str:
    b = max(o["tabel"], key=lambda r: r["sb2"])
    return (f"t* = {b['t']}: w₀ = {b['n0']}/{o['N']} = {b['w0']:.4f}, w₁ = {b['w1']:.4f}, μ₀ = {b['mu0']:.2f}, μ₁ = {b['mu1']:.2f}\n"
            f"σ²_B = {b['w0']:.4f} · {b['w1']:.4f} · ({b['mu0']:.2f} − {b['mu1']:.2f})² = {b['sb2']:.1f}")


def langkah(R: dict) -> list[dict]:
    """Setiap langkah: kode, judul, rumus, teks, panel (grid yang ditampilkan), tabel (kunci data tabel)."""
    x0, x1, y0, y1 = R["kotak"]
    o1, o2 = R["otsu1"], R["otsu2"]
    n = lambda k: int(np.sum(R[k]))  # noqa: E731
    uE = [r for r in R["komp_E"] if r["keputusan"].startswith("udara")]
    return [
        {"kode": "Citra", "judul": f"Rontgen mini {M}×{M} = {M * M} piksel",
         "rumus": "I(x, y) ∈ {0, …, 255}",
         "teks": "Setiap kotak = 1 piksel, angkanya = kecerahan. " + "; ".join(f"{v} = {t}" for v, t in NAMA_NILAI.items()) + ". "
                 "Klik kotak mana saja untuk melihat hitungannya di setiap langkah.",
         "panel": [["I", "nilai"]]},
        {"kode": "Otsu 1", "judul": "Otsu 1 di seluruh citra: coba setiap t",
         "rumus": f"N = {o1['N']}, w₀ = n₀/N, μ₀ = Σ i·n(i)/n₀\nσ²_B(t) = w₀·w₁·(μ₀ − μ₁)²\n" + _baris_otsu(o1),
         "teks": f"Hanya {len(o1['nilai'])} nilai berbeda, jadi σ²_B hanya berubah di t = salah satu nilai itu. Tabel di bawah menghitung "
                 f"semuanya. Terbesar di t₁ = {o1['t']}.",
         "panel": [["I", "nilai"]], "tabel": "otsu1"},
        {"kode": "M1", "judul": "M1 · masker tubuh m₁ = [I > t₁]",
         "rumus": f"m₁(x, y) = [ I(x, y) > {o1['t']} ]",
         "teks": f"Setiap angka di kiri dibandingkan dengan t₁ = {o1['t']}: lebih besar → 1. Hasil {n('m1')} piksel = 1. "
                 "Paru (70) TIDAK masuk tubuh karena ≤ t₁: Otsu 1 memisahkan 'terang' dari 'gelap', bukan tubuh dari latar persis.",
         "panel": [["I", "nilai"], ["m1", "biner"]]},
        {"kode": "M2", "judul": "M2 · kotak toraks K dari profil m₁",
         "rumus": f"P_x(x) = Σ_y m₁(x, y) / {M}     P_y(y) = Σ_x m₁(x, y) / {M}\nK: kolom & baris dengan P > τ = {C.PROFILE_THRESHOLD}\n"
                  f"x_tengah = argmax Ī(x) di {C.MIDLINE_SEARCH[0]:.0%}–{C.MIDLINE_SEARCH[1]:.0%} lebar kotak",
         "teks": f"Angka di bawah/kanan grid = proporsi piksel tubuh per kolom/baris. Kolom {x0}–{x1} dan baris {y0}–{y1} punya P > {C.PROFILE_THRESHOLD} "
                 f"→ kotak K ({(x1 - x0 + 1)}×{(y1 - y0 + 1)}). Garis tengah = kolom paling terang = {R['mid']} (tulang belakang).",
         "panel": [["m1", "profil"]], "tabel": "profil"},
        {"kode": "Otsu 2", "judul": "Otsu 2 hanya di dalam kotak K",
         "rumus": f"N = {o2['N']} (isi kotak)\n" + _baris_otsu(o2),
         "teks": f"Latar di luar kotak tidak ikut dihitung, jadi histogramnya lain. Di citra mini ini t₂ = {o2['t']} kebetulan sama dengan t₁; "
                 "di rontgen asli biasanya t₂ > t₁ karena latar hitam yang menarik t₁ ke bawah sudah dibuang.",
         "panel": [["I", "nilai"]], "tabel": "otsu2"},
        {"kode": "M3", "judul": "M3 · masker gelap G = [I ≤ t₂] ∧ K",
         "rumus": f"G(x, y) = [ I(x, y) ≤ {o2['t']} ] ∧ K(x, y)",
         "teks": f"{n('G')} piksel. Isinya: 2 paru, udara ketiak (kiri bawah), udara bahu (kanan atas) + jembatannya, dan bintik kecil. "
                 "Ini TERAKHIR kali angka kecerahan dipakai; berikutnya hanya 0/1.",
         "panel": [["I", "nilai"], ["G", "biner"]]},
        {"kode": "M4", "judul": "M4 · kupas tepi: jalan dari 4 sisi kotak",
         "rumus": f"run = Π G dari tepi ke dalam (berhenti di 0 pertama)\nluar = G ∧ ∨(4 arah)[run = 1 ∧ L ≤ L_max];  L_max atas/bawah = {R['lmax']}\nD = G ∧ ¬luar",
         "teks": f"Angka di grid kiri = langkah ke berapa piksel itu tercapai dari tepi kotak (kosong = tidak terkupas). Udara ketiak terkupas dari kiri "
                 f"({n('luar')} px). Udara bahu TIDAK terkupas: dari atas panjangnya 5 > L_max {R['lmax']}, dari kiri/kanan terhalang tubuh. "
                 f"Contoh baris y = {R['contoh_kupas']['y']} di tabel.",
         "panel": [["waktu", "waktu"], ["D", "biner"]], "tabel": "kupas"},
        {"kode": "M5a", "judul": "M5a · erosi E = D ⊖ B₁ dan cincin T",
         "rumus": "E(x, y) = min{ D di (x, y) dan 4 tetangga + − }   (cakram radius 1 = tanda +)\nT = K ∧ ¬(K ⊖ 5×5)",
         "teks": f"Piksel tetap 1 hanya bila dirinya DAN atas, bawah, kiri, kanan semuanya 1. Jembatan 1 px ke udara bahu putus, bintik kecil hilang. "
                 f"E = {n('E')} px. T = cincin 2 px di tepi kotak ({n('T')} px).",
         "panel": [["D", "biner"], ["E", "biner+T"]]},
        {"kode": "M5b", "judul": "M5b · nomori potongan, terapkan aturan kontak",
         "rumus": f"C_k udara luar ⇔ |C_k ∧ T| > {C.AIR_CONTACT_RATIO:.1f}·√|C_k|",
         "teks": f"Angka = nomor potongan (8 tetangga). " + (f"Potongan {uE[0]['id']}: kontak {uE[0]['kontak']} > √{uE[0]['luas']} = {uE[0]['batas']} → udara luar. " if uE else "")
                 + "Potongan lain tidak menyentuh T → kandidat paru.",
         "panel": [["labE", "label"]], "tabel": "komp_E"},
        {"kode": "M5c", "judul": "M5c · dilasi kandidat, potong dengan D → A",
         "rumus": "A = ( ∪ kandidat C_k ⊕ B₁ ) ∧ D",
         "teks": f"Dilasi: piksel jadi 1 bila dirinya atau salah satu tetangga + bernilai 1. Tebal paru kembali, udara bahu tetap hilang. A = {n('A')} px.",
         "panel": [["E", "biner"], ["A", "biner"]]},
        {"kode": "M6", "judul": "M6 · closing S = (A ⊕ B₁) ⊖ B₁",
         "rumus": "dilasi: max tetangga +  →  erosi: min tetangga +  →  ∧ K",
         "teks": f"Celah iga 1 baris di paru kanan tertutup: setelah dilasi celah = 1, erosi tidak membukanya lagi karena sekelilingnya 1 semua. "
                 f"Lubang TB 3×3 hanya mengecil (tengahnya tidak punya tetangga 1). S = {n('S')} px.",
         "panel": [["A", "biner"], ["dil", "biner"], ["S", "biner"]]},
        {"kode": "M7", "judul": "M7 · pilih potongan terbesar di tiap sisi garis tengah",
         "rumus": f"|C_k| ≥ {C.MIN_LUNG_FRACTION:.0%}·{M}² = {C.MIN_LUNG_FRACTION * M * M:.1f} px,  {C.LUNG_Y_RANGE[0]:.0%} ≤ ȳ/{M} ≤ {C.LUNG_Y_RANGE[1]:.0%}\n"
                  f"sisi = kanan pasien bila x̄ < {R['mid']}",
         "teks": "Angka = nomor potongan S. Tabel: luas, pusat, sisi, keputusan.",
         "panel": [["labS", "label"]], "tabel": "komp_S"},
        {"kode": "M8", "judul": "M8 · isi lubang + QC",
         "rumus": f"paru = isi(kanan) ∨ isi(kiri)\nQC: 2 paru ∧ {C.LUNG_AREA_RANGE[0]:.0%} ≤ |paru|/{M}² ≤ {C.LUNG_AREA_RANGE[1]:.0%}",
         "teks": f"0 yang terkurung penuh oleh 1 (sisa lubang bercak TB, {n('isi')} px, kuning) dijadikan 1. Paru = {n('paru')} px = "
                 f"{R['luas']:.1%} citra → QC {'lolos' if R['qc'] else 'gagal'}.",
         "panel": [["dua", "biner"], ["paru", "paru"]]},
    ]


def _tetangga(g: np.ndarray, x: int, y: int, luar: int) -> list[int]:
    """Nilai di tanda + (tengah, atas, bawah, kiri, kanan). Di luar citra: erosi OpenCV = 1, dilasi = 0."""
    out = []
    for dx, dy in ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0)):
        xx, yy = x + dx, y + dy
        out.append(int(g[yy, xx]) if 0 <= xx < M and 0 <= yy < M else luar)
    return out


def jelaskan_sel(R: dict, kode: str, x: int, y: int) -> str:
    """Hitungan untuk satu piksel (x, y) di satu langkah. JS di demo_template.html (simSel) memakai aturan yang sama."""
    g = {k: np.array(R[k]) for k in ("I", "m1", "G", "waktu", "D", "E", "T", "labE", "A", "dil", "S", "labS", "dua", "paru", "isi")}
    v = int(g["I"][y, x])
    x0, x1, y0, y1 = R["kotak"]
    K = int(x0 <= x <= x1 and y0 <= y <= y1)
    t1, t2 = R["otsu1"]["t"], R["otsu2"]["t"]
    h = f"piksel (x={x}, y={y}): "
    if kode in ("Citra", "Otsu 1"):
        return h + f"I = {v} ({NAMA_NILAI.get(v, '')})"
    if kode == "M1":
        return h + f"[I > t₁] = [{v} > {t1}] = {int(v > t1)}"
    if kode == "M2":
        return h + (f"P_x({x}) = {R['Px'][x]}, P_y({y}) = {R['Py'][y]}. Kotak = dari kolom PERTAMA sampai TERAKHIR yang P_x > {C.PROFILE_THRESHOLD} "
                    f"(x {x0}–{x1}) dan baris pertama sampai terakhir yang P_y > {C.PROFILE_THRESHOLD} (y {y0}–{y1}) → K = {K}")
    if kode in ("Otsu 2", "M3"):
        return h + f"[I ≤ t₂] = [{v} ≤ {t2}] = {int(v <= t2)}; K = {K}; G = {int(v <= t2)} ∧ {K} = {int(g['G'][y, x])}"
    if kode == "M4":
        w = int(g["waktu"][y, x])
        if w:
            return h + f"G = 1 dan lintasan gelap lurus dari tepi kotak sampai sini (langkah {w}) → luar = 1 → D = 0"
        if g["G"][y, x]:
            return h + "G = 1, tetapi setiap lintasan lurus ke tepi menabrak piksel 0 (terang) atau lebih panjang dari L_max → D = 1"
        return h + "G = 0 → D = 0"
    if kode == "M5a":
        t = _tetangga(g["D"], x, y, 1)
        return h + f"D di + (tengah, atas, bawah, kiri, kanan) = {t} → E = min = {min(t)}" + ("; piksel ini di cincin T" if g["T"][y, x] else "")
    if kode == "M5b":
        k = int(g["labE"][y, x])
        if not k:
            return h + "bukan bagian E (0)"
        r = next(r for r in R["komp_E"] if r["id"] == k)
        return h + f"potongan {k}: luas {r['luas']}, kontak T {r['kontak']}, batas √{r['luas']} = {r['batas']} → {r['keputusan']}"
    if kode == "M5c":
        t = _tetangga(np.isin(g["labE"], [r["id"] for r in R["komp_E"] if r["keputusan"] == "kandidat paru"]).astype(int), x, y, 0)
        return h + f"kandidat di + = {t} → dilasi = max = {max(t)}; D = {int(g['D'][y, x])} → A = {int(g['A'][y, x])}"
    if kode == "M6":
        ta, td = _tetangga(g["A"], x, y, 0), _tetangga(g["dil"], x, y, 1)
        return h + f"A di + = {ta} → dilasi = {max(ta)}; dilasi di + = {td} → erosi = {min(td)}; ∧ K → S = {int(g['S'][y, x])}"
    if kode == "M7":
        k = int(g["labS"][y, x])
        if not k:
            return h + "bukan bagian S (0)"
        r = next(r for r in R["komp_S"] if r["id"] == k)
        return h + f"potongan {k}: luas {r['luas']}, pusat (x̄={r['cx']}, ȳ={r['cy']}), {r['sisi']} → {r['keputusan']} ({r['alasan']})"
    if kode == "M8":
        if g["isi"][y, x]:
            return h + "0 terkurung penuh oleh paru (lubang bercak TB) → diisi jadi 1"
        return h + f"paru = {int(g['paru'][y, x])}"
    return h


# ---------------------------------------------------------------- grid HTML untuk aplikasi Streamlit (warna sama dengan demo: simCell)
PAL = ["#5b8def", "#e8407f", "#3fd3a3", "#f2a65a", "#c79bff", "#56c6e8", "#d9a400", "#8fd14f"]
JUDUL_PANEL = {"I": "I (kecerahan)", "m1": "m₁ tubuh", "G": "G gelap", "waktu": "langkah kupas (merah) · G sisa (biru)", "D": "D sesudah kupas",
               "E": "E sesudah erosi (kuning = cincin T)", "labE": "nomor potongan E", "A": "A", "dil": "A ⊕ B₁ (dilasi)", "S": "S sesudah closing",
               "labS": "nomor potongan S", "dua": "2 potongan terpilih", "paru": "paru: kanan biru, kiri jingga, kuning = lubang diisi"}


def _sel(R, jenis, key, x, y):
    v = R[key][y][x]
    x0, x1, y0, y1 = R["kotak"]
    inK = x0 <= x <= x1 and y0 <= y <= y1
    kosong = "#eef1fb" if inK else "#d6d9e6"
    if jenis == "nilai":
        return f"rgb({v},{v},{v})", "#111" if v > 120 else "#eee", v
    if jenis in ("biner", "biner+T", "profil"):
        bg = "#2f6bf0" if v else ("#ffe9a6" if jenis == "biner+T" and R["T"][y][x] else kosong)
        return bg, "#fff" if v else "#9aa0b8", v
    if jenis == "waktu":
        if v:
            return "#ff3c8c", "#fff", v
        return ("#2f6bf0", "#fff", "·") if R["G"][y][x] else (kosong, "#000", "")
    if jenis == "label":
        if not v:
            return kosong, "#000", ""
        kom = next((r for r in R["komp_E" if key == "labE" else "komp_S"] if r["id"] == v), {"keputusan": ""})
        kep = kom["keputusan"]
        bg = "#ff5050" if kep.startswith("udara") or kep == "dibuang" else "#999" if kep.startswith("diabaikan") else PAL[(v - 1) % len(PAL)]
        return bg, "#fff", v
    if jenis == "paru":
        if R["isi"][y][x]:
            return "#ffd34d", "#111", 1
        if R["kanan"][y][x]:
            return "#5050eb", "#fff", 1
        if R["kiri"][y][x]:
            return "#eb8c32", "#fff", 1
        return kosong, "#9aa0b8", 0
    return "#fff", "#000", ""


def grid_html(R: dict, key: str, jenis: str, kode: str, sel=None) -> str:
    x0, x1, y0, y1 = R["kotak"]
    pakaiK, garis = kode not in ("Citra", "Otsu 1", "M1"), kode in ("M7", "M8")
    h = ['<style>table.sm{border-collapse:collapse;table-layout:fixed}table.sm td{width:15px;height:15px;min-width:15px;padding:0;text-align:center;'
         'font-size:7px;line-height:15px;border:1px solid rgba(120,130,170,.25);font-family:monospace}</style>'
         f'<div style="font-size:.8rem;color:#9aa5c8">{JUDUL_PANEL.get(key, key)}</div><div style="overflow-x:auto"><table class="sm">']
    for y in range(M):
        h.append("<tr>")
        for x in range(M):
            bg, fg, t = _sel(R, jenis, key, x, y)
            bd = []
            if pakaiK:
                if y == y0 and x0 <= x <= x1:
                    bd.append("border-top:2px solid #d9a400")
                if y == y1 and x0 <= x <= x1:
                    bd.append("border-bottom:2px solid #d9a400")
                if x == x0 and y0 <= y <= y1:
                    bd.append("border-left:2px solid #d9a400")
                if x == x1 and y0 <= y <= y1:
                    bd.append("border-right:2px solid #d9a400")
            if garis and x == R["mid"]:
                bd.append("box-shadow:inset 2px 0 0 #12a07a")
            if sel and sel[0] == x and sel[1] == y:
                bd.append("outline:2px solid #e3407c;outline-offset:-2px")
            h.append(f'<td style="background:{bg};color:{fg};{";".join(bd)}">{t}</td>')
        if jenis == "profil":
            h.append(f'<td style="font-size:7px;color:#9aa5c8;padding-left:3px">{R["Py"][y]:.2f}</td>')
        h.append("</tr>")
    if jenis == "profil":
        h.append("<tr>" + "".join(f'<td style="font-size:6px;color:#9aa5c8;writing-mode:vertical-rl;height:26px">{v:.2f}</td>' for v in R["Px"]) + "</tr>")
    h.append("</table></div>")
    return "".join(h)
