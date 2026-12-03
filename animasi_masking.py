"""Animasi masking M1–M8 (Otsu → masker paru) untuk SATU rontgen: video WebM/MP4 dan GIF.

Dipakai oleh aplikasi Streamlit (app_uji.py, belajar.py), demo HTML (paru/demo.py: teks adegan + data piksel)
dan alat/buat_video_masking.py. Modul ini TIDAK mengubah pipeline: langkah perantara dihitung ulang dengan
fungsi dan parameter yang SAMA (kupas_tepi, _lingkaran, _label) lalu dicek sama dengan keluaran segmentasi().
"""
from __future__ import annotations

import io
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from paru import config as C
from paru.tahap2_segmentasi import _label, _lingkaran, kupas_tepi

N = C.TARGET_SIZE
W_FRAME, H_FRAME, SKALA = 1280, 720, 2.4          # gambar 256 px digambar 614 px
FPS = 10
WARNA = {"gelap": (40, 120, 255), "luar": (255, 60, 140), "kand": (40, 200, 120), "udara": (255, 60, 60), "kecil": (140, 140, 140),
         "tepi": (255, 211, 77), "closing": (40, 220, 220), "pilih": (255, 170, 40), "buang": (120, 120, 120), "isi": (255, 255, 255),
         "kanan": (80, 80, 235), "kiri": (235, 140, 50), "kotak": (255, 211, 77), "tengah": (91, 227, 138)}


def _a(v, d: int = 0) -> str:
    """Angka gaya Indonesia: 12.345 dan 0,466."""
    s = f"{v:,.{d}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def _p(v, d: int = 1) -> str:
    return _a(100 * v, d) + "%"


# ---------------------------------------------------------------- langkah perantara
def jejak(pre: dict, seg: dict) -> dict:
    """Semua masker perantara M1–M8 + waktu kupas tiap piksel (untuk animasi)."""
    hl, bt, K, G = pre["halus"], seg["toraks"], seg["kotak"], seg["gelap"]
    x0, x1, y0, y1 = bt["kotak"]
    luar = kupas_tepi(G, bt["kotak"])
    # waktu kupas: langkah ke berapa (dihitung dari tepi kotak) sebuah piksel 'luar' tercapai; rumus sama dengan kupas_tepi()
    g = G[y0:y1 + 1, x0:x1 + 1].astype(np.uint8)
    hh, ww = g.shape
    b = C.KUPAS_BINGKAI
    gj = g.copy()
    gj[:b, :] = gj[-b:, :] = 1
    gj[:, :b] = gj[:, -b:] = 1
    BESAR = 10 ** 6

    def arah(arr, axis, maks):
        run = np.cumprod(arr, axis=axis)
        ok = (run > 0) & (run.sum(axis=axis, keepdims=True) <= maks)
        pos = np.cumsum(np.ones_like(arr, dtype=np.int64), axis=axis)
        return np.where(ok, pos, BESAR)

    mh = C.KUPAS_MAKS_ATAS_BAWAH * hh
    w_ = np.minimum.reduce([arah(gj, 1, ww), arah(gj[:, ::-1], 1, ww)[:, ::-1], arah(gj, 0, mh), arah(gj[::-1], 0, mh)[::-1]])
    w_ = np.where((g > 0) & (w_ < BESAR), w_, 0)
    waktu = np.zeros(G.shape, np.int32)
    waktu[y0:y1 + 1, x0:x1 + 1] = w_
    assert ((waktu > 0) == luar).all(), "waktu kupas tidak cocok dengan kupas_tepi()"
    D = G & ~luar
    se = _lingkaran(C.ERODE_RADIUS)
    E = cv2.erode(D.astype(np.uint8), se) > 0
    lab, n = _label(E)
    T = K & ~(cv2.erode(K.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    udara_ids, kand_ids, kecil_ids = [], [], []
    for k in range(1, n + 1):
        m = lab == k
        a = int(m.sum())
        if a < 20:
            kecil_ids.append(k)
        elif int((m & T).sum()) > C.AIR_CONTACT_RATIO * np.sqrt(a):
            udara_ids.append(k)
        else:
            kand_ids.append(k)
    A = (cv2.dilate(np.isin(lab, kand_ids).astype(np.uint8), se) > 0) & D
    assert (A == seg["tanpa_udara"]).all(), "A tidak sama dengan pipeline"
    S, dua = seg["tersambung"], seg["dua_terbesar"]
    o1, o2 = bt["otsu"], seg["otsu"]
    return {"I": hl, "I_resize": pre["resize"], "tubuh": bt["tubuh"], "K": K, "kotak": bt["kotak"], "mid": bt["garis_tengah"],
            "G": G, "luar": luar, "waktu": waktu, "D": D, "E": E, "T": T,
            "E_udara": np.isin(lab, udara_ids), "E_kand": np.isin(lab, kand_ids), "E_kecil": np.isin(lab, kecil_ids),
            "A": A, "S": S, "dua": dua, "kanan": seg["kanan"], "kiri": seg["kiri"], "paru": seg["paru"],
            "o1": o1, "o2": o2, "ok": seg["ok"], "alasan": seg["alasan"], "luas": seg["luas_paru"],
            "n_E": int(n), "n_udara": len(udara_ids), "n_kand": len(kand_ids), "n_kecil": len(kecil_ids),
            "n_S": int(_label(S)[1]), "n_G": int(_label(G)[1]), "lmax": float(mh), "tinggi": hh, "lebar": ww}


# ---------------------------------------------------------------- teks adegan (SAMA untuk video dan demo HTML)
def adegan(J: dict) -> list[dict]:
    o1, o2 = J["o1"], J["o2"]
    x0, x1, y0, y1 = J["kotak"]
    t2 = o2["t"]
    sb2 = float(o2["sigma_b2"][t2])
    nt = lambda m: _a(int(m.sum()))   # noqa: E731
    tepi0 = int(J["T"].sum()) == 0
    L = []

    def add(kode, judul, data, rumus, teks, legenda, jenis="diam"):
        L.append({"kode": kode, "judul": judul, "data": data, "rumus": rumus, "teks": teks,
                  "legenda": [[list(WARNA[k]) if k in WARNA else k, t] for k, t in legenda], "jenis": jenis})

    add("Data", "Data masuk: citra halus I",
        "I = citra halus 256×256 = 65.536 piksel (hasil Afif)",
        "I(x, y) ∈ {0, 1, …, 255}\nx = kolom 0–255, y = baris 0–255",
        "Otsu DAN masking memakai citra yang SAMA ini. Gelap (≈0) = udara, terang (≈255) = tulang dan jaringan. "
        "CLAHE menajamkan kontras lokal, Gaussian menghapus bintik noise, sehingga hasil ambang tidak pecah menjadi ribuan potongan.", [])
    add("Otsu 1", "Otsu 1: cari ambang t₁ di seluruh citra",
        "histogram SEMUA 65.536 piksel I",
        f"p(i) = n(i) / N\nσ²_B(t) = w₀ · w₁ · (μ₀ − μ₁)²\nt₁ = argmax σ²_B(t) = {o1['t']}",
        "t dicoba dari 0 sampai 255. Biru = piksel ≤ t (kelas 0). Untuk setiap t dihitung w₀, w₁ (proporsi) dan μ₀, μ₁ (rata-rata), "
        f"lalu σ²_B. Puncak kurva σ²_B ada di t₁ = {o1['t']}. Otsu tidak membuat masker: hasilnya hanya SATU ANGKA.",
        [("gelap", "piksel ≤ t (kelas 0)")], "sapu1")
    add("M1", "M1 · masker tubuh m₁",
        "setiap piksel I dibandingkan dengan t₁",
        f"m₁(x, y) = [ I(x, y) > t₁ ]      t₁ = {o1['t']}\n[ syarat ] = 1 bila benar, 0 bila salah",
        f"Di sinilah Otsu bertemu masking: angka t₁ dari Otsu, masker dari perbandingan tiap piksel dengan t₁. "
        f"Putih = tubuh ({nt(J['tubuh'])} px), hitam = latar.", [((235, 235, 235), "tubuh = 1"), ((25, 25, 25), "latar = 0")])
    add("M2", "M2 · kotak toraks K dan garis tengah",
        "m₁ per kolom & baris; garis tengah dari rata-rata I per kolom",
        f"P_x(x) = rata-rata m₁ di kolom x\nP_y(y) = rata-rata m₁ di baris y\nK = kolom & baris dengan P > τ = {_a(C.PROFILE_THRESHOLD, 2)}\n"
        f"x_tengah = argmax Ī(x) di {_p(C.MIDLINE_SEARCH[0], 0)}–{_p(C.MIDLINE_SEARCH[1], 0)} lebar kotak",
        f"Garis kuning bergerak dari tepi foto ke dalam sampai kolom/baris yang lebih dari 25% isinya tubuh: "
        f"x {x0}–{x1}, y {y0}–{y1}. Garis hijau = kolom paling terang (tulang belakang) x = {J['mid']}: pemisah paru kanan dan kiri.",
        [("kotak", "kotak toraks K"), ("tengah", "garis tengah")], "kotak")
    add("Otsu 2", "Otsu 2: cari ambang t₂ HANYA di dalam kotak",
        f"histogram {_a(int(J['K'].sum()))} piksel I di dalam K",
        f"σ²_B(t) = w₀ · w₁ · (μ₀ − μ₁)²\nt₂ = {t2}:  {_a(o2['w0'], 3)} · {_a(o2['w1'], 3)} · ({_a(o2['mu0'], 1)} − {_a(o2['mu1'], 1)})² = {_a(sb2, 1)}\n"
        f"η = σ²_B / σ²_T = {_a(o2['eta'], 3)}",
        "Rumusnya SAMA dengan Otsu 1, datanya berbeda: latar hitam sudah dibuang oleh kotak. Dua kelompok yang tersisa adalah "
        "udara paru (gelap) dan jaringan/tulang (terang), jadi t₂ jatuh di antara keduanya.",
        [("gelap", "piksel ≤ t di dalam K")], "sapu2")
    add("M3", "M3 · masker gelap G",
        "setiap piksel I dibandingkan dengan t₂ (TERAKHIR kali nilai abu-abu dipakai)",
        f"G(x, y) = [ I(x, y) ≤ t₂ ] ∧ K(x, y)      t₂ = {t2}\n∧ = DAN",
        f"Piksel = 1 hanya bila gelap DAN di dalam kotak: {nt(J['G'])} px, {J['n_G']} potongan. Paru sudah masuk, tetapi udara di samping "
        "tubuh, ketiak, dan trakea juga gelap. Mulai di sini langkah berikutnya HANYA memakai masker 0/1 (posisi dan bentuk).",
        [("gelap", "G = 1")])
    add("M4", "M4 · kupas tepi",
        "hanya masker G (0/1)",
        "run = Π G′ dari tepi kotak ke dalam   (1·1·1·0 = 0: berhenti)\nluar = G ∧ (∨ 4 arah)[ run = 1 ∧ L ≤ L_max ]\nD = G ∧ ¬luar",
        f"Dari keempat sisi kotak berjalan ke dalam selama piksel masih gelap (merah). Berhenti begitu menabrak piksel terang = dinding dada; "
        f"paru terlindung di baliknya. Atas/bawah dibatasi L_max = {_a(J['lmax'], 1)} px ({_p(C.KUPAS_MAKS_ATAS_BAWAH, 0)} tinggi kotak). "
        f"Terkupas {nt(J['luar'])} px → D = {nt(J['D'])} px.",
        [("luar", "luar (dikupas)"), ("gelap", "D (tersisa)")], "kupas")
    add("M5a", "M5a · erosi dan cincin tepi T",
        "masker D dan K (0/1)",
        f"E = D ⊖ B₃          (cakram radius {C.ERODE_RADIUS})\nT = K ∧ ¬(K ⊖ 5×5)  (cincin tepi kotak 2 px)",
        f"Erosi: piksel tetap 1 hanya bila SEMUA tetangga di cakram bernilai 1. Jembatan tipis antara paru dan udara luar putus → "
        f"{J['n_E']} potongan ({nt(J['E'])} px). Kuning = cincin tepi T ({nt(J['T'])} px)."
        + (" Di foto ini T KOSONG: kotak = seluruh foto (terpotong rapat), aturan kontak tidak bisa bekerja; hanya kupas tepi yang membuang udara." if tepi0 else ""),
        [("kand", "E (sesudah erosi)"), ("tepi", "cincin tepi T")], "erosi")
    add("M5b", "M5b · aturan kontak tepi",
        "potongan C_k dari E dan cincin T",
        f"C_k udara luar  ⇔  |C_k ∧ T| > {_a(C.AIR_CONTACT_RATIO, 1)} · √|C_k|\n|C_k| < 20 px → diabaikan\n|·| = banyak piksel",
        f"Setiap potongan diberi nomor (8 tetangga). Udara luar menempel PANJANG di tepi kotak, paru tidak. "
        f"Merah = udara luar ({J['n_udara']}), hijau = kandidat paru ({J['n_kand']}), abu = < 20 px ({J['n_kecil']}).",
        [("udara", "udara luar (dibuang)"), ("kand", "kandidat paru"), ("kecil", "< 20 px"), ("tepi", "cincin T")])
    add("M5c", "M5c · bentuk dikembalikan → A",
        "potongan kandidat dan D",
        "A = ( ∪ kandidat C_k ⊕ B₃ ) ∧ D\n⊕ = dilasi, ∪ = gabungan",
        f"Dilasi dengan cakram yang sama mengembalikan tebal yang hilang karena erosi (hijau muda); ∧ D menjaga agar tidak melebihi D. "
        f"A = {nt(J['A'])} px.", [("kand", "A")], "kembali")
    add("M6", "M6 · closing menyambung celah iga",
        "masker A",
        f"S = (A • B₆) ∧ K = ((A ⊕ B₆) ⊖ B₆) ∧ K\nB₆ = cakram radius {C.CLOSE_RADIUS} (13×13)",
        f"Closing = dilasi lalu erosi. Celah sempit (bayangan iga/pembuluh, ±12 px) tertutup (cyan) tanpa membesarkan tepi luar. "
        f"A {nt(J['A'])} → S {nt(J['S'])} px, {J['n_S']} potongan.", [("kand", "A"), ("closing", "ditambah closing")], "closing")
    add("M7", "M7 · pilih 1 potongan terbesar per sisi",
        "potongan C_k dari S: luas |C_k|, pusat (x̄, ȳ)",
        f"syarat: |C_k| ≥ {_p(C.MIN_LUNG_FRACTION, 0)}·256² = {_a(C.MIN_LUNG_FRACTION * N * N)} px,  "
        f"{_p(C.LUNG_Y_RANGE[0], 0)} ≤ ȳ/256 ≤ {_p(C.LUNG_Y_RANGE[1], 0)}\nsisi = kanan pasien bila x̄ < x_tengah ({J['mid']})\npilih argmax |C_k| di tiap sisi",
        f"Manusia punya 2 paru, satu di tiap sisi tulang belakang. Jingga = dipilih ({nt(J['dua'])} px), abu = dibuang. "
        "Kiri gambar = paru KANAN pasien (foto PA: pasien menghadap kita).", [("pilih", "dipilih"), ("buang", "dibuang"), ("tengah", "garis tengah")], "pilih")
    add("M8", "M8 · isi lubang dan QC",
        "2 potongan terpilih",
        f"paru = isi(kanan) ∨ isi(kiri)\nQC: 2 paru ∧ {_p(C.LUNG_AREA_RANGE[0], 0)} ≤ |paru| / 256² ≤ {_p(C.LUNG_AREA_RANGE[1], 0)}",
        f"isi(·) mengubah 0 yang terkurung penuh oleh 1 menjadi 1 (putih, +{_a(int(J['paru'].sum() - J['dua'].sum()))} px"
        f"{'; di foto ini tidak ada lubang tertutup' if int(J['paru'].sum() - J['dua'].sum()) == 0 else ''}). Bercak TB terang di dalam paru "
        f"tidak lolos ambang 'gelap', jadi muncul sebagai lubang dan harus ikut dihitung. Luas {_p(J['luas'])} → QC {'lolos' if J['ok'] else 'gagal: ' + J['alasan']}.",
        [("isi", "lubang yang diisi"), ("kanan", "paru kanan pasien"), ("kiri", "paru kiri pasien")], "isi")
    add("Arya", "Keluaran → fitur (Arya)",
        "masker paru + kotak K ditempel di I_resize (SEBELUM CLAHE)",
        "fitur = f( I_resize(x, y) untuk semua (x, y) dengan paru(x, y) = 1 )",
        "Masker hanyalah cetakan 0/1. Ke-12 fitur dihitung dari nilai piksel I_resize di dalam cetakan ini, bukan dari I halus, "
        "supaya tekstur asli tidak diubah CLAHE dan Gaussian.", [("kanan", "paru kanan"), ("kiri", "paru kiri")])
    return L


def data_demo(J: dict) -> dict:
    """Data tambahan untuk animasi di demo HTML: bit per piksel + waktu kupas (uint8)."""
    bits = (J["luar"].astype(np.uint8) | (J["E"].astype(np.uint8) << 1) | (J["T"].astype(np.uint8) << 2)
            | (J["E_udara"].astype(np.uint8) << 3) | (J["E_kecil"].astype(np.uint8) << 4))
    w = J["waktu"]
    return {"bits": bits, "waktu": np.clip(w, 0, 255).astype(np.uint8), "waktu_maks": int(min(255, w.max()))}


# ---------------------------------------------------------------- menggambar satu bingkai
def _font(size: int, jenis: str = "") -> ImageFont.FreeTypeFont:
    try:
        from matplotlib import font_manager
        nama = {"": "DejaVu Sans", "b": "DejaVu Sans:bold", "m": "DejaVu Sans Mono"}[jenis]
        return ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(
            family=nama.split(":")[0], weight="bold" if jenis == "b" else "normal")), size)
    except Exception:  # noqa: BLE001
        return ImageFont.load_default(size)


FONT = {}


def _f(size, jenis=""):
    k = (size, jenis)
    if k not in FONT:
        FONT[k] = _font(size, jenis)
    return FONT[k]


def _bungkus(d: ImageDraw.ImageDraw, teks: str, font, lebar: int) -> list[str]:
    out = []
    for par in teks.split("\n"):
        baris = ""
        for kata in par.split(" "):
            coba = (baris + " " + kata).strip()
            if d.textlength(coba, font=font) <= lebar:
                baris = coba
            else:
                out.append(baris)
                baris = kata
        out.append(baris)
    return out


def _lapis(base: np.ndarray, mask: np.ndarray, rgb, a: float = .6) -> np.ndarray:
    base[mask] = base[mask] * (1 - a) + np.array(rgb, np.float32) * a
    return base


def _citra(J: dict, a: dict, p: float) -> np.ndarray:
    """Gambar 256×256×3 untuk adegan a pada kemajuan p (0..1)."""
    I = J["I"].astype(np.float32)
    im = np.repeat(I[..., None], 3, axis=2)
    k = a["kode"]
    K = J["K"]
    if k == "Otsu 1":
        t = _t_sapu(p, J["o1"]["t"])
        _lapis(im, J["I"] <= t, WARNA["gelap"], .55)
    elif k == "M1":
        im = np.repeat(np.where(J["tubuh"], 235, 25).astype(np.float32)[..., None], 3, axis=2)
    elif k == "M2":
        im = np.repeat(np.where(J["tubuh"], 150, 20).astype(np.float32)[..., None], 3, axis=2)
    elif k == "Otsu 2":
        t = _t_sapu(p, J["o2"]["t"])
        _lapis(im, (J["I"] <= t) & K, WARNA["gelap"], .55)
        im[~K] *= .35
    elif k == "M3":
        _lapis(im, J["G"], WARNA["gelap"], .6)
        im[~K] *= .35
    elif k == "M4":
        wm = max(1, int(J["waktu"].max()))
        tampak = (J["waktu"] > 0) & (J["waktu"] <= p * wm)
        _lapis(im, J["G"] & ~tampak, WARNA["gelap"], .55)
        _lapis(im, tampak, WARNA["luar"], .7)
        im[~K] *= .35
    elif k == "M5a":
        _lapis(im, J["D"] & ~J["E"], WARNA["gelap"], .35 * (1 - p) + .1)
        _lapis(im, J["E"] if p > .3 else J["D"], WARNA["kand"] if p > .3 else WARNA["gelap"], .6)
        _lapis(im, J["T"], WARNA["tepi"], .9)
        im[~K] *= .35
    elif k == "M5b":
        _lapis(im, J["E_kand"], WARNA["kand"], .6)
        _lapis(im, J["E_udara"], WARNA["udara"], .7)
        _lapis(im, J["E_kecil"], WARNA["kecil"], .7)
        _lapis(im, J["T"], WARNA["tepi"], .9)
        im[~K] *= .35
    elif k == "M5c":
        _lapis(im, J["E_kand"], WARNA["kand"], .6)
        _lapis(im, J["A"] & ~J["E_kand"], (150, 240, 180), .6 * p)
    elif k == "M6":
        _lapis(im, J["A"], WARNA["kand"], .55)
        _lapis(im, J["S"] & ~J["A"], WARNA["closing"], .85 * p)
    elif k == "M7":
        _lapis(im, J["S"] & ~J["dua"], WARNA["buang"], .7 * (1 - .7 * p))
        _lapis(im, J["dua"], WARNA["pilih"], .6)
    elif k == "M8":
        _lapis(im, J["dua"], WARNA["pilih"], .55 * (1 - p))
        _lapis(im, J["kanan"] & J["dua"], WARNA["kanan"], .6 * p)
        _lapis(im, J["kiri"] & J["dua"], WARNA["kiri"], .6 * p)
        kedip = .95 if int(p * 8) % 2 == 0 else .4
        _lapis(im, J["paru"] & ~J["dua"], WARNA["isi"], kedip)
    elif k == "Arya":
        im = np.repeat(J["I_resize"].astype(np.float32)[..., None], 3, axis=2)
        _lapis(im, J["kanan"], WARNA["kanan"], .35)
        _lapis(im, J["kiri"], WARNA["kiri"], .35)
    return np.clip(im, 0, 255).astype(np.uint8)


def _t_sapu(p: float, t_best: int) -> int:
    """Otsu mencoba SEMUA t: sapu 0..255, bingkai terakhir (p = 1) berhenti di t terbaik."""
    return t_best if p >= 1 else int(round(p * 255))


def _histo(d: ImageDraw.ImageDraw, box, hist, sb2, t, t_best):
    x, y, w, h = box
    d.rectangle([x, y, x + w, y + h], fill=(22, 27, 52))
    hm = max(float(hist.max()), 1)
    sm = max(float(np.nanmax(sb2)), 1e-9)
    for i in range(256):
        bx = x + 4 + i * (w - 8) / 256
        bh = (h - 26) * hist[i] / hm
        d.line([bx, y + h - 4, bx, y + h - 4 - bh], fill=WARNA["gelap"] if i <= t else (93, 101, 137), width=2)
    pts = [(x + 4 + i * (w - 8) / 256, y + h - 4 - (h - 26) * float(sb2[i]) / sm) for i in range(256)]
    d.line(pts, fill=(199, 155, 255), width=2)
    for tt, c in ((t_best, (63, 211, 163)), (t, (232, 64, 127))):
        tx = x + 4 + tt * (w - 8) / 256
        d.line([tx, y + 4, tx, y + h - 4], fill=c, width=2)
    d.text((x + 6, y + 2), f"histogram (batang) & σ²_B(t) (ungu)   t = {t}", font=_f(14), fill=(201, 207, 240))


def bingkai(J: dict, A: list[dict], i: int, p: float, judul_file: str = "") -> Image.Image:
    a = A[i]
    img = Image.new("RGB", (W_FRAME, H_FRAME), (15, 19, 40))
    d = ImageDraw.Draw(img)
    # gambar kiri
    sisi = int(N * SKALA)
    ox, oy = 24, 50
    cit = Image.fromarray(_citra(J, a, p)).resize((sisi, sisi), Image.NEAREST)
    img.paste(cit, (ox, oy))
    x0, x1, y0, y1 = J["kotak"]
    if a["kode"] in ("M2",):
        q = min(1.0, p / .7)
        bx0, bx1 = (1 - q) * 0 + q * x0, (1 - q) * (N - 1) + q * x1
        by0, by1 = (1 - q) * 0 + q * y0, (1 - q) * (N - 1) + q * y1
        d.rectangle([ox + bx0 * SKALA, oy + by0 * SKALA, ox + (bx1 + 1) * SKALA, oy + (by1 + 1) * SKALA], outline=WARNA["kotak"], width=3)
        if p > .7:
            mx = ox + (J["mid"] + .5) * SKALA
            d.line([mx, oy + y0 * SKALA, mx, oy + (y1 + 1) * SKALA], fill=WARNA["tengah"], width=3)
    elif a["kode"] not in ("Data", "Otsu 1", "M1"):
        d.rectangle([ox + x0 * SKALA, oy + y0 * SKALA, ox + (x1 + 1) * SKALA, oy + (y1 + 1) * SKALA], outline=WARNA["kotak"], width=2)
        if a["kode"] in ("M7", "M8"):
            mx = ox + (J["mid"] + .5) * SKALA
            d.line([mx, oy + y0 * SKALA, mx, oy + (y1 + 1) * SKALA], fill=WARNA["tengah"], width=2)
    d.text((ox, 14), "TBChestXray · animasi masking M1–M8" + (f" · {judul_file}" if judul_file else ""), font=_f(18, "b"), fill=(159, 176, 255))
    # panel kanan
    px, pw = ox + sisi + 28, W_FRAME - (ox + sisi + 28) - 24
    y = 50
    d.text((px, y), a["kode"], font=_f(40, "b"), fill=(255, 211, 77))
    y += 52
    for ln in _bungkus(d, a["judul"], _f(25, "b"), pw):
        d.text((px, y), ln, font=_f(25, "b"), fill=(240, 242, 255))
        y += 32
    y += 4
    for ln in _bungkus(d, "Data yang dipakai: " + a["data"], _f(17, "b"), pw):
        d.text((px, y), ln, font=_f(17, "b"), fill=(63, 211, 163))
        y += 23
    y += 8
    rl = []
    for ln in a["rumus"].split("\n"):
        rl += _bungkus(d, ln, _f(17, "m"), pw - 20)
    d.rectangle([px, y, px + pw, y + 14 + 24 * len(rl)], fill=(28, 34, 66), outline=(60, 70, 120))
    for j, ln in enumerate(rl):
        d.text((px + 10, y + 8 + 24 * j), ln, font=_f(17, "m"), fill=(255, 255, 255))
    y += 26 + 24 * len(rl)
    for ln in _bungkus(d, a["teks"], _f(17), pw):
        d.text((px, y), ln, font=_f(17), fill=(201, 207, 240))
        y += 24
    y += 8
    lx = px
    for c, t in a["legenda"]:
        w_ = 26 + d.textlength(t, font=_f(15))
        if lx + w_ > px + pw:
            lx, y = px, y + 24
        d.rectangle([lx, y + 3, lx + 15, y + 18], fill=tuple(c), outline=(200, 200, 200))
        d.text((lx + 21, y + 1), t, font=_f(15), fill=(201, 207, 240))
        lx += w_ + 14
    if a["kode"] in ("Otsu 1", "Otsu 2"):
        o = J["o1"] if a["kode"] == "Otsu 1" else J["o2"]
        _histo(d, (px, H_FRAME - 210, pw, 140), o["hist"], o["sigma_b2"], _t_sapu(p, o["t"]), o["t"])
    # pita kemajuan
    kode = [b["kode"] for b in A]
    cw = (W_FRAME - 48) / len(kode)
    for j, kk in enumerate(kode):
        cx = 24 + j * cw
        on = j == i
        d.rounded_rectangle([cx + 2, H_FRAME - 44, cx + cw - 2, H_FRAME - 14], radius=6,
                            fill=(255, 211, 77) if on else ((48, 58, 104) if j < i else (28, 34, 66)))
        tw = d.textlength(kk, font=_f(14, "b"))
        d.text((cx + (cw - tw) / 2, H_FRAME - 38), kk, font=_f(14, "b"), fill=(20, 20, 20) if on else (201, 207, 240))
    return img


def bingkai_semua(J: dict, judul_file: str = "", tahan_ms: int = 4500) -> list[tuple[Image.Image, int]]:
    """Daftar (gambar, lama tampil ms). Adegan bergerak: 16 langkah @ 100 ms lalu ditahan."""
    A = adegan(J)
    out = []
    for i, a in enumerate(A):
        if a["jenis"] == "diam":
            out.append((bingkai(J, A, i, 1.0, judul_file), tahan_ms))
        else:
            n = 16
            for s in range(n):
                out.append((bingkai(J, A, i, s / n, judul_file), 100))
            out.append((bingkai(J, A, i, 1.0, judul_file), tahan_ms))
    return out


# ---------------------------------------------------------------- simpan
def ke_gif(frames, lebar: int = 960) -> bytes:
    ims = []
    for im, _ in frames:
        im = im.resize((lebar, int(lebar * H_FRAME / W_FRAME)), Image.LANCZOS) if lebar != W_FRAME else im
        ims.append(im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    buf = io.BytesIO()
    ims[0].save(buf, format="GIF", save_all=True, append_images=ims[1:], duration=[ms for _, ms in frames], loop=0, optimize=True)
    return buf.getvalue()


def cari_ffmpeg() -> str | None:
    """ffmpeg untuk MP4 H.264 (kecil, bisa diputar di browser, PowerPoint, HP). Opsional:
    variabel lingkungan FFMPEG_BINARY, paket imageio-ffmpeg, atau ffmpeg di PATH."""
    if os.environ.get("FFMPEG_BINARY") and Path(os.environ["FFMPEG_BINARY"]).exists():
        return os.environ["FFMPEG_BINARY"]
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return shutil.which("ffmpeg")


def _ulang(frames):
    """Lama tampil (ms) diubah jadi bingkai berulang pada FPS tetap."""
    for im, ms in frames:
        yield im, max(1, round(ms * FPS / 1000))


def ke_mp4(frames, path: str | Path) -> str | None:
    """Tulis MP4. Kembalian: 'h264' (diputar di mana saja), 'mp4v' (cadangan OpenCV: VLC/Windows/PowerPoint), atau None."""
    path = Path(path)
    ff = cari_ffmpeg()
    if ff:
        cmd = [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W_FRAME}x{H_FRAME}", "-r", str(FPS),
               "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-preset", "veryfast", "-movflags", "+faststart", str(path)]
        try:
            pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            for im, k in _ulang(frames):
                b = im.tobytes()
                for _ in range(k):
                    pr.stdin.write(b)
            pr.stdin.close()
            if pr.wait() == 0 and path.exists() and path.stat().st_size > 0:
                return "h264"
        except Exception:  # noqa: BLE001
            pass
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W_FRAME, H_FRAME))
    if not vw.isOpened():
        return None
    for im, k in _ulang(frames):
        bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
        for _ in range(k):
            vw.write(bgr)
    vw.release()
    return "mp4v" if path.exists() and path.stat().st_size > 0 else None


def mp4_bytes(frames) -> tuple[bytes | None, str | None]:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "a.mp4"
        jenis = ke_mp4(frames, p)
        return (p.read_bytes() if jenis else None), jenis


def poster(J: dict, judul_file: str = "", kolom: int = 4, sisi: int = 300) -> Image.Image:
    """Ilustrasi semua adegan dalam satu gambar (untuk PowerPoint/cetak). Gambar sama dengan animasi pada p = 1."""
    A = adegan(J)
    baris = -(-len(A) // kolom)
    cap = 92
    W, H = kolom * (sisi + 16) + 16, 64 + baris * (sisi + cap + 16)
    img = Image.new("RGB", (W, H), (15, 19, 40))
    d = ImageDraw.Draw(img)
    d.text((16, 14), "TBChestXray · ilustrasi masking M1–M8" + (f" · {judul_file}" if judul_file else ""), font=_f(26, "b"), fill=(159, 176, 255))
    s = sisi / N
    for i, a in enumerate(A):
        cx, cy = 16 + (i % kolom) * (sisi + 16), 64 + (i // kolom) * (sisi + cap + 16)
        img.paste(Image.fromarray(_citra(J, a, 1.0)).resize((sisi, sisi), Image.NEAREST), (cx, cy))
        if a["kode"] not in ("Data", "Otsu 1", "M1", "Arya"):
            x0, x1, y0, y1 = J["kotak"]
            d.rectangle([cx + x0 * s, cy + y0 * s, cx + (x1 + 1) * s, cy + (y1 + 1) * s], outline=WARNA["kotak"], width=2)
            if a["kode"] in ("M2", "M7", "M8"):
                mx = cx + (J["mid"] + .5) * s
                d.line([mx, cy + y0 * s, mx, cy + (y1 + 1) * s], fill=WARNA["tengah"], width=2)
        y = cy + sisi + 4
        for ln in _bungkus(d, f"{i + 1}. {a['judul']}", _f(15, "b"), sisi)[:2]:
            d.text((cx, y), ln, font=_f(15, "b"), fill=(240, 242, 255))
            y += 19
        for ln in _bungkus(d, "data: " + a["data"], _f(13), sisi)[:3]:
            d.text((cx, y), ln, font=_f(13), fill=(63, 211, 163))
            y += 16
    return img
