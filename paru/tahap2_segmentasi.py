"""TAHAP 2 - SEGMENTASI PARU DENGAN OTSU                       Penanggung jawab: RIDLO

Tujuan: menemukan area paru utuh (kanan + kiri) supaya fitur hanya dihitung dari paru,
bukan dari tulang, jantung, label huruf, atau latar hitam.

  1. Otsu 1 pada seluruh citra halus  -> tubuh (terang) vs latar (gelap)
     profil kolom/baris tubuh          -> KOTAK TORAKS; kolom paling terang di tengah -> GARIS TENGAH
  2. Otsu 2 di DALAM kotak             -> piksel <= t = gelap (kandidat paru)
     sigma_B^2(t) = w0(t) * w1(t) * (mu0(t) - mu1(t))^2 ; t terbaik = argmax
  3. Kupas tepi: dari tiap sisi kotak berjalan ke dalam; piksel gelap sebelum menabrak dinding dada (terang)
     = udara/jaringan lunak di luar paru, dibuang. Lalu erosi kecil dan buang sisa komponen yang menempel di tepi kotak
  4. Closing (sambung potongan paru yang terpisah iga), ambil 1 komponen terbesar per sisi garis tengah
  5. Isi lubang: bercak TB yang terang di dalam paru ikut dihitung sebagai paru
  QC: harus 2 paru dan luas 8-55% citra. Citra yang gagal TIDAK dipakai untuk melatih/menilai model
      (jumlahnya dilaporkan per kelas supaya terlihat apakah kegagalan berat sebelah).
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from . import config as C
from .umum import log


# ---------------------------------------------------------------- Otsu (ditulis eksplisit)
def otsu(values: np.ndarray) -> dict:
    """Coba semua t = 0..255. Kelas 0 = piksel <= t, kelas 1 = piksel > t.
    w0 = proporsi kelas 0, mu0 = rata-rata kelas 0 (sama untuk kelas 1).
    sigma_B^2 = w0 * w1 * (mu0 - mu1)^2. t dengan sigma_B^2 terbesar = pemisah paling bersih."""
    hist = np.bincount(np.asarray(values, dtype=np.uint8).ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    lv = np.arange(256, dtype=np.float64)
    w0 = np.cumsum(p)
    w1 = 1.0 - w0
    cm = np.cumsum(p * lv)
    with np.errstate(divide="ignore", invalid="ignore"):
        mu0 = cm / w0
        mu1 = (cm[-1] - cm) / w1
        sb2 = np.nan_to_num(w0 * w1 * (mu0 - mu1) ** 2)
    t = int(np.argmax(sb2))
    st2 = float(((lv - cm[-1]) ** 2 * p).sum())
    return {"t": t, "hist": hist, "sigma_b2": sb2, "w0": float(w0[t]), "w1": float(w1[t]),
            "mu0": float(mu0[t]), "mu1": float(mu1[t]), "sigma_total2": st2,
            "eta": float(sb2[t] / st2) if st2 > 0 else 0.0}


def _label(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Beri nomor tiap komponen terhubung (8 tetangga)."""
    return ndi.label(mask, structure=np.ones((3, 3)))


def _lingkaran(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _first_last(profile: np.ndarray, thr: float, n: int) -> tuple[int, int]:
    idx = np.where(profile > thr)[0]
    return (int(idx[0]), int(idx[-1])) if idx.size else (0, n - 1)


# ---------------------------------------------------------------- batas toraks
def batas_toraks(halus: np.ndarray) -> dict:
    h, w = halus.shape
    o = otsu(halus)
    tubuh = halus > o["t"]
    col, row = tubuh.mean(axis=0), tubuh.mean(axis=1)
    x0, x1 = _first_last(col, C.PROFILE_THRESHOLD, w)
    y0, y1 = _first_last(row, C.PROFILE_THRESHOLD, h)
    col_int = ndi.uniform_filter1d(halus[y0:y1 + 1, x0:x1 + 1].astype(np.float64).mean(axis=0), 9)
    lo, hi = int(C.MIDLINE_SEARCH[0] * (x1 - x0)), int(C.MIDLINE_SEARCH[1] * (x1 - x0))
    mid = x0 + lo + int(np.argmax(col_int[lo:max(hi, lo + 1)]))
    return {"otsu": o, "tubuh": tubuh, "profil_kolom": col, "profil_baris": row,
            "kotak": (x0, x1, y0, y1), "garis_tengah": mid, "intensitas_kolom": col_int, "cari": (x0 + lo, x0 + hi)}


# ---------------------------------------------------------------- kupas tepi
def kupas_tepi(gelap: np.ndarray, kotak: tuple[int, int, int, int]) -> np.ndarray:
    """Dari tepi kiri, kanan, atas, dan bawah kotak, berjalan lurus ke dalam baris demi baris (kolom demi kolom).
    Selama piksel masih gelap, piksel itu ditandai 'luar'. Berhenti saat bertemu piksel terang (dinding dada, lengan).
    Paru selalu dikelilingi dinding dada yang terang, jadi tidak ikut terkupas.
    Pengaman: dari atas/bawah, lintasan gelap yang lebih panjang dari KUPAS_MAKS_ATAS_BAWAH x tinggi kotak dianggap paru yang
    menyentuh tepi foto (foto terpotong rapat), jadi tidak dikupas."""
    x0, x1, y0, y1 = kotak
    g = gelap[y0:y1 + 1, x0:x1 + 1].astype(np.uint8)
    hh, ww = g.shape
    b = C.KUPAS_BINGKAI                                       # garis/label putih tipis di pinggir foto diabaikan
    g_jalan = g.copy()
    g_jalan[:b, :] = g_jalan[-b:, :] = 1
    g_jalan[:, :b] = g_jalan[:, -b:] = 1

    def jalan(arr, axis, maks):
        run = np.cumprod(arr, axis=axis)                       # 1 sampai ketemu piksel terang pertama
        panjang = run.sum(axis=axis, keepdims=True)            # panjang lintasan gelap dari tepi
        return (run > 0) & (panjang <= maks)

    mw, mh = ww, C.KUPAS_MAKS_ATAS_BAWAH * hh                # kiri/kanan tanpa batas; atas/bawah dibatasi
    luar = (jalan(g_jalan, 1, mw) | jalan(g_jalan[:, ::-1], 1, mw)[:, ::-1]
            | jalan(g_jalan, 0, mh) | jalan(g_jalan[::-1], 0, mh)[::-1])
    out = np.zeros_like(gelap, dtype=bool)
    out[y0:y1 + 1, x0:x1 + 1] = luar & (g > 0)
    return out


# ---------------------------------------------------------------- segmentasi
def segmentasi(halus: np.ndarray, tanpa_halus: np.ndarray | None = None) -> dict:
    h, w = halus.shape
    n_px = h * w

    # 1. batas toraks (Otsu 1)
    bt = batas_toraks(halus)
    x0, x1, y0, y1 = bt["kotak"]
    mid = bt["garis_tengah"]
    kotak = np.zeros((h, w), bool)
    kotak[y0:y1 + 1, x0:x1 + 1] = True

    # 2. Otsu 2 di dalam kotak
    o2 = otsu(halus[kotak])
    gelap = (halus <= o2["t"]) & kotak
    n_gelap = _label(gelap)[1]
    n_tanpa_halus = None                                # pembanding: langkah yang sama TANPA Gaussian
    if tanpa_halus is not None:
        n_tanpa_halus = int(_label((tanpa_halus <= otsu(tanpa_halus[kotak])["t"]) & kotak)[1])

    # 3a. kupas tepi: dari tiap sisi kotak berjalan ke dalam; selama masih gelap = udara/jaringan di luar dinding dada
    luar_tepi = kupas_tepi(gelap, bt["kotak"])
    gelap_dalam = gelap & ~luar_tepi

    # 3b. buang udara luar yang tersisa: komponen yang menempel panjang di tepi kotak
    se_e = _lingkaran(C.ERODE_RADIUS)
    lab, n = _label(cv2.erode(gelap_dalam.astype(np.uint8), se_e) > 0)
    tepi = kotak & ~(cv2.erode(kotak.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    udara_ids, paru_ids = [], []
    for k in range(1, n + 1):
        m = lab == k
        area = int(m.sum())
        if area < 20:
            continue
        kontak = int((m & tepi).sum())
        (udara_ids if kontak > C.AIR_CONTACT_RATIO * np.sqrt(area) else paru_ids).append(k)
    udara = ((cv2.dilate(np.isin(lab, udara_ids).astype(np.uint8), se_e) > 0) & gelap_dalam) | luar_tepi
    tanpa_udara = (cv2.dilate(np.isin(lab, paru_ids).astype(np.uint8), se_e) > 0) & gelap_dalam

    # 4. closing, lalu satu komponen terbesar di tiap sisi garis tengah
    tersambung = (cv2.morphologyEx(tanpa_udara.astype(np.uint8), cv2.MORPH_CLOSE, _lingkaran(C.CLOSE_RADIUS)) > 0) & kotak
    labc, nc = _label(tersambung)
    terbaik = {"kanan": (0, 0), "kiri": (0, 0)}       # sisi -> (luas, id)
    for k in range(1, nc + 1):
        m = labc == k
        area = int(m.sum())
        cy, cx = ndi.center_of_mass(m)
        if area < C.MIN_LUNG_FRACTION * n_px or not (C.LUNG_Y_RANGE[0] * h <= cy <= C.LUNG_Y_RANGE[1] * h):
            continue
        sisi = "kanan" if cx < mid else "kiri"        # kiri gambar = paru KANAN pasien (konvensi foto PA)
        terbaik[sisi] = max(terbaik[sisi], (area, k))
    dua_terbesar = np.isin(labc, [k for _, k in terbaik.values() if k > 0])

    # 5. isi lubang per paru
    kanan = ndi.binary_fill_holes(labc == terbaik["kanan"][1]) if terbaik["kanan"][1] else np.zeros((h, w), bool)
    kiri = ndi.binary_fill_holes(labc == terbaik["kiri"][1]) if terbaik["kiri"][1] else np.zeros((h, w), bool)
    paru = kanan | kiri

    # QC
    n_paru = int(kanan.any()) + int(kiri.any())
    luas = float(paru.sum() / n_px)
    alasan = []
    if n_paru < 2:
        alasan.append(f"hanya {n_paru} paru terdeteksi")
    elif not (C.LUNG_AREA_RANGE[0] <= luas <= C.LUNG_AREA_RANGE[1]):
        alasan.append(f"luas paru {luas:.0%} di luar {C.LUNG_AREA_RANGE[0]:.0%}-{C.LUNG_AREA_RANGE[1]:.0%}")
    return {"toraks": bt, "kotak": kotak, "otsu": o2, "gelap": gelap, "udara": udara,
            "tanpa_udara": tanpa_udara, "tersambung": tersambung, "dua_terbesar": dua_terbesar,
            "kanan": kanan, "kiri": kiri, "paru": paru, "ok": not alasan, "alasan": "; ".join(alasan),
            "n_komponen": {"tanpa_halus": n_tanpa_halus, "gelap": int(n_gelap), "udara": len(udara_ids),
                           "kandidat": len(paru_ids), "paru": n_paru},
            "luas_paru": luas}


def ringkas_qc(df: pd.DataFrame) -> pd.DataFrame:
    """Berapa citra yang segmentasinya gagal, per kelas dan per sumber."""
    g = df.groupby(["kelas", "sumber"]).agg(jumlah=("seg_ok", "size"), berhasil=("seg_ok", "sum")).reset_index()
    tot = df.groupby("kelas").agg(jumlah=("seg_ok", "size"), berhasil=("seg_ok", "sum")).reset_index()
    tot["sumber"] = "SEMUA"
    g = pd.concat([g, tot], ignore_index=True)
    g["gagal"] = g["jumlah"] - g["berhasil"]
    g["persen_berhasil"] = (g["berhasil"] / g["jumlah"] * 100).round(1)
    return g


def run(df: pd.DataFrame, out_dir) -> pd.DataFrame:
    qc = ringkas_qc(df)
    qc.to_csv(out_dir / "qc_segmentasi.csv", index=False)
    gagal = df[~df["seg_ok"]][["file", "kelas", "sumber", "bagian", "alasan_seg", "luas_paru"]]
    gagal.to_csv(out_dir / "segmentasi_gagal.csv", index=False)
    for _, r in qc[qc["sumber"] == "SEMUA"].iterrows():
        log(f"Tahap 2 (Ridlo): {r['kelas']}: {r['berhasil']}/{r['jumlah']} berhasil ({r['persen_berhasil']}%)")
    return qc
