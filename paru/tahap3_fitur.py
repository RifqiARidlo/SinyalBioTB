"""TAHAP 3 - EKSTRAKSI FITUR                                    Penanggung jawab: ARYA

Tujuan: mengubah paru (ribuan piksel) menjadi 12 angka yang bisa dibaca model.

PENTING: fitur diambil dari citra RESIZE (sebelum CLAHE). CLAHE dan Gaussian hanya membantu Otsu
menemukan paru; CLAHE meratakan kecerahan per petak sehingga paru yang memutih karena TB bisa
terlihat "normal" lagi. Masker paru dari tahap 2 ditempelkan ke citra resize.

  z-score toraks  z = (piksel - rata2_toraks) / sd_toraks
                  rata2 & sd dari kotak toraks citra itu sendiri -> foto terang/gelap tidak berpengaruh,
                  tetapi paru yang lebih putih DARIPADA tubuhnya tetap terlihat.
  Per paru (kanan dan kiri), 5 fitur:
    median        nilai tengah z di paru                   paru lebih putih/opak -> naik
    std           simpangan baku kecerahan (0-255)         paru belang (bercak, kavitas) -> naik
    glcm_homogen  sum P(i,j) / (1 + (i-j)^2)               tetangga mirip (tekstur halus) -> naik
                  GLCM: level = piksel // 8 (32 level), jarak 1 px, 4 arah, hanya pasangan di dalam paru
    kasar_lokal   persentil 90 dari simpangan baku jendela 7x7 (dibagi sd_toraks)
                                                           ada bercak/nodul/kavitas kecil -> naik
    luas          luas paru / luas kotak toraks            paru menyusut / bagian paru tertutup bercak -> turun
  Asimetri, 2 fitur (TB sering hanya di satu sisi):
    asim_luas     |kanan_luas - kiri_luas|
    asim_median   |kanan_median - kiri_median|
  Total 5 x 2 + 2 = 12 fitur.

Kenapa 12 fitur ini? Dipilih dari 15 kandidat sederhana dengan cross-validation di DATA LATIH saja
(data uji tidak dipakai memilih), tanpa membagi paru menjadi zona.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix

from . import config as C
from .umum import log

REGION_FEATURES = ("median", "std", "glcm_homogen", "kasar_lokal", "luas")
FEATURE_NAMES = ([f"kanan_{f}" for f in REGION_FEATURES] + [f"kiri_{f}" for f in REGION_FEATURES]
                 + ["asim_luas", "asim_median"])

ARTI = {
    "median": "nilai tengah kecerahan dibanding toraks (z); tinggi = paru lebih putih/opak",
    "std": "sebaran kecerahan (0-255); besar = paru belang (bercak, kavitas)",
    "glcm_homogen": "kemiripan piksel bertetangga; tinggi = tekstur halus/rata",
    "kasar_lokal": "kekasaran lokal (std jendela 7x7, persentil 90); tinggi = ada bercak kecil",
    "luas": "luas paru dibanding kotak toraks; kecil = paru menyusut atau tertutup bercak",
}


def arti_fitur(name: str) -> str:
    side, feat = name.split("_", 1)
    prefix = {"kanan": "paru kanan: ", "kiri": "paru kiri: ", "asim": "selisih |kanan − kiri|: "}[side]
    return prefix + ARTI[feat]


# ---------------------------------------------------------------- z-score relatif toraks
def zscore_toraks(img: np.ndarray, kotak: np.ndarray) -> tuple[np.ndarray, float, float]:
    v = img[kotak].astype(np.float64)
    mu = float(v.mean())
    sd = float(v.std()) if v.std() > 1e-6 else 1.0
    return (img.astype(np.float64) - mu) / sd, mu, sd


# ---------------------------------------------------------------- GLCM
def sifat_glcm(P: np.ndarray) -> dict:
    """P sudah dinormalisasi (jumlah 1). Kontras ikut dihitung untuk penjelasan (tidak dipakai model)."""
    L = P.shape[0]
    i, j = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    return {"glcm_kontras": float(((i - j) ** 2 * P).sum()),
            "glcm_homogen": float((P / (1.0 + (i - j) ** 2)).sum())}


def glcm_region(img: np.ndarray, region: np.ndarray) -> tuple[dict, np.ndarray]:
    """GLCM jarak 1 px, 4 arah (0, 45, 90, 135 derajat), simetris, hanya pasangan yang KEDUANYA di dalam paru.
    Trik: level 0 dicadangkan untuk 'luar paru', lalu baris/kolom 0 dibuang dari matriks."""
    q = (img // (256 // C.GLCM_LEVELS)).astype(np.uint8) + 1
    q[~region] = 0
    g = graycomatrix(q, [1], np.deg2rad([0, 45, 90, 135]), levels=C.GLCM_LEVELS + 1, symmetric=True)[1:, 1:, 0, :]
    g = g.astype(np.float64)
    g /= np.maximum(g.sum(axis=(0, 1), keepdims=True), 1)
    per_arah = [sifat_glcm(g[:, :, a]) for a in range(g.shape[2])]
    return {k: float(np.mean([d[k] for d in per_arah])) for k in per_arah[0]}, g.mean(axis=2)


def glcm_manual(mat: np.ndarray, levels: int) -> dict:
    """Contoh kecil untuk ujian: GLCM arah 0 derajat (tetangga kanan) dengan dua loop biasa."""
    G = np.zeros((levels, levels), dtype=np.int64)
    h, w = mat.shape
    for y in range(h):
        for x in range(w - 1):
            a, b = int(mat[y, x]), int(mat[y, x + 1])
            G[a, b] += 1
            G[b, a] += 1                         # simetris: pasangan (a,b) dan (b,a)
    P = G / G.sum()
    return {"G": G, "P": P, **sifat_glcm(P)}


# ---------------------------------------------------------------- kekasaran lokal
def peta_kasar(img: np.ndarray, sd_toraks: float) -> np.ndarray:
    """Simpangan baku di jendela 7x7 untuk setiap piksel: sqrt(E[x^2] - E[x]^2), dibagi sd toraks."""
    f = img.astype(np.float64)
    m = cv2.blur(f, (C.LOCAL_WIN, C.LOCAL_WIN))
    m2 = cv2.blur(f * f, (C.LOCAL_WIN, C.LOCAL_WIN))
    return np.sqrt(np.maximum(m2 - m * m, 0)) / sd_toraks


# ---------------------------------------------------------------- semua fitur satu citra
def fitur(img: np.ndarray, seg: dict) -> tuple[dict, dict]:
    """img = citra RESIZE 256x256 (sebelum CLAHE); seg = hasil tahap 2."""
    kotak = seg["kotak"]
    z, mu, sd = zscore_toraks(img, kotak)
    kasar = peta_kasar(img, sd)
    luas_kotak = float(kotak.sum())
    feats, extra = {}, {"mu_toraks": mu, "sd_toraks": sd, "z": z, "kasar": kasar, "glcm": {}, "kontras": {}}
    for side in ("kanan", "kiri"):
        reg = seg[side]
        g, gm = glcm_region(img, reg)
        extra["glcm"][side] = gm
        extra["kontras"][side] = g["glcm_kontras"]
        vals = {"median": float(np.median(z[reg])), "std": float(img[reg].astype(np.float64).std()),
                "glcm_homogen": g["glcm_homogen"], "kasar_lokal": float(np.percentile(kasar[reg], 90)),
                "luas": float(reg.sum() / luas_kotak)}
        for k in REGION_FEATURES:
            feats[f"{side}_{k}"] = vals[k]
    feats["asim_luas"] = abs(feats["kanan_luas"] - feats["kiri_luas"])
    feats["asim_median"] = abs(feats["kanan_median"] - feats["kiri_median"])
    return feats, extra


# ---------------------------------------------------------------- tahap 3 di pipeline
def statistik_kelas(df: pd.DataFrame) -> pd.DataFrame:
    """Kuartil tiap fitur per kelas (untuk boxplot) + AUC satu fitur (seberapa jauh TB terpisah dari Normal)."""
    from .tahap5_evaluasi import auc_rank
    rows = []
    for f in FEATURE_NAMES:
        r = {"fitur": f, "arti": arti_fitur(f)}
        for lab, name in ((1, "TB"), (0, "Normal")):
            v = df.loc[df["label"] == lab, f].to_numpy()
            q = np.percentile(v, [5, 25, 50, 75, 95])
            r.update({f"{name}_p5": q[0], f"{name}_q1": q[1], f"{name}_median": q[2], f"{name}_q3": q[3],
                      f"{name}_p95": q[4], f"{name}_mean": v.mean()})
        r["auc_satu_fitur"] = auc_rank(df["label"].to_numpy(), df[f].to_numpy())
        rows.append(r)
    return pd.DataFrame(rows)


def run(df: pd.DataFrame, out_dir) -> pd.DataFrame:
    latih = df[(df["bagian"] == "latih") & df["seg_ok"]]
    st = statistik_kelas(latih)
    st.to_csv(out_dir / "statistik_fitur_latih.csv", index=False)
    top = st.assign(jarak=(st["auc_satu_fitur"] - 0.5).abs()).sort_values("jarak", ascending=False).head(3)
    log("Tahap 3 (Arya): fitur paling memisahkan di data latih: "
        + ", ".join(f"{r.fitur} (AUC {r.auc_satu_fitur:.2f})" for r in top.itertuples()))
    return st
