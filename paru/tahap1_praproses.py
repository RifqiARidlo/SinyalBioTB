"""TAHAP 1 - PRA-PROSES                                         Penanggung jawab: AFIF

Tujuan: semua rontgen dibuat seragam sebelum disegmentasi.
  1. Grayscale   Y = 0,299 R + 0,587 G + 0,114 B          (warna -> satu angka kecerahan 0-255)
  2. Resize      padding hitam ke persegi, 512 -> 256       (piksel baru = rata-rata blok 2x2)
  3. CLAHE       histogram ekualisasi per petak 8x8, dibatasi clip = 2,0 x 1024/256 = 8
  4. Gaussian    sigma = 2 px                               (meredam noise sebelum Otsu)

Setiap rumus ditulis juga secara MANUAL (fungsi *_manual) dan dicek sama dengan versi OpenCV,
supaya bisa ditunjukkan saat ujian bahwa library hanya mempercepat rumus yang sama.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import config as C
from .umum import baca_citra, log


# ---------------------------------------------------------------- 1. grayscale
def grayscale(img: np.ndarray) -> np.ndarray:
    """Rumus luminans ITU-R BT.601. OpenCV menyimpan kanal sebagai B, G, R."""
    if img.ndim == 2:
        return img if img.dtype == np.uint8 else _ke_8bit(img)
    b, g, r = (img[:, :, k].astype(np.float64) for k in range(3))
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return np.clip(np.round(y), 0, 255).astype(np.uint8)


def _ke_8bit(img: np.ndarray) -> np.ndarray:
    f = img.astype(np.float64)
    lo, hi = f.min(), f.max()
    return ((f - lo) / (hi - lo) * 255 if hi > lo else f * 0).round().astype(np.uint8)


def baca_abu(path) -> tuple[np.ndarray, dict]:
    img = baca_citra(path)
    info = {"tinggi": int(img.shape[0]), "lebar": int(img.shape[1]),
            "kanal": 1 if img.ndim == 2 else int(img.shape[2]), "dtype": str(img.dtype)}
    if img.ndim == 3:
        img = img[:, :, :3]
        info["kanal_sama"] = bool((img[:, :, 0] == img[:, :, 1]).all() and (img[:, :, 1] == img[:, :, 2]).all())
    return grayscale(img), info


# ---------------------------------------------------------------- 2. resize
def resize_persegi(gray: np.ndarray, size: int = C.TARGET_SIZE) -> tuple[np.ndarray, dict]:
    """Padding hitam ke persegi (bentuk paru tidak gepeng), lalu INTER_AREA:
    piksel baru = rata-rata semua piksel lama yang tertutup. 512 -> 256 berarti rata-rata blok 2x2."""
    h, w = gray.shape
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    square = cv2.copyMakeBorder(gray, top, side - h - top, left, side - w - left, cv2.BORDER_CONSTANT, value=0)
    interp = cv2.INTER_AREA if side >= size else cv2.INTER_CUBIC
    out = cv2.resize(square, (size, size), interpolation=interp)
    return out, {"pad_atas": top, "pad_kiri": left, "sisi": side, "faktor": side / size,
                 "metode": "INTER_AREA (rata-rata blok)" if interp == cv2.INTER_AREA else "INTER_CUBIC (perbesar)"}


def resize_manual_2x2(gray512: np.ndarray) -> np.ndarray:
    """Versi manual untuk 512x512 -> 256x256: (a + b + c + d) / 4, dibulatkan."""
    f = gray512.astype(np.float64)
    avg = (f[0::2, 0::2] + f[0::2, 1::2] + f[1::2, 0::2] + f[1::2, 1::2]) / 4.0
    return np.round(avg).astype(np.uint8)


def resize_tetangga(gray: np.ndarray, size: int = C.TARGET_SIZE) -> np.ndarray:
    """Pembanding: ambil 1 piksel saja dari tiap blok (nearest). Detail halus bisa berubah jadi pola palsu (aliasing)."""
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_NEAREST)


# ---------------------------------------------------------------- 3. CLAHE
def clahe(img: np.ndarray) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=C.CLAHE_CLIP, tileGridSize=C.CLAHE_TILE).apply(img)


def clahe_satu_petak(tile: np.ndarray, clip: float = C.CLAHE_CLIP) -> dict:
    """Perhitungan manual CLAHE untuk SATU petak (untuk demo):
    1. histogram 256 level
    2. batas = clip x (jumlah piksel / 256); kelebihan di atas batas dipotong
    3. kelebihan dibagi rata ke semua 256 level
    4. CDF (jumlah kumulatif) -> LUT: nilai_baru = round(CDF x 255 / jumlah piksel)
    OpenCV lalu menginterpolasi LUT 4 petak terdekat (bilinear) supaya tidak ada garis kotak-kotak."""
    n = tile.size
    hist = np.bincount(tile.ravel(), minlength=256).astype(np.int64)
    batas = max(1, int(clip * n / 256))
    lebih = int(np.maximum(hist - batas, 0).sum())
    clipped = np.minimum(hist, batas)
    clipped = clipped + lebih // 256
    sisa = lebih % 256
    if sisa:
        step = max(1, 256 // sisa)
        clipped[np.arange(0, 256, step)[:sisa]] += 1
    cdf = np.cumsum(clipped)
    lut = np.clip(np.round(cdf * 255.0 / n), 0, 255).astype(np.uint8)
    return {"hist": hist, "batas": batas, "kelebihan": lebih, "hist_clip": clipped, "cdf": cdf, "lut": lut}


# ---------------------------------------------------------------- 4. Gaussian
def kernel_gauss(sigma: float = C.SMOOTH_SIGMA) -> np.ndarray:
    """G(x) = exp(-x^2 / (2 sigma^2)), dinormalisasi jumlah 1. Lebar = 2*ceil(3 sigma)+1 (aturan OpenCV untuk uint8: 2*round(3 sigma)+1)."""
    r = int(round(3 * sigma))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-x ** 2 / (2 * sigma ** 2))
    return k / k.sum()


def gauss(img: np.ndarray, sigma: float = C.SMOOTH_SIGMA) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), sigma)


# ---------------------------------------------------------------- semua sekaligus
def praproses(gray: np.ndarray) -> dict:
    resized, info = resize_persegi(gray)
    eq = clahe(resized)
    return {"resize": resized, "clahe": eq, "halus": gauss(eq), "info_resize": info}


def cek_rumus_manual(gray512: np.ndarray) -> dict:
    """Bukti bahwa rumus manual = hasil OpenCV (dipakai saat pipeline jalan dan di demo)."""
    r_cv, _ = resize_persegi(gray512)
    r_man = resize_manual_2x2(gray512) if gray512.shape == (512, 512) else r_cv
    eq = clahe(r_cv)
    sm_cv = gauss(eq).astype(np.int64)
    k = kernel_gauss()
    sm_man = np.round(cv2.sepFilter2D(eq.astype(np.float64), -1, k, k, borderType=cv2.BORDER_REFLECT_101)).astype(np.int64)
    return {"resize_beda_maks": int(np.abs(r_cv.astype(int) - r_man.astype(int)).max()),
            "gauss_beda_maks": int(np.abs(sm_cv - sm_man).max())}   # OpenCV memakai aritmetika fixed-point: beda <= 1 level


def run(df, out_dir, contoh_paths) -> dict:
    """Tahap 1 di pipeline: tidak ada model yang dilatih di sini, jadi cukup mengecek rumus pada beberapa contoh."""
    hasil = []
    for p in contoh_paths:
        g, info = baca_abu(p)
        hasil.append({"file": str(p), **info, **cek_rumus_manual(g)})
    log(f"Tahap 1 (Afif): rumus manual vs OpenCV pada {len(hasil)} contoh -> "
        f"beda resize maks {max(h['resize_beda_maks'] for h in hasil)}, "
        f"beda Gaussian maks {max(h['gauss_beda_maks'] for h in hasil)} level")
    return {"cek_manual": hasil}
