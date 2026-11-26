"""Tahap 1 -> 2 -> 3 untuk SATU citra. Dipakai pipeline (paralel), demo HTML, dan aplikasi uji,
jadi angka di semua tempat dijamin sama."""
from __future__ import annotations

import numpy as np

from .tahap1_praproses import baca_abu, praproses
from .tahap2_segmentasi import segmentasi
from .tahap3_fitur import FEATURE_NAMES, fitur


def proses_lengkap(gray: np.ndarray) -> dict:
    pre = praproses(gray)                                   # Afif
    seg = segmentasi(pre["halus"], tanpa_halus=pre["clahe"])  # Ridlo
    if seg["kanan"].any() and seg["kiri"].any():
        feats, extra = fitur(pre["resize"], seg)              # Arya: fitur dari citra resize (sebelum CLAHE)
    else:
        feats, extra = {f: np.nan for f in FEATURE_NAMES}, {}
    return {"pre": pre, "seg": seg, "fitur": feats, "extra": extra}


def proses_path(path: str) -> dict:
    """Dipanggil paralel. Error satu citra dicatat, tidak menghentikan semuanya."""
    try:
        gray, _ = baca_abu(path)
        r = proses_lengkap(gray)
        s = r["seg"]
        return {"ok": True, "fitur": r["fitur"], "seg_ok": s["ok"], "alasan_seg": s["alasan"],
                "luas_paru": s["luas_paru"], "otsu1_t": s["toraks"]["otsu"]["t"], "otsu2_t": s["otsu"]["t"]}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
