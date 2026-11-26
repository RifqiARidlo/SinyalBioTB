"""Alat bersama semua tahap: log, pemrosesan paralel, simpan JSON, membaca citra."""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

_LOG_FILE: Path | None = None

FOLDER = {0: "0_data", 1: "1_praproses", 2: "2_segmentasi", 3: "3_fitur", 4: "4_model", 5: "5_evaluasi"}


def set_log_file(path: Path) -> None:
    global _LOG_FILE
    _LOG_FILE = path
    path.parent.mkdir(parents=True, exist_ok=True)


def log(message: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    print(line, flush=True)
    if _LOG_FILE is not None:
        with open(_LOG_FILE, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def folder(out_root: Path, tahap: int) -> Path:
    p = Path(out_root) / FOLDER[tahap]
    p.mkdir(parents=True, exist_ok=True)
    return p


def butuh(path: Path, tahap: int) -> Path:
    if not path.exists():
        raise SystemExit(f"File {path} belum ada. Jalankan tahap {tahap} dulu.")
    return path


def default_workers() -> int:
    return max(1, (os.cpu_count() or 2) - 1)


def parallel_map(func, items, workers: int, desc: str, chunksize: int = 8) -> list:
    """func(item) untuk semua item, paralel, urutan hasil = urutan input."""
    items = list(items)
    out = [None] * len(items)
    if workers <= 1:
        it = map(func, items)
        pool = None
    else:
        pool = ProcessPoolExecutor(max_workers=workers)
        it = pool.map(func, items, chunksize=chunksize)
    try:
        for i, r in enumerate(it):
            out[i] = r
            if (i + 1) % 500 == 0 or i + 1 == len(items):
                log(f"  {desc}: {i + 1}/{len(items)}")
    finally:
        if pool is not None:
            pool.shutdown()
    return out


def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(type(obj))


def tulis_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False, default=_json_default), encoding="utf-8")


def baca_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def baca_citra(path: str | Path) -> np.ndarray:
    """Baca file citra apa adanya (bisa 1 atau 3 kanal). np.fromfile supaya path non-ASCII di Windows terbaca."""
    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED) if raw.size else None
    if img is None:
        raise ValueError(f"Tidak bisa dibaca sebagai citra: {path}")
    return img
