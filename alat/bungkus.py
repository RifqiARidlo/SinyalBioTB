"""Membungkus proyek menjadi satu ZIP yang siap dibagikan.

    python alat/bungkus.py                    kode + panduan + hasil (model, demo), tanpa dataset
    python alat/bungkus.py --dengan-dataset   ikut menyertakan dataset rontgen + data_uji_holdout (sekitar 800 MB)
    python alat/bungkus.py --tanpa-hasil      hanya kode dan panduan (penerima menjalankan pipeline sendiri)

ZIP ditulis di folder induk proyek. Yang selalu dilewati: .venv (tidak bisa dipindah antar-laptop),
__pycache__, data dan hasil uji sintetis, dan salinan demo tanpa kerangka.
"""
from __future__ import annotations

import argparse
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = "TB_Chest_Radiography_Database"
SKIP_DIRS = {".venv", "__pycache__", ".git", "data_uji", "hasil_uji", ".pytest_cache"}
SKIP_FILES = {"log_pipeline.txt", "demo_paru_isi.html", "semua_citra.csv"}  # log & semua_citra memuat path lokal pembuat


def wanted(path: Path, with_dataset: bool, with_results: bool) -> bool:
    rel = path.relative_to(ROOT)
    parts = rel.parts
    if any(p in SKIP_DIRS for p in parts[:-1]) or path.name in SKIP_FILES:
        return False
    if path.suffix.lower() in (".zip", ".pyc"):
        return False
    if parts[0] in (DATASET_DIR, "data_uji_holdout") and not with_dataset:
        return False
    if parts[0] == "hasil" and not with_results:
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Bungkus proyek menjadi ZIP untuk dibagikan")
    ap.add_argument("--dengan-dataset", action="store_true")
    ap.add_argument("--tanpa-hasil", action="store_true")
    args = ap.parse_args()

    with_results = not args.tanpa_hasil
    if with_results and not (ROOT / "hasil" / "4_model" / "model.pkl").exists():
        print("Catatan: hasil\\4_model\\model.pkl belum ada; penerima perlu menjalankan pipeline sendiri.")
    files = [p for p in sorted(ROOT.rglob("*")) if p.is_file() and wanted(p, args.dengan_dataset, with_results)]
    suffix = "_dengan_dataset" if args.dengan_dataset else ""
    out = ROOT.parent / f"{ROOT.name}_share{suffix}_{time.strftime('%Y%m%d')}.zip"
    raw = sum(p.stat().st_size for p in files)
    print(f"Membungkus {len(files)} file ({raw / 1e6:.0f} MB sebelum kompresi) ...")
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for i, path in enumerate(files, 1):
            # PNG/JPG sudah terkompresi; simpan apa adanya supaya cepat
            kind = zipfile.ZIP_STORED if path.suffix.lower() in (".png", ".jpg", ".jpeg", ".pkl") else zipfile.ZIP_DEFLATED
            zf.write(path, Path(ROOT.name) / path.relative_to(ROOT), compress_type=kind)
            if i % 1000 == 0:
                print(f"  {i}/{len(files)}")
    print(f"\nSELESAI: {out}")
    print(f"Ukuran : {out.stat().st_size / 1e6:.0f} MB")
    print("Isi    : kode, MULAI.bat, PANDUAN.md" + (", hasil (model + demo)" if with_results else "")
          + (", dataset + data_uji_holdout" if args.dengan_dataset else ""))
    print("Penerima cukup: ekstrak ZIP, instal Python 3.11 (centang Add to PATH), klik dua kali MULAI.bat.")


if __name__ == "__main__":
    main()
