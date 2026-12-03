"""Membuat video animasi masking M1–M8 (Otsu → masker paru) untuk presentasi.

    python alat/buat_video_masking.py                      (2 contoh demo: 1 TB + 1 Normal dari data uji)
    python alat/buat_video_masking.py --file a.png b.png   (rontgen pilihan sendiri)
    python alat/buat_video_masking.py --gif                (tambah GIF, file lebih besar)

Keluaran di hasil/video/: ilustrasi_masking_<nama>.png (semua langkah dalam 1 gambar), masking_<nama>.mp4 (H.264 bila ffmpeg tersedia: browser, PowerPoint, HP; selain itu mp4v
untuk VLC/Windows) dan .gif bila diminta. ffmpeg dicari di: variabel FFMPEG_BINARY, paket imageio-ffmpeg, PATH.
Tidak mengubah pipeline: memakai paru.satu_citra.proses_lengkap() yang sama.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

import animasi_masking as AM  # noqa: E402
from paru.satu_citra import proses_lengkap  # noqa: E402
from paru.tahap1_praproses import baca_abu  # noqa: E402


def contoh_demo(hasil: Path) -> list[str]:
    """Rontgen yang sama dengan demo HTML (paru/demo.py pilih_sampel)."""
    from paru.demo import pilih_sampel
    df = pd.read_csv(hasil / "semua_citra.csv")
    uji = df[(df["bagian"] == "uji") & df["seg_ok"]].copy()
    sk = pd.read_csv(hasil / "5_evaluasi" / "skor_uji.csv")
    uji = uji.merge(sk[["file", "status"]], on="file", how="left")
    return [pilih_sampel(uji, "TB", "TP")["path"], pilih_sampel(uji, "Normal", "TN")["path"]]


def buat(path: str, out: Path, gif: bool) -> list[Path]:
    nama = Path(path).stem
    r = proses_lengkap(baca_abu(path)[0])
    J = AM.jejak(r["pre"], r["seg"])
    fr = AM.bingkai_semua(J, nama)
    out.mkdir(parents=True, exist_ok=True)
    jadi = []
    p = out / f"ilustrasi_masking_{nama}.png"
    AM.poster(J, nama).save(p)
    jadi.append(p)
    p = out / f"masking_{nama}.mp4"
    jenis = AM.ke_mp4(fr, p)
    if jenis:
        jadi.append(p)
        if jenis == "mp4v":
            print("  (ffmpeg tidak ditemukan: MP4 dibuat dengan codec mp4v OpenCV; putar dengan VLC/Windows/PowerPoint. "
                  "Untuk H.264 yang bisa diputar di browser: pip install imageio-ffmpeg)")
    if gif:
        p = out / f"masking_{nama}.gif"
        p.write_bytes(AM.ke_gif(fr))
        jadi.append(p)
    return jadi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", nargs="*")
    ap.add_argument("--hasil", default=str(ROOT / "hasil"))
    ap.add_argument("--gif", action="store_true")
    a = ap.parse_args()
    hasil = Path(a.hasil)
    files = a.file or contoh_demo(hasil)
    for f in files:
        for p in buat(f, hasil / "video", a.gif):
            print(f"{p}  ({p.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
