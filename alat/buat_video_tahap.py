"""Membuat video simulasi hitung tangan untuk tahap Mia, Afif, Arya, Wuli, Bryan (pelengkap video masking Ridlo).

    python alat/buat_video_tahap.py                    (kelima tahap)
    python alat/buat_video_tahap.py --tahap afif arya  (tahap tertentu)
    python alat/buat_video_tahap.py --gif              (tambah GIF, file lebih besar)

Keluaran di hasil/video/: simulasi_<tahap>.mp4 (±2–3 menit: kartu 'kenapa tahap ini', lalu setiap langkah dengan
kenapa langkah itu, data yang dihitung, rumus, dan panel yang bergerak bingkai demi bingkai) dan ilustrasi_simulasi_<tahap>.png
(semua langkah dalam 1 gambar). Isinya data yang SAMA dengan pemutar di demo HTML dan aplikasi (simulasi_tahap.py).
H.264 bila ffmpeg tersedia (lihat alat/buat_video_masking.py), selain itu mp4v. Tidak mengubah pipeline.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

import simulasi_tahap as ST  # noqa: E402
import video_tahap as VT  # noqa: E402
from paru.tahap4_model import muat_model  # noqa: E402

TAHAP = ["mia", "afif", "arya", "wuli", "bryan"]


def data_tahap(hasil: Path) -> dict:
    df = pd.read_csv(hasil / "semua_citra.csv")
    stat = pd.read_csv(hasil / "3_fitur" / "statistik_fitur_latih.csv")
    return ST.semua(df, muat_model(hasil / "4_model" / "model.pkl"), stat)


def buat(k: str, t: dict, out: Path, gif: bool) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    jadi = []
    p = out / f"ilustrasi_simulasi_{k}.png"
    VT.poster(k, t).save(p)
    jadi.append(p)
    fr = VT.bingkai_semua(k, t)
    p = out / f"simulasi_{k}.mp4"
    jenis = VT.ke_mp4(fr, p)
    if jenis:
        jadi.append(p)
        if jenis == "mp4v":
            print("  (ffmpeg tidak ditemukan: MP4 dibuat dengan codec mp4v OpenCV; putar dengan VLC/Windows/PowerPoint. "
                  "Untuk H.264 yang bisa diputar di browser: pip install imageio-ffmpeg)")
    if gif:
        import animasi_masking as AM
        p = out / f"simulasi_{k}.gif"
        p.write_bytes(AM.ke_gif(fr))
        jadi.append(p)
    return jadi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tahap", nargs="*", choices=TAHAP, default=TAHAP)
    ap.add_argument("--hasil", default=str(ROOT / "hasil"))
    ap.add_argument("--gif", action="store_true")
    a = ap.parse_args()
    hasil = Path(a.hasil)
    D = data_tahap(hasil)
    for k in a.tahap:
        print(f"{VT.NAMA[k]} ...")
        for p in buat(k, D[k], hasil / "video", a.gif):
            print(f"  {p}  ({p.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
