"""Menjalankan seluruh pipeline dari awal sampai akhir, lalu membuat demo HTML.

    python run_pipeline.py --dataset TB_Chest_Radiography_Database --out hasil

Urutan (pemilik):
    tahap 0  Mia    inventaris, gambar kembar, bagi 80/20 (+ salin data uji ke data_uji_holdout)
    tahap 1  Afif   pra-proses          \
    tahap 2  Ridlo  segmentasi Otsu      > dijalankan per citra secara paralel (paru/satu_citra.py)
    tahap 3  Arya   12 fitur            /
    tahap 4  Wuli   latih Logistic Regression di data latih, pilih threshold
    tahap 5  Bryan  nilai di data uji
    demo            hasil/demo_paru.html
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from paru import tahap0_data, tahap1_praproses, tahap2_segmentasi, tahap3_fitur, tahap4_model, tahap5_evaluasi
from paru.satu_citra import proses_path
from paru.tahap3_fitur import FEATURE_NAMES
from paru.umum import default_workers, folder, log, parallel_map, set_log_file, tulis_json

ROOT = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser(description="Pipeline deteksi TB sederhana (Otsu + 12 fitur + Logistic Regression)")
    ap.add_argument("--dataset", default=str(ROOT / "TB_Chest_Radiography_Database"))
    ap.add_argument("--out", default=str(ROOT / "hasil"))
    ap.add_argument("--workers", type=int, default=0, help="0 = jumlah CPU - 1")
    ap.add_argument("--holdout", default=str(ROOT / "data_uji_holdout"),
                    help="folder salinan citra uji untuk aplikasi; isi 'tidak' untuk melewati")
    ap.add_argument("--tanpa-demo", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "log_pipeline.txt").unlink(missing_ok=True)
    set_log_file(out / "log_pipeline.txt")
    workers = args.workers or default_workers()
    t0 = time.time()
    log(f"Dataset: {args.dataset} | hasil: {out} | {workers} proses paralel")

    # ---------------- tahap 0 (Mia)
    holdout = None if args.holdout.lower() == "tidak" else Path(args.holdout)
    df, ring0 = tahap0_data.run(Path(args.dataset), folder(out, 0), workers, holdout)

    # ---------------- tahap 1-3 per citra (Afif, Ridlo, Arya)
    log("Tahap 1-3: pra-proses, segmentasi, fitur untuk setiap citra")
    res = parallel_map(proses_path, df["path"].tolist(), workers, "pra-proses + segmentasi + fitur")
    err = [(f, r["error"]) for f, r in zip(df["file"], res) if not r["ok"]]
    for f, e in err[:10]:
        log(f"  ERROR {f}: {e}")
    df["seg_ok"] = [r["ok"] and r["seg_ok"] for r in res]
    df["alasan_seg"] = [r.get("alasan_seg", r.get("error", "")) for r in res]
    for k in ("luas_paru", "otsu1_t", "otsu2_t"):
        df[k] = [r.get(k, np.nan) for r in res]
    for f in FEATURE_NAMES:
        df[f] = [r["fitur"][f] if r["ok"] else np.nan for r in res]
    df["seg_ok"] &= df[FEATURE_NAMES].notna().all(axis=1)

    contoh = df.groupby("kelas").head(3)["path"].tolist()
    ring1 = tahap1_praproses.run(df, folder(out, 1), contoh)
    qc = tahap2_segmentasi.run(df, folder(out, 2))
    df.drop(columns=["path"]).to_csv(folder(out, 3) / "fitur.csv", index=False)
    stat = tahap3_fitur.run(df, folder(out, 3))

    # ---------------- tahap 4 (Wuli)
    m = tahap4_model.run(df, folder(out, 4))
    ok = df["seg_ok"]
    df["skor"] = np.nan
    df.loc[ok, "skor"] = tahap4_model.skor(m["model"], df.loc[ok, FEATURE_NAMES].to_numpy())

    # ---------------- tahap 5 (Bryan)
    ev = tahap5_evaluasi.run(df, folder(out, 5), m["model"]["threshold"])

    ringkasan = {"dibuat": time.strftime("%Y-%m-%d %H:%M"), "dataset": str(args.dataset), "tahap0": ring0,
                 "tahap1": ring1, "tahap2": qc.to_dict("records"), "tahap4": m["info"], "tahap5": ev["hasil"],
                 "per_sumber": ev["per_sumber"].to_dict("records")}
    tulis_json(out / "ringkasan.json", ringkasan)
    df.to_csv(out / "semua_citra.csv", index=False)   # dengan path, untuk demo dan aplikasi

    if not args.tanpa_demo:
        from paru.demo import buat_demo
        p = buat_demo(out, df, ringkasan, stat, m, ev)
        log(f"Demo: {p}")
    log(f"SELESAI dalam {(time.time() - t0) / 60:.1f} menit")


if __name__ == "__main__":
    main()
