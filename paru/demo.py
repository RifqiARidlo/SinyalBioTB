"""Membuat hasil/demo_paru.html: satu file HTML interaktif berisi semua tahap untuk 1 citra TB dan 1 citra Normal
dari data UJI, ditambah ringkasan data, model, dan evaluasi. Semua angka diambil dari pipeline yang sama.

    python -m paru.demo --out hasil        (membuat ulang demo tanpa menjalankan pipeline)
"""
from __future__ import annotations

import argparse
import base64
import inspect
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import config as C
from . import satu_citra, tahap0_data, tahap1_praproses, tahap2_segmentasi, tahap3_fitur, tahap4_model, tahap5_evaluasi
from .satu_citra import proses_lengkap
from .tahap0_data import phash_langkah
from .tahap1_praproses import baca_abu, kernel_gauss, resize_tetangga
from .tahap3_fitur import FEATURE_NAMES, glcm_manual
from .tahap4_model import langkah_prediksi, muat_model
from .tahap5_evaluasi import per_sumber
from .umum import baca_json

TEMPLATE = Path(__file__).with_name("demo_template.html")

# potongan kode asli yang ditampilkan di setiap tab demo (diambil langsung dari file program)
KODE = {
    "pipa": (satu_citra, ["proses_lengkap", "proses_path"]),
    "mia": (tahap0_data, ["phash_langkah", "hamming", "bagi_80_20"]),
    "afif": (tahap1_praproses, ["grayscale", "resize_persegi", "resize_manual_2x2", "clahe", "clahe_satu_petak", "kernel_gauss", "gauss", "praproses"]),
    "ridlo": (tahap2_segmentasi, ["otsu", "batas_toraks", "kupas_tepi", "segmentasi"]),
    "arya": (tahap3_fitur, ["zscore_toraks", "sifat_glcm", "glcm_manual", "peta_kasar", "fitur"]),
    "wuli": (tahap4_model, ["sigmoid", "latih", "threshold_sensitivitas", "langkah_prediksi", "log_loss"]),
    "bryan": (tahap5_evaluasi, ["auc_rank", "auc_pasangan", "confusion", "titik_roc", "bootstrap"]),
}


def kode_sumber() -> dict:
    out = {}
    for tab, (mod, names) in KODE.items():
        file = mod.__name__.split(".")[-1] + ".py"
        out[tab] = [{"nama": f"{n}()", "file": file, "kode": inspect.getsource(getattr(mod, n))} for n in names if hasattr(mod, n)]
    return out


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).decode("ascii")


def _png(img: np.ndarray, size: int | None = None) -> str:
    if size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _r(x, d=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), d)


def _bersih(o):
    """NaN/inf -> None (JSON di browser tidak mengenal NaN); numpy -> Python biasa."""
    if isinstance(o, dict):
        return {str(k): _bersih(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_bersih(v) for v in o]
    if isinstance(o, np.ndarray):
        return _bersih(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def _thumb_kontur(path: str, size: int = 160) -> str:
    gray, _ = baca_abu(path)
    r = proses_lengkap(gray)
    rgb = cv2.cvtColor(r["pre"]["clahe"], cv2.COLOR_GRAY2BGR)
    # warna BGR: kanan biru (RGB 80,80,235), kiri jingga (RGB 235,140,50), sama dengan langkah 5 Ridlo di demo
    for m, c in ((r["seg"]["kanan"], (235, 80, 80)), (r["seg"]["kiri"], (50, 140, 235))):
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, cnts, -1, c, 2)
    return _png(rgb, size)


def data_sampel(row: pd.Series, model: dict) -> dict:
    gray, info = baca_abu(row["path"])
    r = proses_lengkap(gray)
    pre, seg, extra = r["pre"], r["seg"], r["extra"]
    bt = seg["toraks"]
    flags = np.zeros(seg["paru"].shape, np.uint8)
    for bit, key in enumerate(("gelap", "udara", "tanpa_udara", "tersambung", "dua_terbesar", "kanan", "kiri")):
        flags |= (seg[key].astype(np.uint8) << (bit + 1))
    flags |= bt["tubuh"].astype(np.uint8)

    # contoh GLCM manual 4x4: potongan 4x4 di tengah paru kanan, level = piksel // 64 (0..3)
    q = pre["resize"] // 64
    ys, xs = np.where(cv2.erode(seg["kanan"].astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    best = (-1, 0, 0)
    for yy, xx in zip(ys[::7], xs[::7]):                 # pilih potongan dengan level paling beragam
        w4 = q[yy - 1:yy + 3, xx - 1:xx + 3]
        if w4.shape == (4, 4):
            best = max(best, (len(np.unique(w4)) * 100 + int(np.abs(np.diff(w4.astype(int), axis=1)).sum()), int(yy) - 1, int(xx) - 1))
    _, y0, x0 = best
    mat = q[y0:y0 + 4, x0:x0 + 4]
    gm = glcm_manual(mat, 4)

    x = np.array([r["fitur"][f] for f in FEATURE_NAMES])
    pred = langkah_prediksi(model, x, model["threshold"])
    ph = phash_langkah(gray)
    return {
        "file": row["file"], "kelas": row["kelas"], "sumber": row["sumber"], "info": info,
        "H0": int(gray.shape[0]), "W0": int(gray.shape[1]), "asli": _b64(gray),
        "resize": _b64(pre["resize"]), "nearest": _b64(resize_tetangga(gray)), "clahe": _b64(pre["clahe"]),
        "halus": _b64(pre["halus"]), "mask": _b64(flags), "info_resize": pre["info_resize"],
        "kernel": [round(float(v), 6) for v in kernel_gauss()],
        "otsu1": {"t": bt["otsu"]["t"], "eta": _r(bt["otsu"]["eta"])},
        "toraks": {"kotak": [int(v) for v in bt["kotak"]], "garis_tengah": int(bt["garis_tengah"]),
                   "profil_kolom": [_r(v, 3) for v in bt["profil_kolom"]], "profil_baris": [_r(v, 3) for v in bt["profil_baris"]],
                   "intensitas_kolom": [_r(v, 1) for v in bt["intensitas_kolom"]], "cari": [int(v) for v in bt["cari"]]},
        "otsu2": {k2: _r(seg["otsu"][k2]) for k2 in ("t", "w0", "w1", "mu0", "mu1", "eta")},
        "n_komponen": seg["n_komponen"], "luas": _r(seg["luas_paru"]), "ok": bool(seg["ok"]), "alasan": seg["alasan"],
        "fitur": {f: _r(v, 5) for f, v in r["fitur"].items()}, "mu_toraks": _r(extra["mu_toraks"], 3),
        "sd_toraks": _r(extra["sd_toraks"], 3), "n_kanan": int(seg["kanan"].sum()), "n_kiri": int(seg["kiri"].sum()),
        "n_kotak": int(seg["kotak"].sum()), "kasar": _b64(np.clip(extra["kasar"] * 100, 0, 255).round()),
        "kontras": {s: _r(v) for s, v in extra["kontras"].items()},
        "glcm": {s: [[_r(v, 5) for v in rr] for rr in extra["glcm"][s]] for s in ("kanan", "kiri")},
        "contoh4": {"pos": [x0, y0], "mat": mat.tolist(), "asli": pre["resize"][y0:y0 + 4, x0:x0 + 4].tolist(),
                    "G": gm["G"].tolist(), "kontras": _r(gm["glcm_kontras"]),
                    "homogen": _r(gm["glcm_homogen"])},
        "prediksi": {**pred, "tabel": [{k2: (_r(v, 5) if isinstance(v, float) else v) for k2, v in t.items()} for t in pred["tabel"]]},
        "phash": {"kecil": _b64(ph["kecil"]), "rendah": [[_r(v, 1) for v in rr] for rr in ph["rendah"]],
                  "median": _r(ph["median"], 2), "bits": [int(b) for b in ph["bits"]]},
    }


def pilih_sampel(uji: pd.DataFrame, kelas: str, status: str) -> pd.Series:
    g = uji[(uji["kelas"] == kelas) & (uji["status"] == status)]
    if g.empty:
        g = uji[uji["kelas"] == kelas]
    med = g["skor"].median()
    return g.iloc[(g["skor"] - med).abs().argsort().iloc[0]]


def buat_demo(out: Path, df: pd.DataFrame, ringkasan: dict, stat: pd.DataFrame, m: dict, ev: dict) -> Path:
    model = m["model"]
    uji = ev["uji"]
    samples = [data_sampel(pilih_sampel(uji, "TB", "TP"), model), data_sampel(pilih_sampel(uji, "Normal", "TN"), model)]

    # gambar kembar (Mia): beberapa pasangan yang tidak identik, supaya terlihat 'mirip tapi bukan salinan'
    pairs = pd.read_csv(out / "0_data" / "pasangan_kembar.csv")
    inv = pd.read_csv(out / "0_data" / "inventaris_semua.csv", dtype={"phash": str})
    path_of = dict(zip(df["file"], df["path"]))
    ph_of = dict(zip(inv["file"], inv["phash"]))
    kembar = []
    pilih = pd.concat([pairs[(pairs["hamming"] > 0)].sort_values("hamming", ascending=False).head(2),
                       pairs[(pairs["hamming"] == 0)].head(1),
                       pairs[pairs["kelas_i"] != pairs["kelas_j"]].head(1)]).drop_duplicates()
    for p in pilih.itertuples():
        if p.file_i in path_of and p.file_j in path_of:
            ga, _ = baca_abu(path_of[p.file_i])
            gb, _ = baca_abu(path_of[p.file_j])
            kembar.append({"a": _png(ga, 120), "b": _png(gb, 120), "file_i": p.file_i, "file_j": p.file_j,
                           "kelas_i": p.kelas_i, "kelas_j": p.kelas_j, "hamming": int(p.hamming), "r": float(p.r_thumbnail),
                           "bits_a": format(int(ph_of[p.file_i], 16), "064b"), "bits_b": format(int(ph_of[p.file_j], 16), "064b"),
                           "identik": bool(p.identik)})

    # galeri kesalahan (Bryan)
    galeri = {}
    for st_ in ("FN", "FP"):
        g = uji[uji["status"] == st_].copy()
        g = g.reindex((g["skor"] - model["threshold"]).abs().sort_values(ascending=False).index).head(6)
        galeri[st_] = [{"img": _thumb_kontur(path_of[r.file]), "file": r.file, "sumber": r.sumber, "skor": round(float(r.skor), 3)}
                       for r in g.itertuples()]

    s_tb = uji[uji["label"] == 1]["skor"].sample(3, random_state=1).round(3).tolist()
    s_no = uji[uji["label"] == 0]["skor"].sample(3, random_state=1).round(3).tolist()

    D = {
        "ringkasan": ringkasan, "samples": samples, "kembar": kembar, "galeri": galeri,
        "statfitur": json.loads(stat.to_json(orient="records")),
        "bobot": json.loads(m["bobot"].to_json(orient="records")),
        "roc": {"skor": [round(float(v), 5) for v in uji["skor"]], "label": [int(v) for v in uji["label"]]},
        "auc3": {"tb": s_tb, "normal": s_no},
        "config": {k: getattr(C, k) for k in dir(C) if k.isupper()},
        "kode": kode_sumber(),
    }
    D = _bersih(D)
    js = json.dumps(D, ensure_ascii=False, allow_nan=False, separators=(",", ":"), default=lambda o: o.item() if hasattr(o, "item") else str(o))
    js = js.replace("</", "<\\/")
    body = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", js)
    full = ('<!doctype html>\n<html lang="id">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n</head>\n<body>\n'
            + body + "\n</body>\n</html>\n")
    path = out / "demo_paru.html"
    path.write_text(full, encoding="utf-8")
    (out / "demo_paru_isi.html").write_text(body, encoding="utf-8")   # tanpa kerangka <html>, untuk dipublikasikan
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="hasil")
    a = ap.parse_args()
    out = Path(a.out)
    df = pd.read_csv(out / "semua_citra.csv")
    ringkasan = baca_json(out / "ringkasan.json")
    stat = pd.read_csv(out / "3_fitur" / "statistik_fitur_latih.csv")
    model = muat_model(out / "4_model" / "model.pkl")
    m = {"model": model, "bobot": pd.read_csv(out / "4_model" / "bobot_model.csv"), "info": ringkasan["tahap4"]}
    uji = df[(df["bagian"] == "uji") & df["seg_ok"]].copy()
    sk = pd.read_csv(out / "5_evaluasi" / "skor_uji.csv")
    uji = uji.merge(sk[["file", "status"]], on="file", how="left")
    ev = {"uji": uji, "per_sumber": per_sumber(uji, model["threshold"])}
    print(buat_demo(out, df, ringkasan, stat, m, ev))


if __name__ == "__main__":
    main()
