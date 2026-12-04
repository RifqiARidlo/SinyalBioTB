"""Membuat hasil/demo_paru.html: satu file HTML interaktif berisi semua tahap untuk 1 citra TB dan 1 citra Normal
dari data UJI, ditambah ringkasan data, model, dan evaluasi. Semua angka diambil dari pipeline yang sama.

    python -m paru.demo --out hasil        (membuat ulang demo tanpa menjalankan pipeline)
"""
from __future__ import annotations

import argparse
import base64
import inspect
import json
import sys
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # materi.py & animasi_masking.py ada di folder utama
import animasi_masking as AM  # noqa: E402
import materi  # noqa: E402
import simulasi_masking as SM  # noqa: E402
import simulasi_tahap as ST  # noqa: E402
import rincian_ridlo as RR  # noqa: E402
import pipa_ridlo as PR  # noqa: E402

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


def _otsu_rinci(o: dict) -> dict:
    """Angka Otsu di t* untuk tabel komponen rumus di demo."""
    h, t = o["hist"], o["t"]
    lv = np.arange(256)
    n0, n1 = float(h[:t + 1].sum()), float(h[t + 1:].sum())
    return {"t": t, "N": int(h.sum()), "n0": int(n0), "n1": int(n1),
            "s0": int((lv[:t + 1] * h[:t + 1]).sum()), "s1": int((lv[t + 1:] * h[t + 1:]).sum()),
            "w0": _r(o["w0"]), "w1": _r(o["w1"]), "mu0": _r(o["mu0"], 2), "mu1": _r(o["mu1"], 2),
            "sb2": _r(o["sigma_b2"][t], 1), "sT2": _r(o["sigma_total2"], 1), "eta": _r(o["eta"])}


def rincian_masking(seg: dict) -> dict:
    """Hitung ulang langkah perantara segmentasi() (fungsi & parameter SAMA) untuk penjelasan M1-M8 di demo.
    Tidak mengubah pipeline: hanya membaca masker yang sudah ada dan mengulang tabel keputusannya."""
    from scipy import ndimage as ndi
    from .tahap2_segmentasi import _label, _lingkaran, kupas_tepi
    bt, K, G = seg["toraks"], seg["kotak"], seg["gelap"]
    x0, x1, y0, y1 = bt["kotak"]
    hh, ww = y1 - y0 + 1, x1 - x0 + 1
    # kupas tepi per arah
    g = G[y0:y1 + 1, x0:x1 + 1].astype(np.uint8)
    b = C.KUPAS_BINGKAI
    gj = g.copy()
    gj[:b, :] = gj[-b:, :] = 1
    gj[:, :b] = gj[:, -b:] = 1

    def jalan(arr, axis, maks):
        run = np.cumprod(arr, axis=axis)
        return (run > 0) & (run.sum(axis=axis, keepdims=True) <= maks)

    mh = C.KUPAS_MAKS_ATAS_BAWAH * hh
    arah = {"kiri": jalan(gj, 1, ww), "kanan": jalan(gj[:, ::-1], 1, ww)[:, ::-1],
            "atas": jalan(gj, 0, mh), "bawah": jalan(gj[::-1], 0, mh)[::-1]}
    per_arah = {k: int((m & (g > 0)).sum()) for k, m in arah.items()}
    luar = kupas_tepi(G, bt["kotak"])
    D = G & ~luar
    # udara luar: erosi, komponen, kontak tepi
    se_e = _lingkaran(C.ERODE_RADIUS)
    er = cv2.erode(D.astype(np.uint8), se_e) > 0
    lab, n = _label(er)
    tepi = K & ~(cv2.erode(K.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    udara = []
    for k in range(1, n + 1):
        m = lab == k
        a = int(m.sum())
        kt = int((m & tepi).sum())
        bts = C.AIR_CONTACT_RATIO * np.sqrt(a)
        kep = "diabaikan (< 20 px)" if a < 20 else ("udara luar, dibuang" if kt > bts else "kandidat paru")
        udara.append({"luas": a, "kontak": kt, "batas": round(float(bts), 1), "keputusan": kep})
    udara.sort(key=lambda r: -r["luas"])
    # closing -> komponen, pilih per sisi
    h, w = K.shape
    mid = bt["garis_tengah"]
    labc, nc = _label(seg["tersambung"])
    info, terbaik = [], {"kanan pasien": (0, 0), "kiri pasien": (0, 0)}     # aturan sama dengan segmentasi() langkah 4
    for k in range(1, nc + 1):
        m = labc == k
        a = int(m.sum())
        cy, cx = ndi.center_of_mass(m)
        ok_l = a >= C.MIN_LUNG_FRACTION * h * w
        ok_y = C.LUNG_Y_RANGE[0] * h <= cy <= C.LUNG_Y_RANGE[1] * h
        sisi = "kanan pasien" if cx < mid else "kiri pasien"
        if ok_l and ok_y:
            terbaik[sisi] = max(terbaik[sisi], (a, k))
        info.append((k, a, cy, cx, ok_l, ok_y, sisi))
    pilih = {k for _, k in terbaik.values() if k > 0}
    komp = []
    for k, a, cy, cx, ok_l, ok_y, sisi in info:
        if k in pilih:
            kep, als = "DIPILIH", f"terbesar di sisi {sisi}"
        elif not ok_l:
            kep, als = "dibuang", f"luas < {C.MIN_LUNG_FRACTION:.0%} citra"
        elif not ok_y:
            kep, als = "dibuang", "pusat di luar 15–85% tinggi"
        else:
            kep, als = "dibuang", f"bukan yang terbesar di sisi {sisi}"
        komp.append({"luas": a, "persen": round(100 * a / (h * w), 2), "cy": round(float(cy), 1), "cx": round(float(cx), 1),
                     "sisi": sisi, "keputusan": kep, "alasan": als})
    komp.sort(key=lambda r: -r["luas"])
    return {
        "otsu1": _otsu_rinci(bt["otsu"]), "otsu2": _otsu_rinci(seg["otsu"]),
        "n": {"tubuh": int(bt["tubuh"].sum()), "kotak": int(K.sum()), "gelap": int(G.sum()), "luar": int(luar.sum()), "D": int(D.sum()),
              "erosi": int(er.sum()), "tepi": int(tepi.sum()), "A": int(seg["tanpa_udara"].sum()), "S": int(seg["tersambung"].sum()),
              "dua": int(seg["dua_terbesar"].sum()), "paru": int(seg["paru"].sum()),
              "potongan_gelap": int(_label(G)[1]), "potongan_erosi": int(n), "potongan_closing": int(nc)},
        "kupas": {"per_arah": per_arah, "lmax_ab": round(float(mh), 1), "lebar": int(ww), "tinggi": int(hh)},
        "udara": udara, "komponen": komp, "profil_maks": _r(float(bt["profil_kolom"].max()), 2),
    }


def _animasi(pre: dict, seg: dict) -> dict:
    """Teks adegan + data piksel untuk animasi masking di demo (sama dengan video animasi_masking.py)."""
    J = AM.jejak(pre, seg)
    dd = AM.data_demo(J)
    return {"adegan": AM.adegan(J), "bits": _b64(dd["bits"]), "waktu": _b64(dd["waktu"]), "waktu_maks": dd["waktu_maks"]}


def simulasi_demo() -> dict:
    """Simulasi mini 28×28 hitung tangan (sama dengan aplikasi)."""
    R = SM.hitung()
    from materi import KENAPA_TAHAP
    return {**R, "langkah": SM.langkah(R), "putar": SM.putar(R), "nama_nilai": {str(k): v for k, v in SM.NAMA_NILAI.items()},
            "kenapa": KENAPA_TAHAP["ridlo"]["tahap"]}


def materi_demo(ringkasan: dict, bobot: list[dict], out: Path | None = None) -> dict:
    """Teks bersama (materi.py) yang juga dipakai aplikasi Streamlit."""
    return {"data_kelas": materi.data_kelas(out) if out is not None else None, "bab": materi.BAB, "dasar": [{"dasar": d, "rumus": r, "simbol": s, "sumber": b} for d, r, s, b in materi.DASAR],
            "simbol": materi.SIMBOL, "alur": materi.ALUR_DATA, "alur_inti": materi.ALUR_INTI,
            "alur_tahap": materi.ALUR_TAHAP, "simbol_tahap": materi.SIMBOL_TAHAP,
            "ujian": {"tahap": materi.UJIAN_TAHAP, "qa": materi.UJIAN_QA, "tim": materi.UJIAN_TIM},
            "lr": materi.lr_langkah(ringkasan["tahap4"], bobot, ringkasan["tahap5"]), "lr_sumber": materi.LR_SUMBER}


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
        "masking": rincian_masking(seg),
        "buku_ridlo": RR.untuk_demo(pre, seg),   # hitungan nyata Otsu 1, M1, M2, Otsu 2, M3-M8 + gambar (sama dengan aplikasi)
        "pipa_ridlo": PR.untuk_demo(pre, seg),   # tab Pipeline tahap 5-9 dirinci per langkah M (sama dengan tab Ridlo)
        "animasi": _animasi(pre, seg),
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
        "materi": materi_demo(ringkasan, json.loads(m["bobot"].to_json(orient="records")), out),
        "simulasi": simulasi_demo(),
        "tahap": ST.semua(df, m["model"], stat),
    }
    return tulis_demo(out, D)


def tulis_demo(out: Path, D: dict) -> Path:
    D = _bersih(D)
    js = json.dumps(D, ensure_ascii=False, allow_nan=False, separators=(",", ":"), default=lambda o: o.item() if hasattr(o, "item") else str(o))
    js = js.replace("</", "<\\/")
    pemutar = (Path(__file__).resolve().parents[1] / "simulasi_pemutar.js").read_text(encoding="utf-8")
    assert "</script" not in pemutar.lower()
    body = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", js).replace("/*__PEMUTAR__*/", pemutar)
    full = ('<!doctype html>\n<html lang="id">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n</head>\n<body>\n'
            + body + "\n</body>\n</html>\n")
    path = out / "demo_paru.html"
    path.write_text(full, encoding="utf-8")
    (out / "demo_paru_isi.html").write_text(body, encoding="utf-8")   # tanpa kerangka <html>, untuk dipublikasikan
    return path


def bangun_ulang(out: Path) -> Path:
    """Tanpa dataset: pakai ulang data yang sudah tertanam di demo_paru.html (gambar, angka), segarkan teks materi.py dan
    template, lalu tulis ulang. Dipakai bila hanya teks/tampilan yang berubah (python -m paru.demo --ulang)."""
    import re
    html = (out / "demo_paru.html").read_text(encoding="utf-8")
    m_ = re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S)
    if not m_:
        raise SystemExit("Data demo tidak ditemukan di demo_paru.html; jalankan tanpa --ulang (butuh dataset).")
    D = json.loads(m_.group(1))   # "<\/" di dalam string JSON sah dan dibaca sebagai "</"
    D["kode"] = kode_sumber()
    D["materi"] = materi_demo(D["ringkasan"], D["bobot"], out)
    return tulis_demo(out, D)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="hasil")
    ap.add_argument("--ulang", action="store_true", help="tanpa dataset: pakai ulang data di demo_paru.html, segarkan teks & template")
    a = ap.parse_args()
    out = Path(a.out)
    if a.ulang:
        print(bangun_ulang(out))
        return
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
