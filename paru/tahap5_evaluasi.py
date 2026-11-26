"""TAHAP 5 - EVALUASI DI DATA UJI                               Penanggung jawab: BRYAN

Tujuan: menilai model pada 20% data yang TIDAK pernah dilihat saat latihan.

  Confusion matrix  TP (TB tertangkap), FN (TB terlewat), TN, FP (Normal dikira TB)
  Akurasi        = (TP + TN) / semua
  Sensitivitas   = TP / (TP + FN)       berapa persen TB tertangkap
  Spesifisitas   = TN / (TN + FP)       berapa persen Normal benar disebut Normal
  AUC            = peluang skor 1 TB acak > skor 1 Normal acak (seri dihitung 1/2); tidak bergantung threshold
  Selang 95%     bootstrap 1.000x
  Per sumber     AUC di subset NLM (satu-satunya sumber yang punya TB dan Normal sekaligus):
                 kalau AUC turun jauh, model mungkin "menyontek" asal rumah sakit, bukan melihat penyakit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import config as C
from .umum import log


def auc_rank(y, s) -> float:
    """AUC lewat peringkat (Mann-Whitney): (jumlah peringkat TB - n1(n1+1)/2) / (n1 n0)."""
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auc_pasangan(skor_tb, skor_normal) -> dict:
    """Contoh manual untuk ujian: bandingkan SEMUA pasangan TB-Normal."""
    tabel, total = [], 0.0
    for a in skor_tb:
        for b in skor_normal:
            v = 1.0 if a > b else 0.5 if a == b else 0.0
            tabel.append((a, b, v))
            total += v
    return {"pasangan": tabel, "auc": total / (len(skor_tb) * len(skor_normal))}


def confusion(y, p, thr) -> dict:
    y = np.asarray(y)
    pred = np.asarray(p) >= thr
    tp = int((pred & (y == 1)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    fp = int((pred & (y == 0)).sum())
    n = tp + fn + tn + fp
    return {"TP": tp, "FN": fn, "TN": tn, "FP": fp,
            "akurasi": (tp + tn) / n if n else float("nan"),
            "sensitivitas": tp / (tp + fn) if tp + fn else float("nan"),
            "spesifisitas": tn / (tn + fp) if tn + fp else float("nan")}


def titik_roc(y, p) -> list[dict]:
    """Semua threshold unik: (FPR, TPR). Dipakai untuk menggambar kurva ROC."""
    y = np.asarray(y)
    p = np.asarray(p)
    out = [{"thr": 1.0001, "fpr": 0.0, "tpr": 0.0}]
    for t in np.unique(p)[::-1]:
        c = confusion(y, p, t)
        out.append({"thr": float(t), "fpr": 1 - c["spesifisitas"], "tpr": c["sensitivitas"]})
    return out


def bootstrap(y, p, thr, n=C.N_BOOTSTRAP, seed=C.SEED) -> dict:
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = {"auc": [], "akurasi": [], "sensitivitas": [], "spesifisitas": []}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        c = confusion(y[i], p[i], thr)
        vals["auc"].append(auc_rank(y[i], p[i]))
        for k in ("akurasi", "sensitivitas", "spesifisitas"):
            vals[k].append(c[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in vals.items()}


def per_sumber(uji: pd.DataFrame, thr: float) -> pd.DataFrame:
    rows = []
    for s, g in uji.groupby("sumber"):
        c = confusion(g["label"], g["skor"], thr)
        rows.append({"sumber": s, "n": len(g), "n_tb": int(g["label"].sum()), "n_normal": int((g["label"] == 0).sum()),
                     "auc": auc_rank(g["label"], g["skor"]), **{k: c[k] for k in ("akurasi", "sensitivitas", "spesifisitas")}})
    return pd.DataFrame(rows)


def run(df: pd.DataFrame, out_dir, thr: float) -> dict:
    uji = df[(df["bagian"] == "uji") & df["seg_ok"]].copy()
    y, p = uji["label"].to_numpy(), uji["skor"].to_numpy()
    cm = confusion(y, p, thr)
    hasil = {"n_uji": int(len(y)), "n_tb": int(y.sum()), "n_normal": int((y == 0).sum()), "threshold": thr,
             "auc": auc_rank(y, p), **cm, "ci95": bootstrap(y, p, thr),
             "baseline_selalu_normal": float((y == 0).mean())}
    ps = per_sumber(uji, thr)
    ps.to_csv(out_dir / "kinerja_per_sumber.csv", index=False)
    nlm = ps[ps["sumber"] == "NLM"]
    hasil["auc_nlm"] = float(nlm["auc"].iloc[0]) if len(nlm) else None
    uji["prediksi"] = np.where(p >= thr, "TB", "Normal")
    uji["status"] = np.select([(p >= thr) & (y == 1), (p < thr) & (y == 1), (p >= thr) & (y == 0)],
                              ["TP", "FN", "FP"], "TN")
    uji[["file", "kelas", "sumber", "skor", "prediksi", "status"]].to_csv(out_dir / "skor_uji.csv", index=False)
    log(f"Tahap 5 (Bryan): data uji {hasil['n_uji']} citra -> AUC {hasil['auc']:.3f}, akurasi {cm['akurasi']:.3f}, "
        f"sens {cm['sensitivitas']:.3f}, spes {cm['spesifisitas']:.3f}; AUC subset NLM {hasil['auc_nlm']}")
    return {"hasil": hasil, "per_sumber": ps, "uji": uji}
