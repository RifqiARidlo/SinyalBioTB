"""TAHAP 4 - MELATIH LOGISTIC REGRESSION                         Penanggung jawab: WULI

Tujuan: dari 12 fitur, belajar satu skor 0-1 = peluang TB.

  1. Standardisasi  x' = (x - rata2_latih) / sd_latih     (rata2 & sd HANYA dari data latih -> tidak bocor)
  2. Skor linear    s = b + w1 x'1 + w2 x'2 + ... + w12 x'12
  3. Sigmoid        p = 1 / (1 + e^(-s))
  4. Belajar w, b   minimalkan log-loss  -[y log p + (1-y) log(1-p)]  + penalti L2 (C = 1)
                    class_weight="balanced": 1 TB dihitung setara ~5 Normal (data 700 vs 3.500)
  5. Threshold      dipilih di data LATIH supaya >= 90% TB tertangkap (sensitivitas 0,90)
Data uji tidak disentuh sama sekali di tahap ini.
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import config as C
from .tahap3_fitur import FEATURE_NAMES, arti_fitur
from .umum import log


def sigmoid(s):
    return 1.0 / (1.0 + np.exp(-np.asarray(s, dtype=np.float64)))


def latih(X: np.ndarray, y: np.ndarray) -> dict:
    scaler = StandardScaler().fit(X)
    lr = LogisticRegression(C=C.LR_C, class_weight="balanced", max_iter=5000)
    lr.fit(scaler.transform(X), y)
    return {"scaler": scaler, "lr": lr, "fitur": list(FEATURE_NAMES)}


def skor(model: dict, X: np.ndarray) -> np.ndarray:
    return model["lr"].predict_proba(model["scaler"].transform(X))[:, 1]


def threshold_sensitivitas(y: np.ndarray, p: np.ndarray, target: float = C.TARGET_SENSITIVITY) -> float:
    """Threshold terbesar yang masih menangkap >= target dari TB. TB diurutkan dari skor terendah;
    threshold = skor TB ke-k dengan k = jumlah TB yang boleh terlewat = floor((1 - target) x n_TB)."""
    tb = np.sort(p[y == 1])
    k = int(np.floor((1 - target) * len(tb)))
    return float(tb[k])


def langkah_prediksi(model: dict, x: np.ndarray, threshold: float) -> dict:
    """Prediksi SATU citra secara manual, suku demi suku (dipakai demo dan aplikasi uji)."""
    mean, sd = model["scaler"].mean_, model["scaler"].scale_
    w, b = model["lr"].coef_[0], float(model["lr"].intercept_[0])
    xs = (x - mean) / sd
    suku = w * xs
    s = b + suku.sum()
    p = float(sigmoid(s))
    p_sklearn = float(skor(model, x[None, :])[0])
    rows = [{"fitur": f, "arti": arti_fitur(f), "x": float(x[i]), "rata2_latih": float(mean[i]), "sd_latih": float(sd[i]),
             "x_std": float(xs[i]), "bobot": float(w[i]), "kontribusi": float(suku[i])} for i, f in enumerate(FEATURE_NAMES)]
    return {"tabel": rows, "intercept": b, "s": float(s), "p": p, "p_sklearn": p_sklearn,
            "threshold": threshold, "keputusan": "TB" if p >= threshold else "Normal"}


def log_loss(y, p) -> float:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def run(df: pd.DataFrame, out_dir) -> dict:
    latih_df = df[(df["bagian"] == "latih") & df["seg_ok"]]
    X, y = latih_df[FEATURE_NAMES].to_numpy(), latih_df["label"].to_numpy()
    model = latih(X, y)
    p = skor(model, X)
    thr = threshold_sensitivitas(y, p)
    model["threshold"] = thr
    pred = p >= thr
    info = {"n_latih": int(len(y)), "n_tb": int(y.sum()), "n_normal": int((y == 0).sum()), "threshold": thr,
            "sens_latih": float(pred[y == 1].mean()), "spes_latih": float((~pred[y == 0]).mean()),
            "log_loss_latih": log_loss(y, p), "intercept": float(model["lr"].intercept_[0]),
            "C": C.LR_C, "iterasi": int(model["lr"].n_iter_[0])}
    bobot = pd.DataFrame({"fitur": FEATURE_NAMES, "arti": [arti_fitur(f) for f in FEATURE_NAMES],
                          "rata2_latih": model["scaler"].mean_, "sd_latih": model["scaler"].scale_,
                          "bobot": model["lr"].coef_[0]})
    bobot = bobot.reindex(bobot["bobot"].abs().sort_values(ascending=False).index)
    bobot.to_csv(out_dir / "bobot_model.csv", index=False)
    with open(out_dir / "model.pkl", "wb") as fh:
        pickle.dump(model, fh)
    log(f"Tahap 4 (Wuli): LR dilatih pada {info['n_latih']} citra ({info['n_tb']} TB). "
        f"Threshold {thr:.3f} -> sens latih {info['sens_latih']:.3f}, spes latih {info['spes_latih']:.3f}")
    return {"model": model, "info": info, "bobot": bobot}


def muat_model(path) -> dict:
    with open(path, "rb") as fh:
        return pickle.load(fh)
