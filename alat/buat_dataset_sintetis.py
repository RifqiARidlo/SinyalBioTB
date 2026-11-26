"""Membuat dataset rontgen SINTETIS kecil untuk menguji bahwa program berjalan (bukan data medis).

    python alat/buat_dataset_sintetis.py --out data_uji --tb 40 --normal 120
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def synth_cxr(rng: np.random.Generator, tb: bool, size: tuple[int, int]) -> np.ndarray:
    h, w = size
    img = np.full((h, w), rng.uniform(5, 30), np.float32)
    cx, cy = w // 2 + rng.integers(-w // 30, w // 30), h // 2 + rng.integers(-h // 30, h // 30)
    cv2.ellipse(img, (cx, cy), (int(w * rng.uniform(0.30, 0.42)), int(h * rng.uniform(0.42, 0.50))), 0, 0, 360,
                rng.uniform(120, 175), -1)                                                    # tubuh
    lung_y = int(h * rng.uniform(0.38, 0.46))
    lung_ax = (int(w * rng.uniform(0.08, 0.13)), int(h * rng.uniform(0.20, 0.28)))
    for side in (-1, 1):
        cv2.ellipse(img, (cx + side * int(w * 0.17), lung_y), lung_ax, 0, 0, 360, 55, -1)  # paru
    for k in range(10):                                                                      # iga
        y = int(h * 0.18 + k * h * rng.uniform(0.045, 0.065))
        for side in (-1, 1):
            cv2.ellipse(img, (cx + side * int(w * 0.05), y), (int(w * 0.28), int(h * 0.05)), 0,
                        180 if side < 0 else 270, 270 if side < 0 else 360, 120, max(2, w // 120))
    cv2.rectangle(img, (cx - w // 40, int(h * 0.08)), (cx + w // 40, int(h * 0.95)), 200, -1)  # tulang belakang
    cv2.circle(img, (cx + int(w * 0.06), int(h * 0.58)), int(w * 0.09), 170, -1)            # jantung
    img += cv2.GaussianBlur(rng.normal(0, 18, (h, w)).astype(np.float32), (0, 0), 1.5)       # tekstur paru
    if tb:
        side = rng.choice([-1, 1])
        x0, y0 = cx + side * int(w * 0.17), int(h * 0.27)
        for _ in range(rng.integers(3, 7)):                                                  # infiltrat
            cv2.circle(img, (x0 + int(rng.normal(0, w * 0.03)), y0 + int(rng.normal(0, h * 0.03))),
                       int(rng.integers(w // 60, w // 25)), 140, -1)
        if rng.random() < 0.6:                                                               # kavitas
            cv2.circle(img, (x0, y0), w // 28, 160, w // 90)
            cv2.circle(img, (x0, y0), w // 40, 40, -1)
        for _ in range(rng.integers(5, 25)):                                                 # nodul
            cv2.circle(img, (cx + int(rng.normal(0, w * 0.15)), int(rng.uniform(h * 0.2, h * 0.6))),
                       max(1, w // 200), 175, -1)
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    return np.clip(img + rng.normal(0, 3, (h, w)), 0, 255)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_uji")
    ap.add_argument("--tb", type=int, default=40)
    ap.add_argument("--normal", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    root = Path(args.out) / "TB_Chest_Radiography_Database"
    rows = {"Normal": [], "Tuberculosis": []}
    for cls, n, tb in (("Normal", args.normal, False), ("Tuberculosis", args.tb, True)):
        folder = root / cls
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(1, n + 1):
            size = [(512, 512), (600, 520), (700, 700)][i % 3]
            img = synth_cxr(rng, tb, size)
            name = f"{cls}-{i}.png"
            if i % 17 == 0:   # sebagian disimpan 16 bit
                cv2.imwrite(str(folder / name), (img / 255 * 4095).astype(np.uint16))
            else:
                cv2.imwrite(str(folder / name), img.astype(np.uint8))
            url = "https://www.kaggle.com/c/rsna-pneumonia-detection-challenge/data" if not tb else \
                ("https://lhncbc.nlm.nih.gov/publication/pub9931" if i % 2 else "http://tuberculosis.by/")
            if not tb and i % 4 == 0:
                url = "https://lhncbc.nlm.nih.gov/publication/pub9931"
            rows[cls].append({"FILE NAME": f"{cls}-{i}", "FORMAT": "PNG", "SIZE": f"{size[1]}*{size[0]}", "URL": url})
        # dua gambar kembar untuk menguji deteksi duplikat
        src = cv2.imread(str(folder / f"{cls}-1.png"), cv2.IMREAD_UNCHANGED)
        cv2.imwrite(str(folder / f"{cls}-{n + 1}.png"), src)
        rows[cls].append({"FILE NAME": f"{cls}-{n + 1}", "FORMAT": "PNG", "SIZE": "-", "URL": rows[cls][0]["URL"]})
        pd.DataFrame(rows[cls]).to_excel(root / f"{cls}.metadata.xlsx", index=False)
    print(f"Dataset sintetis dibuat di {root}")


if __name__ == "__main__":
    main()
