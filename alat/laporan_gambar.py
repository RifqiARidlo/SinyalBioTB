"""Gambar + angka untuk laporan akhir (TIDAK mengubah pipeline; hanya membaca hasil/ dan memanggil fungsi paru/).

Jalankan dari folder proyek:
    python alat/laporan_gambar.py
Hasil:
    hasil/laporan/gambar/*.png      semua gambar laporan
    hasil/laporan/angka.json        angka yang dikutip di teks laporan
    hasil/laporan/lampiran_*.csv/.xlsx   tabel lengkap semua pasien (untuk GitHub)

Analisis TAMBAHAN (bukan bagian pipeline, model utama tidak diubah):
    mutual information (MI) 12 fitur di data latih + percobaan LR dengan top-k fitur MI.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_selection import mutual_info_classif  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paru import config as C  # noqa: E402
from paru.satu_citra import proses_lengkap  # noqa: E402
from paru.tahap1_praproses import baca_abu, clahe_satu_petak, kernel_gauss  # noqa: E402
from paru.tahap3_fitur import FEATURE_NAMES, glcm_manual  # noqa: E402
from paru.tahap4_model import langkah_prediksi, latih, muat_model, skor, threshold_sensitivitas  # noqa: E402
from paru.tahap5_evaluasi import auc_rank, bootstrap, confusion, titik_roc  # noqa: E402
import pipa_ridlo as PR  # noqa: E402

H = ROOT / "hasil"
OUT = H / "laporan"
G = OUT / "gambar"
G.mkdir(parents=True, exist_ok=True)
TB_C, NO_C = "#c0392b", "#2e6fba"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100})
ANGKA: dict = {}


def simpan(fig, nama):
    fig.savefig(G / f"{nama}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def nomor(f):
    m = re.search(r"(\d+)", f)
    return int(m.group(1)) if m else 0


def kontur(ax, mask, warna, lw=1.2):
    ax.contour(mask.astype(float), levels=[0.5], colors=[warna], linewidths=lw)


def polos(ax, judul=None):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if judul:
        ax.set_title(judul, fontsize=8)


# ================================================================ data
df = pd.read_csv(H / "semua_citra.csv")
pakai = df[df["dipakai"]].copy()
ok = df[df["seg_ok"] == True].copy()  # noqa: E712
ok["no"] = ok["file"].map(nomor)
latih_df = ok[ok["bagian"] == "latih"]
uji_df = ok[ok["bagian"] == "uji"]
model = muat_model(H / "4_model" / "model.pkl")
THR = float(model["threshold"])
ring = json.load(open(H / "ringkasan.json", encoding="utf-8"))
ANGKA["ringkasan"] = {k: ring[k] for k in ("tahap0", "tahap2", "tahap4", "tahap5", "per_sumber")}

# ================================================================ 1. alur pipeline
fig, ax = plt.subplots(figsize=(11, 2.3))
langkah = [("Tahap 0\nData", "Mia", "pHash, buang kembar,\nsplit 80/20"),
           ("Tahap 1\nPra-proses", "Afif", "grayscale, 256×256,\nCLAHE, Gaussian σ=2"),
           ("Tahap 2\nSegmentasi", "Ridlo", "Otsu 1–2, M1–M8\nmorfologi → 2 paru"),
           ("Tahap 3\nFitur", "Arya", "z-score toraks, GLCM,\nkasar lokal → 12 fitur"),
           ("Tahap 4\nModel", "Wuli", "standardisasi + LR\nthreshold sens 90%"),
           ("Tahap 5\nEvaluasi", "Bryan", "AUC, akurasi, sens, spes\nbootstrap 95%")]
for i, (j, o, d) in enumerate(langkah):
    x = i * 1.85
    ax.add_patch(plt.Rectangle((x, 0), 1.55, 1.6, fc="#eef3fa", ec="#2e6fba", lw=1.2))
    ax.text(x + .775, 1.32, j, ha="center", va="center", fontsize=9, weight="bold")
    ax.text(x + .775, .92, o, ha="center", va="center", fontsize=8.5, color=TB_C)
    ax.text(x + .775, .38, d, ha="center", va="center", fontsize=7)
    if i < 5:
        ax.annotate("", (x + 1.82, .8), (x + 1.57, .8), arrowprops=dict(arrowstyle="->", lw=1.4))
ax.set_xlim(-.1, 11); ax.set_ylim(-.1, 1.7); ax.axis("off")
simpan(fig, "f01_alur")

# ================================================================ 2. data (Mia)
t0 = ring["tahap0"]
fig, axs = plt.subplots(1, 3, figsize=(11, 3))
s = pd.DataFrame(t0["sumber"])
lbl = [f"{r.sumber}\n{r.kelas}" for r in s.itertuples()]
axs[0].bar(lbl, s["n"], color=[TB_C if k == "TB" else NO_C for k in s["kelas"]])
for i, v in enumerate(s["n"]):
    axs[0].text(i, v + 40, f"{v:,}".replace(",", "."), ha="center", fontsize=8)
axs[0].set_title("Asal citra per sumber (4.200 file)")
sp = pd.DataFrame(t0["split"]).pivot(index="bagian", columns="kelas", values="n")
axs[1].bar(sp.index, sp["Normal"], color=NO_C, label="Normal")
axs[1].bar(sp.index, sp["TB"], bottom=sp["Normal"], color=TB_C, label="TB")
for i, b in enumerate(sp.index):
    axs[1].text(i, sp.loc[b, "Normal"] / 2, str(sp.loc[b, "Normal"]), ha="center", color="w", fontsize=8)
    axs[1].text(i, sp.loc[b, "Normal"] + sp.loc[b, "TB"] / 2, str(sp.loc[b, "TB"]), ha="center", color="w", fontsize=8)
axs[1].legend(fontsize=7); axs[1].set_title("Pembagian latih/uji (sebelum QC segmentasi)")
ql = pd.DataFrame(ring["tahap2"])
ql = ql[ql["sumber"] != "SEMUA"]
axs[2].barh([f"{r.sumber} {r.kelas}" for r in ql.itertuples()], ql["persen_berhasil"], color="#7f8c8d")
for i, r in enumerate(ql.itertuples()):
    axs[2].text(r.persen_berhasil - 1, i, f"{r.persen_berhasil:.1f}% ({r.berhasil}/{r.jumlah})".replace(".", ","),
                ha="right", va="center", color="w", fontsize=7.5)
axs[2].set_xlim(80, 100); axs[2].set_title("Segmentasi lolos QC per sumber")
fig.tight_layout(); simpan(fig, "f02_data")

kb = pd.read_csv(H / "0_data" / "pasangan_kembar.csv").sort_values("hamming")
kb = kb[kb.file_i.isin(df.file) & kb.file_j.isin(df.file) & (kb.hamming > 0)]
contoh_kb = kb.iloc[0]
fig, axs = plt.subplots(1, 2, figsize=(5, 2.6))
for ax, f, k in ((axs[0], contoh_kb.file_i, contoh_kb.kelas_i), (axs[1], contoh_kb.file_j, contoh_kb.kelas_j)):
    p = df.loc[df["file"] == f, "path"].iloc[0]
    ax.imshow(baca_abu(ROOT / p)[0], cmap="gray"); polos(ax, f"{f} ({k})")
fig.suptitle(f"Contoh pasangan kembar: Hamming = {contoh_kb.hamming} bit, r = {contoh_kb.r_thumbnail:.3f}".replace(".", ","), fontsize=8.5)
simpan(fig, "f03_kembar")
ANGKA["kembar_contoh"] = contoh_kb.to_dict()

# ================================================================ sampel utama
def path_of(f):
    return ROOT / df.loc[df["file"] == f, "path"].iloc[0]


SAMPEL = {"TB": "Tuberculosis-434.png", "Normal": "Normal-1028.png"}
R = {}
for k, f in SAMPEL.items():
    g, info = baca_abu(path_of(f))
    R[k] = {"asli": g, **proses_lengkap(g)}

# ================================================================ 3. pra-proses (Afif)
fig, axs = plt.subplots(2, 4, figsize=(10, 5.3))
for r, k in enumerate(("TB", "Normal")):
    pre = R[k]["pre"]
    for c, (im, t) in enumerate(((R[k]["asli"], "1. grayscale 512×512"), (pre["resize"], "2. resize 256×256"),
                                  (pre["clahe"], "3. CLAHE clip 2,0, petak 8×8"), (pre["halus"], "4. Gaussian σ = 2"))):
        axs[r, c].imshow(im, cmap="gray", vmin=0, vmax=255)
        polos(axs[r, c], f"{SAMPEL[k]}: {t}" if c == 0 else t)
fig.tight_layout(); simpan(fig, "f04_praproses")

fig, axs = plt.subplots(1, 2, figsize=(10, 2.8))
for ax, k in zip(axs, ("TB", "Normal")):
    pre = R[k]["pre"]
    ax.hist(pre["resize"].ravel(), 256, (0, 256), color="#95a5a6", alpha=.8, label="sebelum CLAHE (resize)")
    ax.hist(pre["clahe"].ravel(), 256, (0, 256), histtype="step", color=TB_C, label="sesudah CLAHE")
    ax.set_title(f"Histogram {SAMPEL[k]}"); ax.set_xlabel("intensitas"); ax.set_ylabel("jumlah piksel"); ax.legend(fontsize=7)
fig.tight_layout(); simpan(fig, "f05_hist_clahe")

# simulasi CLAHE satu petak (32×32) di paru kanan pasien TB
rs = R["TB"]["pre"]["resize"]
ty, tx = 3, 2                                     # petak baris 3, kolom 2 (paru kanan pasien)
tile = rs[ty * 32:(ty + 1) * 32, tx * 32:(tx + 1) * 32]
cs = clahe_satu_petak(tile)
tile_lut = cs["lut"][tile]
tile_cv = R["TB"]["pre"]["clahe"][ty * 32:(ty + 1) * 32, tx * 32:(tx + 1) * 32]
fig, axs = plt.subplots(2, 3, figsize=(10.5, 5.6))
axs[0, 0].imshow(rs, cmap="gray"); axs[0, 0].add_patch(plt.Rectangle((tx * 32, ty * 32), 32, 32, ec="yellow", fc="none", lw=1.5))
for i in range(1, 8):
    axs[0, 0].axhline(i * 32, color="w", lw=.3); axs[0, 0].axvline(i * 32, color="w", lw=.3)
polos(axs[0, 0], "Citra resize dibagi 8×8 petak (kuning = petak contoh)")
axs[0, 1].imshow(tile, cmap="gray", vmin=0, vmax=255); polos(axs[0, 1], "Petak 32×32 SEBELUM")
axs[0, 2].imshow(tile_lut, cmap="gray", vmin=0, vmax=255); polos(axs[0, 2], "Petak SESUDAH (LUT manual)")
lv = np.arange(256)
axs[1, 0].bar(lv, cs["hist"], width=1, color="#95a5a6", label="histogram asli")
axs[1, 0].axhline(cs["batas"], color=TB_C, ls="--", label=f"batas clip = {cs['batas']}")
axs[1, 0].set_xlim(tile.min() - 5, tile.max() + 5); axs[1, 0].legend(fontsize=7); axs[1, 0].set_title("1–2. Histogram dan batas clip")
axs[1, 1].bar(lv, cs["hist_clip"], width=1, color="#e67e22")
axs[1, 1].set_xlim(tile.min() - 5, tile.max() + 5)
axs[1, 1].set_title(f"3. Setelah dipotong (kelebihan {cs['kelebihan']} px dibagi rata)")
axs[1, 2].plot(lv, cs["lut"], color=TB_C, label="LUT = round(CDF·255/1024)")
axs[1, 2].plot(lv, lv, color="#bbb", ls=":", label="identitas (tanpa perubahan)")
axs[1, 2].set_title("4. CDF → LUT (nilai lama → nilai baru)"); axs[1, 2].legend(fontsize=7)
axs[1, 2].set_xlabel("nilai lama"); axs[1, 2].set_ylabel("nilai baru")
fig.tight_layout(); simpan(fig, "f06_clahe_simulasi")
ANGKA["clahe"] = {"petak": [ty, tx], "batas": int(cs["batas"]), "kelebihan": int(cs["kelebihan"]),
                  "min": int(tile.min()), "max": int(tile.max()), "min_baru": int(tile_lut.min()), "max_baru": int(tile_lut.max()),
                  "sub_asli": tile[12:18, 12:18].tolist(), "sub_lut": tile_lut[12:18, 12:18].tolist(),
                  "sub_cv": tile_cv[12:18, 12:18].tolist(),
                  "hist_sub": {int(v): int(cs["hist"][v]) for v in np.unique(tile[12:18, 12:18])},
                  "cdf_sub": {int(v): int(cs["cdf"][v]) for v in np.unique(tile[12:18, 12:18])},
                  "lut_sub": {int(v): int(cs["lut"][v]) for v in np.unique(tile[12:18, 12:18])}}

k = kernel_gauss()
fig, axs = plt.subplots(1, 3, figsize=(10, 2.7))
axs[0].stem(np.arange(-len(k) // 2 + 1, len(k) // 2 + 1), k); axs[0].set_title(f"Kernel Gaussian 1-D σ = 2 ({len(k)} titik)")
axs[1].imshow(np.outer(k, k), cmap="viridis"); polos(axs[1], "Kernel 2-D = k·kᵀ (13×13)")
z0 = R["TB"]["pre"]["clahe"][100:140, 40:80]; z1 = R["TB"]["pre"]["halus"][100:140, 40:80]
axs[2].imshow(np.hstack([z0, np.full((40, 2), 255, np.uint8), z1]), cmap="gray"); polos(axs[2], "Zoom 40×40: CLAHE | sesudah Gaussian")
fig.tight_layout(); simpan(fig, "f07_gauss")
ANGKA["gauss_k"] = [round(float(v), 4) for v in k]

# ================================================================ 4. segmentasi (Ridlo)
PRr = PR.hitung(R["TB"]["pre"], R["TB"]["seg"])
k1, k2 = PRr["k1"], PRr["k2"]
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3))
for ax, o, kk, nama in ((axs[0], PRr["o1"], k1, "Otsu 1: seluruh citra"), (axs[1], PRr["o2"], k2, "Otsu 2: di dalam kotak toraks K")):
    ax.bar(np.arange(256), o["hist"], width=1, color="#95a5a6")
    ax.axvline(o["t"], color=TB_C, ls="--", lw=1.5, label=f"t = {o['t']}")
    a2 = ax.twinx(); a2.plot(o["sigma_b2"], color="#2e6fba", lw=1.2, label="σ²_B(t)"); a2.set_ylabel("σ²_B", color=NO_C)
    ax.set_title(nama); ax.set_xlabel("intensitas I (citra halus)"); ax.set_ylabel("n(i)"); ax.legend(loc="upper left", fontsize=7)
fig.tight_layout(); simpan(fig, "f08_otsu")
ANGKA["otsu"] = {n: {kk: (float(v) if not isinstance(v, (list, np.ndarray)) else None) for kk, v in d.items() if np.isscalar(v)}
                 for n, d in (("o1", k1), ("o2", k2))}
ANGKA["otsu"]["t1"], ANGKA["otsu"]["t2"] = int(PRr["o1"]["t"]), int(PRr["o2"]["t"])

kode = ["Otsu 1", "M1", "M2", "Otsu 2", "M3", "M4", "M5a", "M5b", "M5c", "M6", "M7", "M8"]
fig, axs = plt.subplots(3, 4, figsize=(10.5, 8.4))
for ax, kd in zip(axs.ravel(), kode):
    sb, ss = PR.pasangan(PRr, kd)
    jenis = PR.LANGKAH[kd][3]
    if jenis == "abu":   # Otsu: tampilkan citra 2 nilai (μ₀ / μ₁) apa adanya
        ax.imshow(ss, cmap="gray", vmin=0, vmax=255)
    else:
        ax.imshow(PR.gambar_perubahan(sb, ss, jenis, PRr["I"]))
    luas = f"  (t = {PRr['o1' if kd == 'Otsu 1' else 'o2']['t']})" if jenis == "abu" else f"  ({int(np.asarray(ss).sum()):,} px)".replace(",", ".")
    polos(ax, f"{PR.SUB[kd]}. {kd}{luas}")
fig.suptitle(f"Segmentasi langkah demi langkah ({SAMPEL['TB']}); pink = dibuang, biru = ditambah", fontsize=9)
fig.tight_layout(); simpan(fig, "f09_masker_langkah")
ANGKA["masker_luas"] = {kd: int(np.asarray(PR.pasangan(PRr, kd)[1]).sum()) for kd in kode if PR.LANGKAH[kd][3] != "abu"}
ANGKA["masker_info"] = {"garis_tengah": int(R["TB"]["seg"]["toraks"]["garis_tengah"]), "kotak": list(R["TB"]["seg"]["toraks"]["kotak"]),
                        "nE": int(PRr["nE"]), "luas_paru": float(R["TB"]["seg"]["luas_paru"])}

# morfologi: cakram + erosi contoh kecil
fig, axs = plt.subplots(1, 4, figsize=(10, 2.6))
axs[0].imshow(PRr["se3"], cmap="Blues", vmin=0, vmax=1.3); polos(axs[0], f"cakram r3 = {int(PRr['se3'].sum())} px")
for (yy, xx), v in np.ndenumerate(PRr["se3"]):
    axs[0].text(xx, yy, int(v), ha="center", va="center", fontsize=7)
axs[1].imshow(PRr["se6"], cmap="Blues", vmin=0, vmax=1.3); polos(axs[1], f"cakram r6 = {int(PRr['se6'].sum())} px")
toy = np.zeros((15, 25), np.uint8); toy[2:13, 1:11] = 1; toy[2:13, 14:24] = 1; toy[6:9, 11:14] = 1
er = cv2.erode(toy, PRr["se3"]); di = cv2.dilate(er, PRr["se3"]) & toy
axs[2].imshow(toy * 1 + er * 1, cmap="Greys", vmin=0, vmax=2.4); polos(axs[2], "erosi: jembatan 3 px putus\n(hitam = sisa erosi)")
axs[3].imshow(toy + di, cmap="Greys", vmin=0, vmax=2.4); polos(axs[3], "dilasi ∧ D: bentuk kembali,\njembatan tetap putus")
fig.tight_layout(); simpan(fig, "f10_morfologi")

# overlay contoh hasil + gagal
def overlay_grid(files, nama, judul):
    fig, axs = plt.subplots(2, len(files) // 2, figsize=(2.3 * len(files) // 2, 5))
    for ax, f in zip(axs.ravel(), files):
        r = proses_lengkap(baca_abu(path_of(f))[0])
        ax.imshow(r["pre"]["resize"], cmap="gray")
        kontur(ax, r["seg"]["kanan"], "#00e676"); kontur(ax, r["seg"]["kiri"], "#ffea00")
        ax.axvline(r["seg"]["toraks"]["garis_tengah"], color="c", lw=.6, ls=":")
        st = "OK" if r["seg"]["ok"] else "GAGAL: " + r["seg"]["alasan"]
        polos(ax, f"{f}\n{st}")
    fig.suptitle(judul, fontsize=9); fig.tight_layout(); simpan(fig, nama)


rng = np.random.default_rng(C.SEED)
c_tb = list(rng.choice(ok[ok.label == 1]["file"], 4, replace=False))
c_no = list(rng.choice(ok[ok.label == 0]["file"], 4, replace=False))
overlay_grid(c_tb + c_no, "f11_contoh_segmentasi", "Contoh hasil segmentasi (baris atas TB, bawah Normal; hijau = paru kanan pasien, kuning = kiri)")
gg = df[(df["dipakai"]) & (df["seg_ok"] == False)]  # noqa: E712
gagal = list(rng.choice(gg[gg.label == 1]["file"], 2, replace=False)) + list(rng.choice(gg[gg.label == 0]["file"], 2, replace=False))
overlay_grid(gagal, "f12_contoh_gagal", "Contoh segmentasi GAGAL QC (atas TB, bawah Normal) → dikeluarkan dari latih/uji")
ANGKA["gagal_alasan"] = gg["alasan_seg"].value_counts().to_dict()

# ================================================================ 5. fitur (Arya)
fig, axs = plt.subplots(2, 3, figsize=(10, 6.4))
for r, k in enumerate(("TB", "Normal")):
    x = R[k]; seg = x["seg"]; e = x["extra"]
    axs[r, 0].imshow(x["pre"]["resize"], cmap="gray"); kontur(axs[r, 0], seg["kanan"], "#00e676"); kontur(axs[r, 0], seg["kiri"], "#ffea00")
    polos(axs[r, 0], f"{SAMPEL[k]}: resize + masker paru")
    im = axs[r, 1].imshow(np.where(seg["kotak"], e["z"], np.nan), cmap="coolwarm", vmin=-3, vmax=3)
    kontur(axs[r, 1], seg["paru"], "k", .8); polos(axs[r, 1], f"z-score toraks (μ={e['mu_toraks']:.1f}, sd={e['sd_toraks']:.1f})".replace(".", ","))
    fig.colorbar(im, ax=axs[r, 1], fraction=.046)
    im = axs[r, 2].imshow(np.where(seg["paru"], e["kasar"], np.nan), cmap="magma", vmin=0, vmax=.6)
    polos(axs[r, 2], "peta kasar lokal (std 7×7 / sd toraks)"); fig.colorbar(im, ax=axs[r, 2], fraction=.046)
fig.tight_layout(); simpan(fig, "f13_peta_fitur")

fig, axs = plt.subplots(1, 4, figsize=(11, 2.9))
for c, (k, sisi) in enumerate((("TB", "kanan"), ("TB", "kiri"), ("Normal", "kanan"), ("Normal", "kiri"))):
    gm = R[k]["extra"]["glcm"][sisi]
    axs[c].imshow(np.log10(gm + 1e-5), cmap="viridis", vmin=-5, vmax=-0.5)
    axs[c].set_title(f"{k} paru {sisi}\nhomogen = {R[k]['fitur'][sisi + '_glcm_homogen']:.3f}".replace(".", ","), fontsize=8)
    axs[c].set_xlabel("level j"); axs[c].set_ylabel("level i")
fig.suptitle("Matriks GLCM 32×32 (log₁₀ P(i,j)); makin terkumpul di diagonal = tekstur makin halus", fontsize=8.5)
fig.tight_layout(); simpan(fig, "f14_glcm")
toy_m = np.array([[0, 0, 1, 1], [0, 0, 1, 1], [0, 2, 2, 2], [2, 2, 3, 3]])
gt = glcm_manual(toy_m, 4)
ANGKA["glcm_toy"] = {"mat": toy_m.tolist(), "G": gt["G"].tolist(), "homogen": gt["glcm_homogen"], "kontras": gt["glcm_kontras"]}
ANGKA["fitur_sampel"] = {k: {f: float(R[k]["fitur"][f]) for f in FEATURE_NAMES} for k in R}
ANGKA["fitur_sampel_extra"] = {k: {"mu": R[k]["extra"]["mu_toraks"], "sd": R[k]["extra"]["sd_toraks"]} for k in R}

ok_s = ok.sort_values(["label", "no"], ascending=[False, True]).reset_index(drop=True)   # TB dulu (kiri), lalu Normal
nTB = int((ok_s.label == 1).sum())
fig, axs = plt.subplots(3, 4, figsize=(11, 8))
for ax, f in zip(axs.ravel(), FEATURE_NAMES):
    d = [ok.loc[ok.label == 1, f], ok.loc[ok.label == 0, f]]
    b = ax.boxplot(d, tick_labels=["TB", "Normal"], showfliers=False, patch_artist=True, widths=.55)
    for p, c in zip(b["boxes"], (TB_C, NO_C)):
        p.set_facecolor(c); p.set_alpha(.55)
    ax.set_title(f, fontsize=8)
fig.suptitle(f"Sebaran 12 fitur per kelas, semua data lolos QC (TB {nTB}, Normal {len(ok) - nTB})", fontsize=9)
fig.tight_layout(); simpan(fig, "f15_boxplot")

st = pd.read_csv(H / "3_fitur" / "statistik_fitur_latih.csv")
fig, ax = plt.subplots(figsize=(7, 3.6))
o = st.sort_values("auc_satu_fitur")
ax.barh(o["fitur"], o["auc_satu_fitur"], color=[TB_C if v > .5 else NO_C for v in o["auc_satu_fitur"]])
ax.axvline(.5, color="k", lw=.8, ls=":"); ax.set_xlim(.3, .8)
for i, v in enumerate(o["auc_satu_fitur"]):
    ax.text(v + .005 if v > .5 else v - .005, i, f"{v:.3f}".replace(".", ","), va="center", ha="left" if v > .5 else "right", fontsize=7)
ax.set_title("AUC satu fitur (data latih): >0,5 = TB lebih tinggi, <0,5 = TB lebih rendah")
fig.tight_layout(); simpan(fig, "f16_auc_fitur")

fig, ax = plt.subplots(figsize=(6.6, 5.6))
cr = latih_df[FEATURE_NAMES].corr().to_numpy()
im = ax.imshow(cr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(12), FEATURE_NAMES, rotation=70, fontsize=7); ax.set_yticks(range(12), FEATURE_NAMES, fontsize=7)
for (i, j), v in np.ndenumerate(cr):
    ax.text(j, i, f"{v:.2f}".replace(".", ","), ha="center", va="center", fontsize=5.5, color="w" if abs(v) > .6 else "k")
fig.colorbar(im, fraction=.046); ax.set_title("Korelasi Pearson antar fitur (data latih)")
fig.tight_layout(); simpan(fig, "f17_korelasi")
ANGKA["korelasi_maks"] = sorted(((abs(cr[i, j]), FEATURE_NAMES[i], FEATURE_NAMES[j], cr[i, j]) for i in range(12) for j in range(i + 1, 12)), reverse=True)[:4]

# ================================================================ 6. scatter 12 fitur (lampiran)
for idx, f in enumerate(FEATURE_NAMES, 1):
    fig, ax = plt.subplots(figsize=(10, 3.3))
    x = np.arange(1, len(ok_s) + 1)
    tb = ok_s.label == 1
    ax.scatter(x[tb], ok_s.loc[tb, f], s=3, color=TB_C, alpha=.6, label=f"TB (pasien 1–{nTB})")
    ax.scatter(x[~tb], ok_s.loc[~tb, f], s=3, color=NO_C, alpha=.45, label=f"Normal (pasien {nTB + 1}–{len(ok_s)})")
    ax.axvline(nTB + .5, color="k", lw=.8, ls="--")
    for m, c, x0, x1 in ((ok_s.loc[tb, f].median(), TB_C, 1, nTB), (ok_s.loc[~tb, f].median(), NO_C, nTB + 1, len(ok_s))):
        ax.hlines(m, x0, x1, color=c, lw=1.6)
    ax.set_xlim(0, len(ok_s) + 1); ax.set_xlabel("pasien ke- (kiri TB, kanan Normal; urut nomor file)"); ax.set_ylabel(f)
    ax.set_title(f"Scatter {idx}/12: {f}  (garis = median kelas; AUC latih {st.set_index('fitur').loc[f, 'auc_satu_fitur']:.3f})".replace(".", ","))
    ax.legend(fontsize=7, markerscale=3, loc="upper right")
    fig.tight_layout(); simpan(fig, f"s{idx:02d}_{f}")

fig, axs = plt.subplots(4, 3, figsize=(11, 10))
for ax, f in zip(axs.ravel(), FEATURE_NAMES):
    x = np.arange(1, len(ok_s) + 1); tb = (ok_s.label == 1).to_numpy()
    ax.scatter(x[tb], ok_s.loc[tb, f], s=1, color=TB_C, alpha=.5); ax.scatter(x[~tb], ok_s.loc[~tb, f], s=1, color=NO_C, alpha=.4)
    ax.axvline(nTB + .5, color="k", lw=.6, ls="--"); ax.set_title(f, fontsize=8); ax.tick_params(labelsize=6)
fig.suptitle("Ringkasan 12 scatter plot (x = pasien: TB kiri, Normal kanan; y = nilai fitur)", fontsize=9)
fig.tight_layout(); simpan(fig, "f18_scatter_ringkas")

# ================================================================ 7. model (Wuli)
bb = pd.read_csv(H / "4_model" / "bobot_model.csv")
fig, ax = plt.subplots(figsize=(7, 3.6))
o = bb.iloc[::-1]
ax.barh(o["fitur"], o["bobot"], color=[TB_C if v > 0 else NO_C for v in o["bobot"]])
for i, v in enumerate(o["bobot"]):
    ax.text(v + (.02 if v > 0 else -.02), i, f"{v:+.3f}".replace(".", ","), va="center", ha="left" if v > 0 else "right", fontsize=7)
ax.axvline(0, color="k", lw=.8); ax.set_xlim(-.7, 2.1)
ax.set_title("Bobot LR (fitur terstandardisasi): + mendorong ke TB, − ke Normal")
fig.tight_layout(); simpan(fig, "f19_bobot")

Xu, yu = uji_df[FEATURE_NAMES].to_numpy(), uji_df["label"].to_numpy()
pu = skor(model, Xu)
assert np.allclose(pu, uji_df["skor"].to_numpy(), atol=1e-9)
su = np.log(pu / (1 - pu))
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.2))
ss = np.linspace(-8, 6, 300)
axs[0].plot(ss, 1 / (1 + np.exp(-ss)), color="k", lw=1)
axs[0].scatter(su[yu == 0], pu[yu == 0], s=5, color=NO_C, alpha=.4, label="Normal (uji)")
axs[0].scatter(su[yu == 1], pu[yu == 1], s=8, color=TB_C, alpha=.7, label="TB (uji)")
axs[0].axhline(THR, color="#e67e22", ls="--", label=f"threshold {THR:.3f}".replace(".", ","))
axs[0].set_xlabel("skor linear s = b + Σ wᵢ x'ᵢ"); axs[0].set_ylabel("p = sigmoid(s)"); axs[0].legend(fontsize=7)
axs[0].set_title("Sigmoid: skor linear → peluang TB")
bins = np.linspace(0, 1, 41)
axs[1].hist(pu[yu == 0], bins, color=NO_C, alpha=.6, label="Normal", density=True)
axs[1].hist(pu[yu == 1], bins, color=TB_C, alpha=.6, label="TB", density=True)
axs[1].axvline(THR, color="#e67e22", ls="--"); axs[1].set_xlabel("p (peluang TB)"); axs[1].legend(fontsize=7)
axs[1].set_title("Sebaran skor data uji per kelas")
fig.tight_layout(); simpan(fig, "f20_sigmoid")
lp = langkah_prediksi(model, np.array([R["TB"]["fitur"][f] for f in FEATURE_NAMES]), THR)
ANGKA["contoh_prediksi"] = lp

# ================================================================ 8. evaluasi (Bryan)
roc = titik_roc(yu, pu)
nl = uji_df["sumber"] == "NLM"
roc_n = titik_roc(yu[nl], pu[nl])
cm = confusion(yu, pu, THR)
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8))
axs[0].plot([r["fpr"] for r in roc], [r["tpr"] for r in roc], color=TB_C, lw=1.8, label=f"semua uji, AUC {auc_rank(yu, pu):.3f}".replace(".", ","))
axs[0].plot([r["fpr"] for r in roc_n], [r["tpr"] for r in roc_n], color="#8e44ad", lw=1.2, ls="--",
            label=f"subset NLM, AUC {auc_rank(yu[nl], pu[nl]):.3f}".replace(".", ","))
axs[0].plot([0, 1], [0, 1], color="#bbb", ls=":")
axs[0].scatter(1 - cm["spesifisitas"], cm["sensitivitas"], color="k", zorder=5, label="titik kerja threshold")
axs[0].set_xlabel("FPR = 1 − spesifisitas"); axs[0].set_ylabel("TPR = sensitivitas"); axs[0].legend(fontsize=7, loc="lower right")
axs[0].set_title("Kurva ROC data uji")
M = np.array([[cm["TP"], cm["FN"]], [cm["FP"], cm["TN"]]])
axs[1].imshow(M, cmap="Blues")
for (i, j), v in np.ndenumerate(M):
    axs[1].text(j, i, f"{['TP', 'FN', 'FP', 'TN'][i * 2 + j]}\n{v}", ha="center", va="center", fontsize=11, color="w" if v > 300 else "k")
axs[1].set_xticks([0, 1], ["prediksi TB", "prediksi Normal"]); axs[1].set_yticks([0, 1], ["aktual TB", "aktual Normal"])
axs[1].set_title(f"Confusion matrix (n = {len(yu)})")
fig.tight_layout(); simpan(fig, "f21_roc_cm")

rngb = np.random.default_rng(C.SEED)
bt = {k: [] for k in ("auc", "akurasi", "sensitivitas", "spesifisitas")}
for _ in range(C.N_BOOTSTRAP):
    i = rngb.integers(0, len(yu), len(yu))
    if yu[i].min() == yu[i].max():
        continue
    c = confusion(yu[i], pu[i], THR); bt["auc"].append(auc_rank(yu[i], pu[i]))
    for kk in ("akurasi", "sensitivitas", "spesifisitas"):
        bt[kk].append(c[kk])
ci = ring["tahap5"]["ci95"]
fig, axs = plt.subplots(1, 4, figsize=(11, 2.6))
for ax, kk in zip(axs, bt):
    ax.hist(bt[kk], 30, color="#7f8c8d")
    for v in ci[kk]:
        ax.axvline(v, color=TB_C, ls="--")
    ax.set_title(f"{kk}: {ci[kk][0]:.3f}–{ci[kk][1]:.3f}".replace(".", ","), fontsize=8)
fig.suptitle("Bootstrap 1.000× data uji (garis merah = batas selang 95%)", fontsize=8.5)
fig.tight_layout(); simpan(fig, "f22_bootstrap")

ujs = uji_df.assign(p=pu)
ex = (list(ujs[(ujs.label == 1) & (ujs.p >= THR)].sort_values("p").tail(2)["file"])
      + list(ujs[(ujs.label == 1) & (ujs.p < THR)].sort_values("p").head(2)["file"])
      + list(ujs[(ujs.label == 0) & (ujs.p >= THR)].sort_values("p").tail(2)["file"])
      + list(ujs[(ujs.label == 0) & (ujs.p < THR)].sort_values("p").head(2)["file"]))
tag = ["TP", "TP", "FN", "FN", "FP", "FP", "TN", "TN"]
fig, axs = plt.subplots(2, 4, figsize=(10, 5.4))
for ax, f, t in zip(axs.ravel(), ex, tag):
    r = proses_lengkap(baca_abu(path_of(f))[0])
    ax.imshow(r["pre"]["resize"], cmap="gray"); kontur(ax, r["seg"]["paru"], "#00e676", .8)
    polos(ax, f"{t}: {f}\np = {float(ujs.set_index('file').loc[f, 'p']):.3f}".replace(".", ","))
fig.suptitle("Contoh prediksi benar dan salah di data uji", fontsize=9)
fig.tight_layout(); simpan(fig, "f23_contoh_prediksi")

# ================================================================ 9. ANALISIS TAMBAHAN: mutual information + top-k
Xl, yl, gl = latih_df[FEATURE_NAMES].to_numpy(), latih_df["label"].to_numpy(), latih_df["grup"].to_numpy()
mi_runs = np.array([mutual_info_classif(Xl, yl, n_neighbors=3, random_state=s) for s in range(10)])
mi = pd.DataFrame({"fitur": FEATURE_NAMES, "mi": mi_runs.mean(0), "mi_sd": mi_runs.std(0)})
mi = mi.merge(st[["fitur", "auc_satu_fitur"]], on="fitur").merge(bb[["fitur", "bobot"]], on="fitur")
mi = mi.sort_values("mi", ascending=False).reset_index(drop=True)
mi["peringkat"] = np.arange(1, 13)
urut = list(mi["fitur"])

fig, ax = plt.subplots(figsize=(7.5, 3.8))
o = mi.iloc[::-1]
ax.barh(o["fitur"], o["mi"], xerr=o["mi_sd"], color="#16a085")
for i, v in enumerate(o["mi"]):
    ax.text(v + .002, i, f"{v:.4f}".replace(".", ","), va="center", fontsize=7)
ax.set_xlabel("mutual information I(X;Y) [nat]"); ax.set_title("Mutual information tiap fitur dengan label TB/Normal (data latih, rata-rata 10 seed)")
fig.tight_layout(); simpan(fig, "f24_mi")


def latih_sub(cols, Xtr, ytr):
    m = latih(Xtr, ytr)
    m["fitur"] = cols
    return m


cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=C.SEED)
lipat = list(cv.split(Xl, yl, gl))
baris = []
for k in range(1, 13):
    cols = urut[:k]; ix = [FEATURE_NAMES.index(c) for c in cols]
    aucs = []
    for tr, va in lipat:
        m = latih_sub(cols, Xl[tr][:, ix], yl[tr])
        aucs.append(auc_rank(yl[va], skor(m, Xl[va][:, ix])))
    m = latih_sub(cols, Xl[:, ix], yl)
    thr = threshold_sensitivitas(yl, skor(m, Xl[:, ix]))
    p = skor(m, Xu[:, ix]); c = confusion(yu, p, thr)
    baris.append({"k": k, "fitur_ditambah": cols[-1], "cv_auc": float(np.mean(aucs)), "cv_auc_sd": float(np.std(aucs)),
                  "threshold": thr, "uji_auc": auc_rank(yu, p), "uji_akurasi": c["akurasi"],
                  "uji_sens": c["sensitivitas"], "uji_spes": c["spesifisitas"], "TP": c["TP"], "FN": c["FN"], "TN": c["TN"], "FP": c["FP"]})
tk = pd.DataFrame(baris)
terbaik = tk["cv_auc"].max()
k_pilih = int(tk.loc[tk["cv_auc"] >= terbaik - 0.005, "k"].min())        # k terkecil yang CV-AUC-nya ≤ 0,005 di bawah maksimum
cols = urut[:k_pilih]; ix = [FEATURE_NAMES.index(c) for c in cols]
mk = latih_sub(cols, Xl[:, ix], yl); thr_k = threshold_sensitivitas(yl, skor(mk, Xl[:, ix])); pk = skor(mk, Xu[:, ix])
ci_k = bootstrap(yu, pk, thr_k)

fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.4))
axs[0].errorbar(tk["k"], tk["cv_auc"], yerr=tk["cv_auc_sd"], marker="o", color="#16a085", capsize=2, label="CV-AUC latih (5 lipatan)")
axs[0].plot(tk["k"], tk["uji_auc"], marker="s", color=TB_C, label="AUC uji")
axs[0].axvline(k_pilih, color="k", ls=":", label=f"k terpilih = {k_pilih}")
axs[0].set_xticks(range(1, 13)); axs[0].set_xlabel("k = jumlah fitur teratas MI"); axs[0].set_ylabel("AUC"); axs[0].legend(fontsize=7)
axs[0].set_title("AUC vs jumlah fitur (urut MI)")
axs[1].plot(tk["k"], tk["uji_akurasi"], marker="o", label="akurasi"); axs[1].plot(tk["k"], tk["uji_sens"], marker="s", label="sensitivitas")
axs[1].plot(tk["k"], tk["uji_spes"], marker="^", label="spesifisitas"); axs[1].axvline(k_pilih, color="k", ls=":")
axs[1].set_xticks(range(1, 13)); axs[1].set_xlabel("k"); axs[1].legend(fontsize=7); axs[1].set_title("Metrik data uji vs k (threshold sens 90% di latih)")
fig.tight_layout(); simpan(fig, "f25_topk")

roc_k = titik_roc(yu, pk)
fig, ax = plt.subplots(figsize=(4.6, 4))
ax.plot([r["fpr"] for r in roc], [r["tpr"] for r in roc], color=TB_C, lw=1.6, label=f"12 fitur (model utama), AUC {auc_rank(yu, pu):.3f}".replace(".", ","))
ax.plot([r["fpr"] for r in roc_k], [r["tpr"] for r in roc_k], color="#16a085", lw=1.4, ls="--",
        label=f"top-{k_pilih} MI, AUC {auc_rank(yu, pk):.3f}".replace(".", ","))
ax.plot([0, 1], [0, 1], color="#bbb", ls=":"); ax.legend(fontsize=7, loc="lower right")
ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title("ROC: 12 fitur vs top-k MI (data uji)")
fig.tight_layout(); simpan(fig, "f26_roc_topk")

mi.to_csv(OUT / "mutual_information.csv", index=False)
tk.to_csv(OUT / "seleksi_fitur_topk.csv", index=False)
ANGKA["mi"] = mi.to_dict("records")
ANGKA["topk"] = tk.to_dict("records")
ANGKA["topk_pilih"] = {"k": k_pilih, "fitur": cols, "threshold": thr_k, "auc": auc_rank(yu, pk), **confusion(yu, pk, thr_k),
                       "ci95": ci_k, "bobot": dict(zip(cols, map(float, mk["lr"].coef_[0])))}

# ================================================================ 10. tabel lampiran semua pasien
mean, sd = model["scaler"].mean_, model["scaler"].scale_
lam = ok_s[["file", "kelas", "sumber", "bagian"] + FEATURE_NAMES + ["skor"]].copy()
lam.insert(0, "pasien_ke", np.arange(1, len(lam) + 1))
for i, f in enumerate(FEATURE_NAMES):
    lam[f"z_{f}"] = (lam[f] - mean[i]) / sd[i]
lam["prediksi"] = np.where(lam["skor"] >= THR, "TB", "Normal")
lam.to_csv(OUT / "lampiran_fitur_semua_pasien.csv", index=False, float_format="%.5f")
with pd.ExcelWriter(OUT / "lampiran_fitur_semua_pasien.xlsx") as w:
    lam[lam.kelas == "TB"].to_excel(w, sheet_name="TB", index=False)
    lam[lam.kelas == "Normal"].to_excel(w, sheet_name="Normal", index=False)
    st.to_excel(w, sheet_name="statistik_latih", index=False)
    mi.to_excel(w, sheet_name="mutual_information", index=False)
    tk.to_excel(w, sheet_name="seleksi_topk", index=False)
ANGKA["n_tb_ok"], ANGKA["n_no_ok"] = nTB, int(len(ok_s) - nTB)
ANGKA["mean_sd_latih"] = {f: [float(mean[i]), float(sd[i])] for i, f in enumerate(FEATURE_NAMES)}
ANGKA["stat_kelas_semua"] = {f: {k: [float(ok.loc[ok.label == l, f].mean()), float(ok.loc[ok.label == l, f].std())]
                                 for k, l in (("TB", 1), ("Normal", 0))} for f in FEATURE_NAMES}
ANGKA["auc_semua_data"] = {f: auc_rank(ok["label"], ok[f]) for f in FEATURE_NAMES}
ANGKA["threshold"] = THR


def _j(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


json.dump(ANGKA, open(OUT / "angka.json", "w", encoding="utf-8"), default=_j, ensure_ascii=False, indent=1)
print("selesai:", len(list(G.glob("*.png"))), "gambar; k terpilih", k_pilih, cols)
print(tk[["k", "fitur_ditambah", "cv_auc", "uji_auc", "uji_akurasi", "uji_sens", "uji_spes"]].round(3).to_string())
print(mi.round(4).to_string())
