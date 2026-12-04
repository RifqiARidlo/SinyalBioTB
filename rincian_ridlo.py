"""Buku hitung Ridlo: hitungan NYATA setiap langkah segmentasi untuk SATU rontgen (bukan hanya rumus).

Untuk Otsu 1, M1, M2 (kotak toraks + garis tengah), Otsu 2, M3 ... M8 dibuat:
  tujuan  : kenapa langkah ini ada
  aturan  : aturan yang dipakai, dalam kalimat biasa dan berurutan
  hitung  : angka rontgen ini dimasukkan ke rumus (jumlah, rata-rata, varians, total, cek)
  tabel   : tabel pendukung (mis. Otsu di beberapa t, potongan yang dibuang/dipilih)
  gambar  : [(RGB uint8, keterangan)] gambar rontgen dengan masker + grafik
Dipakai demo HTML (paru/demo.py -> tab Ridlo) dan aplikasi (app_uji.py tab 2), jadi isinya sama.
Tidak mengubah pipeline: langkah perantara dihitung ulang dengan fungsi dan parameter yang SAMA
(otsu, kupas_tepi, _label, _lingkaran dari paru/tahap2_segmentasi.py) dan dicek sama dengan keluaran segmentasi().
"""
from __future__ import annotations

import base64
import io

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from paru import config as C
from paru.tahap2_segmentasi import _label, _lingkaran, kupas_tepi

BIRU, PINK, HIJAU, KUNING, JINGGA, ABU, TOSCA = (40, 120, 255), (255, 60, 140), (40, 200, 120), (255, 211, 77), (255, 170, 40), (130, 130, 130), (40, 220, 220)
ARAH_W = {"kiri": (255, 60, 140), "kanan": (255, 140, 26), "atas": (180, 90, 255), "bawah": (40, 220, 220)}


# ================================================================ angka
def a(v, d: int = 0) -> str:
    """Format Indonesia: titik ribuan, koma desimal."""
    s = f"{v:,.{d}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def otsu_kelas(hist: np.ndarray, t: int) -> dict:
    """Semua angka Otsu di satu t: jumlah, rata-rata, varians tiap kelas dan total."""
    h = np.asarray(hist, np.float64)
    lv = np.arange(256, dtype=np.float64)
    n0, n1 = h[:t + 1].sum(), h[t + 1:].sum()
    s0, s1 = (lv[:t + 1] * h[:t + 1]).sum(), (lv[t + 1:] * h[t + 1:]).sum()
    q0, q1 = (lv[:t + 1] ** 2 * h[:t + 1]).sum(), (lv[t + 1:] ** 2 * h[t + 1:]).sum()
    N = n0 + n1
    mu0 = s0 / n0 if n0 else 0.0
    mu1 = s1 / n1 if n1 else 0.0
    v0 = q0 / n0 - mu0 ** 2 if n0 else 0.0
    v1 = q1 / n1 - mu1 ** 2 if n1 else 0.0
    muT = (s0 + s1) / N
    vT = (q0 + q1) / N - muT ** 2
    w0, w1 = n0 / N, n1 / N
    vW = w0 * v0 + w1 * v1
    vB = w0 * w1 * (mu0 - mu1) ** 2
    return {"t": t, "N": N, "n0": n0, "n1": n1, "s0": s0, "s1": s1, "q0": q0, "q1": q1, "mu0": mu0, "mu1": mu1,
            "v0": v0, "v1": v1, "muT": muT, "vT": vT, "w0": w0, "w1": w1, "vW": vW, "vB": vB}


def _hitung_otsu(o: dict, nama: str, data: str) -> tuple[str, dict]:
    t = o["t"]
    k = otsu_kelas(o["hist"], t)
    assert abs(k["vB"] - float(o["sigma_b2"][t])) < 1e-6 * max(1.0, k["vB"]), "σ²_B beda dengan pipeline"
    assert abs(k["vW"] + k["vB"] - k["vT"]) < 1e-6 * k["vT"]
    teks = (
        f"DATA: {data}\n"
        f"      N = {a(k['N'])} piksel, nilai 0–255. {nama} mencoba t = 0 … 255 dan memilih t* = {t}.\n\n"
        f"KELAS 0 = gelap (I ≤ {t})\n"
        f"  jumlah piksel  n₀ = Σ_(i≤{t}) n(i)              = {a(k['n0'])}\n"
        f"  jumlah nilai   Σ i·n(i)                         = {a(k['s0'])}\n"
        f"  rata-rata      μ₀ = {a(k['s0'])} / {a(k['n0'])}  = {a(k['mu0'], 2)}\n"
        f"  jumlah kuadrat Σ i²·n(i)                        = {a(k['q0'])}\n"
        f"  varians        σ₀² = Σ i²·n(i)/n₀ − μ₀² = {a(k['q0'] / max(k['n0'], 1), 2)} − {a(k['mu0'] ** 2, 2)} = {a(k['v0'], 2)}"
        f"   (simpangan baku σ₀ = {a(np.sqrt(k['v0']), 2)})\n\n"
        f"KELAS 1 = terang (I > {t})\n"
        f"  jumlah piksel  n₁ = Σ_(i>{t}) n(i)              = {a(k['n1'])}\n"
        f"  jumlah nilai   Σ i·n(i)                         = {a(k['s1'])}\n"
        f"  rata-rata      μ₁ = {a(k['s1'])} / {a(k['n1'])}  = {a(k['mu1'], 2)}\n"
        f"  jumlah kuadrat Σ i²·n(i)                        = {a(k['q1'])}\n"
        f"  varians        σ₁² = Σ i²·n(i)/n₁ − μ₁² = {a(k['q1'] / max(k['n1'], 1), 2)} − {a(k['mu1'] ** 2, 2)} = {a(k['v1'], 2)}"
        f"   (σ₁ = {a(np.sqrt(k['v1']), 2)})\n\n"
        f"TOTAL (semua N piksel)\n"
        f"  N  = n₀ + n₁ = {a(k['n0'])} + {a(k['n1'])} = {a(k['N'])}\n"
        f"  μ_T = ({a(k['s0'])} + {a(k['s1'])}) / {a(k['N'])} = {a(k['muT'], 2)}\n"
        f"  σ_T² = (Σ i²·n(i))/N − μ_T² = {a((k['q0'] + k['q1']) / k['N'], 2)} − {a(k['muT'] ** 2, 2)} = {a(k['vT'], 2)}\n\n"
        f"BOBOT\n"
        f"  w₀ = n₀/N = {a(k['n0'])}/{a(k['N'])} = {a(k['w0'], 4)}     w₁ = n₁/N = {a(k['w1'], 4)}     (w₀ + w₁ = 1)\n"
        f"  cek rata-rata: w₀·μ₀ + w₁·μ₁ = {a(k['w0'], 4)}·{a(k['mu0'], 2)} + {a(k['w1'], 4)}·{a(k['mu1'], 2)} = {a(k['w0'] * k['mu0'] + k['w1'] * k['mu1'], 2)} = μ_T ✓\n\n"
        f"VARIANS DI DALAM KELAS (makin kecil makin seragam)\n"
        f"  σ²_W = w₀·σ₀² + w₁·σ₁² = {a(k['w0'], 4)}·{a(k['v0'], 2)} + {a(k['w1'], 4)}·{a(k['v1'], 2)} = {a(k['vW'], 2)}\n"
        f"VARIANS ANTAR KELAS (makin besar makin terpisah)  ← yang dimaksimalkan Otsu\n"
        f"  σ²_B = w₀·w₁·(μ₀ − μ₁)² = {a(k['w0'], 4)}·{a(k['w1'], 4)}·({a(k['mu0'], 2)} − {a(k['mu1'], 2)})² = {a(k['vB'], 2)}\n"
        f"  cek: σ²_W + σ²_B = {a(k['vW'], 2)} + {a(k['vB'], 2)} = {a(k['vW'] + k['vB'], 2)} = σ_T² ✓\n"
        f"  mutu pemisahan η = σ²_B / σ_T² = {a(k['vB'], 2)} / {a(k['vT'], 2)} = {a(k['vB'] / k['vT'], 3)}"
        f"  ({a(100 * k['vB'] / k['vT'], 1)}% keragaman citra dijelaskan oleh pembagian gelap/terang)")
    return teks, k


def _tabel_otsu(o: dict) -> dict:
    t = o["t"]
    nz = np.nonzero(o["hist"])[0]
    lo, hi = int(nz.min()), int(nz.max()) - 1
    cand = sorted({min(hi, max(lo, t + d)) for d in (-60, -30, -10, 0, 10, 30, 60)})
    rows = []
    for tt in cand:
        k = otsu_kelas(o["hist"], tt)
        rows.append([tt, a(k["n0"]), a(k["n1"]), a(k["w0"], 3), a(k["mu0"], 1), a(k["v0"], 0), a(k["mu1"], 1), a(k["v1"], 0),
                     a(k["vW"], 0), a(k["vB"], 0) + ("  ← maks" if tt == t else "")])
    return {"judul": "Otsu di beberapa t: σ²_B naik sampai t*, lalu turun (σ²_W kebalikannya)",
            "kolom": ["t", "n₀", "n₁", "w₀", "μ₀", "σ₀²", "μ₁", "σ₁²", "σ²_W", "σ²_B"], "baris": rows, "sorot": cand.index(t)}


# ================================================================ gambar
def _rgb(g: np.ndarray) -> np.ndarray:
    g = np.asarray(g)
    if g.dtype == bool:
        g = g.astype(np.uint8) * 255
    return np.dstack([g.astype(np.uint8)] * 3)


def lapis(base: np.ndarray, masker: list, alpha: float = .6) -> np.ndarray:
    im = _rgb(base).astype(np.float32) if base.ndim == 2 else base.astype(np.float32)
    for m, c in masker:
        im[m] = im[m] * (1 - alpha) + np.array(c, np.float32) * alpha
    return im.clip(0, 255).astype(np.uint8)


def _garis(im: np.ndarray, kotak=None, mid=None, pita=None, skala: int = 2) -> np.ndarray:
    img = Image.fromarray(im).resize((im.shape[1] * skala, im.shape[0] * skala), Image.NEAREST)
    d = ImageDraw.Draw(img, "RGBA")
    if pita is not None:
        x0, x1, y0, y1 = pita
        d.rectangle([x0 * skala, y0 * skala, (x1 + 1) * skala, (y1 + 1) * skala], fill=(91, 227, 138, 45), outline=(91, 227, 138, 200))
    if kotak is not None:
        x0, x1, y0, y1 = kotak
        d.rectangle([x0 * skala, y0 * skala, (x1 + 1) * skala - 1, (y1 + 1) * skala - 1], outline=KUNING, width=2)
    if mid is not None and kotak is not None:
        d.line([(mid + .5) * skala, kotak[2] * skala, (mid + .5) * skala, (kotak[3] + 1) * skala], fill=(91, 227, 138), width=2)
    return np.asarray(img)


def _grafik(gambar_fn, w: float = 6.4, h: float = 3.0) -> np.ndarray:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(w, h), dpi=110, facecolor="#0f1430")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.set_facecolor("#0f1430")
    for s in ax.spines.values():
        s.set_color("#3a4378")
    ax.tick_params(colors="#c9cff0", labelsize=8)
    ax.xaxis.label.set_color("#c9cff0")
    ax.yaxis.label.set_color("#c9cff0")
    ax.title.set_color("#e6e9ff")
    gambar_fn(fig, ax)
    fig.tight_layout()
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def _leg(ax):
    lg = ax.legend(fontsize=7, facecolor="#1a2150", edgecolor="#3a4378", labelcolor="#e6e9ff", loc="upper right")
    return lg


def _grafik_otsu(o: dict, k: dict, judul: str) -> np.ndarray:
    t = o["t"]

    def f(fig, ax):
        h = o["hist"]
        ax.bar(np.arange(t + 1), h[:t + 1], width=1, color="#2878ff", label=f"kelas 0 (≤ {t}): n₀ = {a(k['n0'])}")
        ax.bar(np.arange(t + 1, 256), h[t + 1:], width=1, color="#8a93b8", label=f"kelas 1 (> {t}): n₁ = {a(k['n1'])}")
        ax.axvline(t, color="#ff3c8c", lw=2, label=f"t* = {t}")
        ax.axvline(k["mu0"], color="#7fb2ff", lw=1.5, ls="--", label=f"μ₀ = {a(k['mu0'], 1)}")
        ax.axvline(k["mu1"], color="#e6e9ff", lw=1.5, ls="--", label=f"μ₁ = {a(k['mu1'], 1)}")
        ax.axvline(k["muT"], color="#ffd34d", lw=1.2, ls=":", label=f"μ_T = {a(k['muT'], 1)}")
        ax.set_xlim(0, 255)
        ax.set_xlabel("nilai piksel i")
        ax.set_ylabel("n(i)")
        ax.set_title(judul, fontsize=9)
        ax2 = ax.twinx()
        ax2.plot(o["sigma_b2"], color="#c79bff", lw=1.4)
        ax2.plot([t], [o["sigma_b2"][t]], "o", color="#ff3c8c")
        ax2.set_yticks([])
        for s in ax2.spines.values():
            s.set_color("#3a4378")
        ax.plot([], [], color="#c79bff", label="σ²_B(t) (sumbu kanan)")
        _leg(ax)
    return _grafik(f)


# ================================================================ langkah
def buku(pre: dict, seg: dict) -> list[dict]:
    """Daftar langkah: {kode, judul, tujuan, aturan, hitung, tabel, gambar}."""
    I = pre["halus"]
    H, W = I.shape
    bt = seg["toraks"]
    x0, x1, y0, y1 = bt["kotak"]
    K = seg["kotak"]
    mid = bt["garis_tengah"]
    o1, o2 = bt["otsu"], seg["otsu"]
    out = []
    redup = (I * .45).astype(np.uint8)

    # ---------------- Otsu 1
    tks, k1 = _hitung_otsu(o1, "Otsu 1", f"SEMUA piksel citra halus I ({H}×{W}, hasil Afif sesudah CLAHE + Gaussian)")
    out.append({
        "kode": "Otsu 1", "judul": f"Otsu 1 di seluruh citra → t₁ = {o1['t']}",
        "tujuan": "Memisahkan tubuh (terang) dari latar foto (gelap) dengan ambang otomatis, supaya kotak dada bisa dicari. "
                  "Ambang tetap (mis. 100) tidak cocok untuk semua mesin rontgen; Otsu memilih ambang dari histogram foto itu sendiri.",
        "aturan": ["Hitung histogram n(i): banyak piksel bernilai i, untuk i = 0 … 255.",
                   "Untuk setiap calon t, bagi piksel jadi kelas 0 (I ≤ t) dan kelas 1 (I > t).",
                   "Hitung banyak piksel, rata-rata, dan varians setiap kelas.",
                   "Hitung σ²_B(t) = w₀·w₁·(μ₀ − μ₁)²: besar bila kedua kelompok sama-sama cukup banyak DAN rata-ratanya berjauhan.",
                   "t* = t dengan σ²_B terbesar (sama dengan varians di dalam kelas σ²_W terkecil, karena σ²_W + σ²_B = σ_T² tetap)."],
        "hitung": tks, "tabel": _tabel_otsu(o1),
        "gambar": [(lapis(I, [(I <= o1["t"], BIRU)], .55), f"biru = kelas 0 (I ≤ {o1['t']}): latar + paru; sisanya kelas 1"),
                   (_grafik_otsu(o1, k1, "histogram seluruh citra + σ²_B(t)"), "histogram, t*, rata-rata tiap kelas, dan kurva σ²_B")]})

    # ---------------- M1
    m1 = bt["tubuh"]
    assert np.array_equal(m1, I > o1["t"])
    out.append({
        "kode": "M1", "judul": "M1 · masker tubuh m₁ = [I > t₁]",
        "tujuan": "Menandai bagian foto yang berisi tubuh. Dipakai M2 untuk mencari kotak dada.",
        "aturan": [f"Setiap piksel dibandingkan dengan t₁ = {o1['t']}.", "Lebih terang dari t₁ → 1 (tubuh); selainnya → 0.",
                   "Paru sendiri gelap, jadi sebagian paru ikut 0. Tidak masalah: M2 hanya butuh proporsi tubuh per kolom/baris."],
        "hitung": (f"m₁(x, y) = [ I(x, y) > {o1['t']} ]\n"
                   f"piksel tubuh = n₁ Otsu 1 = {a(m1.sum())} dari {a(H * W)} = {a(100 * m1.mean(), 1)}%\n"
                   f"piksel 0     = {a(H * W - m1.sum())} (latar + bagian gelap paru)"),
        "tabel": None, "gambar": [(_rgb(m1), f"m₁: putih = tubuh ({a(m1.sum())} px)")]})

    # ---------------- M2 kotak + garis tengah
    col, row = bt["profil_kolom"], bt["profil_baris"]
    tau = C.PROFILE_THRESHOLD
    raw = I[y0:y1 + 1, x0:x1 + 1].astype(np.float64).mean(axis=0)
    ci = bt["intensitas_kolom"]
    lo, hi = int(C.MIDLINE_SEARCH[0] * (x1 - x0)), int(C.MIDLINE_SEARCH[1] * (x1 - x0))
    hi_e = max(hi, lo + 1)
    assert mid == x0 + lo + int(np.argmax(ci[lo:hi_e]))
    urut = np.argsort(-ci[lo:hi_e])[:3] + lo
    sisi = lambda arr, i: f"{a(arr[i], 3)} ({int(round(arr[i] * W if arr is col else arr[i] * H))} px)" if 0 <= i < len(arr) else "—"  # noqa: E731
    kn, kr = seg["kanan"], seg["kiri"]
    tepi_kanan = int(np.where(kn.any(axis=0))[0].max()) if kn.any() else None
    tepi_kiri = int(np.where(kr.any(axis=0))[0].min()) if kr.any() else None
    if tepi_kanan is not None and tepi_kiri is not None:
        aman = (f"\nPEMERIKSAAN GARIS TENGAH DI RONTGEN INI\n"
                f"  tepi kanan paru KANAN pasien (kiri gambar) = x {tepi_kanan};  tepi kiri paru KIRI pasien = x {tepi_kiri}\n"
                + (f"  garis tengah x = {mid} ada di celah antar paru ({tepi_kanan} < {mid} < {tepi_kiri}) → aman, jarak {mid - tepi_kanan} dan {tepi_kiri - mid} px"
                   if tepi_kanan < mid < tepi_kiri else
                   f"  garis tengah x = {mid} TIDAK di celah antar paru; sisi paru tetap ditentukan PUSAT potongan, jadi hasil masih benar "
                   f"selama pusat paru kanan < {mid} < pusat paru kiri"))
    else:
        aman = "\nPEMERIKSAAN: paru tidak lengkap (QC gagal), jadi garis tengah tidak bisa dicek."
    out.append({
        "kode": "M2", "judul": f"M2 · kotak toraks K (x {x0}–{x1}, y {y0}–{y1}) dan garis tengah x = {mid}",
        "tujuan": "Kotak K membuang latar, huruf, dan bahu di luar dada, sehingga Otsu 2 hanya melihat isi dada. "
                  "Garis tengah (tulang belakang) dipakai di M7 untuk menentukan potongan mana paru kanan dan mana paru kiri.",
        "aturan": [f"Profil kolom P_x(x) = (banyak piksel tubuh di kolom x) / {H}. Profil baris P_y(y) sama untuk baris.",
                   f"Kolom PERTAMA dan TERAKHIR yang P_x > τ = {a(tau, 2)} (lebih dari {int(tau * 100)}% kolomnya tubuh) → x₀ dan x₁. Baris dengan P_y → y₀ dan y₁.",
                   "Garis tengah: rata-rata kecerahan I setiap kolom DI DALAM kotak → Ī(x).",
                   "Ī(x) dihaluskan dengan rata-rata 9 kolom bertetangga, supaya satu kolom terang (kabel, tepi tulang, label) tidak menang sendiri.",
                   f"Hanya kolom di {int(C.MIDLINE_SEARCH[0] * 100)}–{int(C.MIDLINE_SEARCH[1] * 100)}% LEBAR KOTAK yang boleh dipilih "
                   f"(bukan 25%: 25% itu τ untuk kotak). Alasannya: tulang belakang selalu dekat tengah dada, sedangkan dinding dada dan lengan di pinggir kotak juga terang dan bisa menang.",
                   "x_tengah = kolom dengan Ī terbesar di rentang itu (tulang belakang + mediastinum = pita paling terang).",
                   "Garis tengah TIDAK harus tepat: cukup jatuh di antara dua paru. Di M7 sisi potongan ditentukan oleh PUSAT potongan, bukan piksel per piksel. "
                   "Bila garis tengah salah total (pasien miring, jantung sangat terang), kedua paru masuk satu sisi → hanya 1 paru terpilih → QC gagal → foto tidak dipakai, bukan diam-diam salah."],
        "hitung": (f"KOTAK DARI PROFIL (τ = {a(tau, 2)})\n"
                   f"  P_x(x₀−1 = {x0 - 1}) = {sisi(col, x0 - 1)} ≤ τ    P_x(x₀ = {x0}) = {sisi(col, x0)} > τ\n"
                   f"  P_x(x₁ = {x1}) = {sisi(col, x1)} > τ    P_x(x₁+1 = {x1 + 1}) = {sisi(col, x1 + 1)} ≤ τ\n"
                   f"  P_y(y₀−1 = {y0 - 1}) = {sisi(row, y0 - 1)} ≤ τ    P_y(y₀ = {y0}) = {sisi(row, y0)} > τ\n"
                   f"  P_y(y₁ = {y1}) = {sisi(row, y1)} > τ    P_y(y₁+1 = {y1 + 1}) = {sisi(row, y1 + 1)} ≤ τ\n"
                   f"  (— = di luar citra: kotak menyentuh tepi foto)\n"
                   f"  kotak K = {x1 - x0 + 1} × {y1 - y0 + 1} = {a(K.sum())} piksel = {a(100 * K.mean(), 1)}% citra\n\n"
                   f"GARIS TENGAH\n"
                   f"  lebar kotak (x₁ − x₀) = {x1} − {x0} = {x1 - x0}\n"
                   f"  rentang cari: lo = int({a(C.MIDLINE_SEARCH[0], 2)} × {x1 - x0}) = {lo},  hi = int({a(C.MIDLINE_SEARCH[1], 2)} × {x1 - x0}) = {hi}"
                   f"  → kolom x = {x0 + lo} … {x0 + hi_e - 1}\n"
                   f"  Ī(x) = rata-rata I kolom x di baris {y0}–{y1}, lalu dirata-rata 9 kolom\n"
                   + "".join(f"  peringkat {j + 1}: x = {x0 + c}  Ī mentah = {a(raw[c], 1)}  Ī halus = {a(ci[c], 1)}\n" for j, c in enumerate(urut))
                   + f"  → x_tengah = {mid}\n"
                   f"  pembanding di luar rentang: Ī halus maks seluruh kotak = {a(ci.max(), 1)} di x = {x0 + int(np.argmax(ci))}"
                   + ("  (sama dengan pilihan)" if x0 + int(np.argmax(ci)) == mid else "  (inilah kenapa rentang cari dibatasi)")
                   + aman),
        "tabel": None,
        "gambar": [(_garis(_rgb(m1), (x0, x1, y0, y1), mid, (x0 + lo, x0 + hi_e - 1, y0, y1)),
                    "m₁ + kotak K (kuning) + rentang cari garis tengah (hijau muda) + garis tengah (hijau)"),
                   (_grafik(lambda fig, ax: (ax.plot(col, color="#9fb0ff", lw=1.4, label="P_x (kolom)"), ax.plot(row, color="#ff8c1a", lw=1.2, label="P_y (baris)"),
                                             ax.axhline(tau, color="#ff3c8c", ls="--", lw=1.2, label=f"τ = {a(tau, 2)}"),
                                             [ax.axvline(v, color="#ffd34d", lw=1, ls=":") for v in (x0, x1)],
                                             ax.set_xlim(0, max(H, W) - 1), ax.set_ylim(0, 1.02), ax.set_xlabel("x (kolom) atau y (baris)"),
                                             ax.set_ylabel("proporsi tubuh"), ax.set_title(f"profil tubuh: kolom x {x0}–{x1} dan baris y {y0}–{y1} > τ", fontsize=9), _leg(ax))),
                    "profil kolom dan baris; garis titik kuning = x₀ dan x₁"),
                   (_grafik(lambda fig, ax: (ax.plot(np.arange(x0, x1 + 1), raw, color="#5d6589", lw=1, label="Ī(x) mentah"),
                                             ax.plot(np.arange(x0, x1 + 1), ci, color="#9fb0ff", lw=1.8, label="Ī(x) dirata-rata 9 kolom"),
                                             ax.axvspan(x0 + lo, x0 + hi_e - 1, color="#5be38a", alpha=.15, label=f"rentang cari {int(C.MIDLINE_SEARCH[0] * 100)}–{int(C.MIDLINE_SEARCH[1] * 100)}%"),
                                             ax.axvline(mid, color="#5be38a", lw=2, label=f"x_tengah = {mid}"),
                                             ax.set_xlabel("x (kolom)"), ax.set_ylabel("rata-rata kecerahan"),
                                             ax.set_title("garis tengah = kolom paling terang di rentang cari", fontsize=9), _leg(ax))),
                    "kecerahan rata-rata per kolom di dalam kotak")]})

    # ---------------- Otsu 2
    tks2, k2 = _hitung_otsu(o2, "Otsu 2", f"HANYA piksel I di dalam kotak K ({x1 - x0 + 1}×{y1 - y0 + 1}); latar di luar kotak tidak ikut")
    im2 = lapis(np.where(K, I, redup), [((I <= o2["t"]) & K, BIRU)], .55)
    out.append({
        "kode": "Otsu 2", "judul": f"Otsu 2 di dalam kotak → t₂ = {o2['t']}",
        "tujuan": "Di dalam dada pemisahnya lain: paru (udara, gelap) vs jaringan, jantung, tulang (terang). Latar hitam sudah dibuang oleh kotak, "
                  "jadi histogramnya tidak lagi ditarik oleh latar dan t₂ jatuh di antara paru dan jaringan.",
        "aturan": ["Rumus dan langkah sama persis dengan Otsu 1.", "Yang beda hanya data masuknya: piksel di dalam kotak K saja."],
        "hitung": tks2 + (f"\n\nBEDA DENGAN OTSU 1: t₁ = {o1['t']} (N = {a(k1['N'])}) → t₂ = {o2['t']} (N = {a(k2['N'])})"
                          + (" — sama karena kotak = seluruh citra (foto terpotong rapat)." if o1["t"] == o2["t"] else "")),
        "tabel": _tabel_otsu(o2),
        "gambar": [(_garis(im2, (x0, x1, y0, y1), skala=1), f"biru = kelas 0 di dalam kotak (I ≤ {o2['t']}); redup = di luar kotak, tidak dihitung"),
                   (_grafik_otsu(o2, k2, "histogram di dalam kotak + σ²_B(t)"), "histogram kotak, t*, rata-rata tiap kelas, σ²_B")]})

    # ---------------- M3
    G = seg["gelap"]
    assert np.array_equal(G, (I <= o2["t"]) & K)
    ng = _label(G)[1]
    out.append({
        "kode": "M3", "judul": "M3 · masker gelap G = [I ≤ t₂] ∧ K",
        "tujuan": "Kandidat paru = daerah gelap (berisi udara) di dalam dada.",
        "aturan": [f"Piksel di dalam kotak dengan I ≤ t₂ = {o2['t']} → 1.", "Piksel di luar kotak → 0.",
                   "G masih kotor: udara di samping tubuh, ketiak, leher, trakea juga gelap. M4–M7 membersihkannya dengan aturan POSISI dan BENTUK."],
        "hitung": (f"G = [ I ≤ {o2['t']} ] ∧ K\n"
                   f"piksel G = n₀ Otsu 2 = {a(G.sum())} dari {a(K.sum())} piksel kotak = {a(100 * G.sum() / K.sum(), 1)}%\n"
                   f"potongan terpisah (8 tetangga) = {ng}"
                   + (f"   (tanpa Gaussian: {seg['n_komponen']['tanpa_halus']} potongan → itulah gunanya tahap Afif)" if seg["n_komponen"].get("tanpa_halus") else "")),
        "tabel": None, "gambar": [(_garis(lapis(I, [(G, BIRU)]), (x0, x1, y0, y1), skala=1), f"G (biru): {a(G.sum())} px, {ng} potongan")]})

    # ---------------- M4 kupas tepi
    g = G[y0:y1 + 1, x0:x1 + 1].astype(np.uint8)
    hh, ww = g.shape
    b = C.KUPAS_BINGKAI
    gj = g.copy()
    gj[:b, :] = gj[-b:, :] = 1
    gj[:, :b] = gj[:, -b:] = 1
    mh = C.KUPAS_MAKS_ATAS_BAWAH * hh

    def jalan(arr, axis, maks):
        run = np.cumprod(arr, axis=axis)
        p = run.sum(axis=axis, keepdims=True)
        return (run > 0) & (p <= maks), p

    arah = {}
    batal = {}
    for nm, (arr, ax_, mk, balik) in {"kiri": (gj, 1, ww, None), "kanan": (gj[:, ::-1], 1, ww, "x"),
                                      "atas": (gj, 0, mh, None), "bawah": (gj[::-1], 0, mh, "y")}.items():
        m, p = jalan(arr, ax_, mk)
        if balik == "x":
            m = m[:, ::-1]
        elif balik == "y":
            m = m[::-1]
        arah[nm] = m & (g > 0)
        batal[nm] = int(((p > mk) & (p > b)).sum())
    luar_k = np.zeros_like(G)
    luar_k[y0:y1 + 1, x0:x1 + 1] = arah["kiri"] | arah["kanan"] | arah["atas"] | arah["bawah"]
    luar = kupas_tepi(G, bt["kotak"])
    assert np.array_equal(luar, luar_k)
    D = G & ~luar
    yc = (y0 + y1) // 2
    r_ = gj[yc - y0]
    L_kiri = int(np.cumprod(r_).sum())
    L_kanan = int(np.cumprod(r_[::-1]).sum())
    def _satu(L, awal, langkah):
        akhir = awal + langkah * (L - 1)
        if L >= ww:
            return f"seluruh baris gelap ({L} px) → semuanya luar"
        return (f"x = {awal} … {akhir} gelap berturut-turut ({L} px), x = {akhir + langkah} terang → berhenti; "
                f"piksel G di lintasan ini = luar, sisanya ke arah dalam aman")
    contoh = (f"CONTOH SATU BARIS (y = {yc}, tengah kotak)\n"
              f"  dari kiri : {_satu(L_kiri, x0, 1)}\n"
              f"  dari kanan: {_satu(L_kanan, x1, -1)}\n"
              f"  ({b} px pertama dari tepi selalu dianggap gelap = bingkai, supaya garis/label putih di pinggir foto tidak menghentikan kupas)\n")
    vis = np.where(K, I, redup)
    vis = lapis(vis, [(D, BIRU)] + [(_ke_penuh(arah[nm], G.shape, bt["kotak"]), ARAH_W[nm]) for nm in ("kiri", "kanan", "atas", "bawah")], .6)
    out.append({
        "kode": "M4", "judul": "M4 · kupas tepi: buang gelap yang tersambung lurus ke tepi kotak",
        "tujuan": "Udara di LUAR tubuh (samping, ketiak, leher) sama gelapnya dengan paru, tetapi bedanya: udara luar tersambung ke tepi kotak "
                  "tanpa terhalang apa-apa, sedangkan paru selalu dikelilingi dinding dada yang terang.",
        "aturan": [f"Bingkai {b} px paling luar kotak dianggap gelap (abaikan garis/label putih di pinggir foto).",
                   "Dari setiap tepi (kiri, kanan, atas, bawah) berjalan lurus ke dalam, baris demi baris / kolom demi kolom.",
                   "Selama piksel masih gelap → ditandai 'luar'. Begitu bertemu piksel terang pertama (dinding dada) → berhenti; sisa baris itu aman.",
                   "Dari kiri/kanan: tanpa batas panjang (paru selalu terlindung dinding dada + lengan).",
                   f"Dari atas/bawah: bila lintasan gelap lebih panjang dari {int(C.KUPAS_MAKS_ATAS_BAWAH * 100)}% tinggi kotak, kupas DIBATALKAN untuk kolom itu "
                   "(itu puncak/dasar paru yang menyentuh tepi foto, bukan udara luar).",
                   "luar = gabungan 4 arah. D = G tanpa luar."],
        "hitung": (contoh +
                   f"\nBATAS PANJANG\n  kiri/kanan: tanpa batas (lebar kotak {ww} px)\n"
                   f"  atas/bawah: L_max = {a(C.KUPAS_MAKS_ATAS_BAWAH, 2)} × tinggi kotak {hh} = {a(mh, 1)} px\n"
                   f"  kolom yang kupasnya dibatalkan karena lintasan > L_max: atas {batal['atas']}, bawah {batal['bawah']}\n\n"
                   f"HASIL PER ARAH (piksel G yang terkupas; satu piksel bisa terkupas dari 2 arah)\n"
                   f"  kiri {a(arah['kiri'].sum())} · kanan {a(arah['kanan'].sum())} · atas {a(arah['atas'].sum())} · bawah {a(arah['bawah'].sum())}\n"
                   f"  gabungan 'luar' = {a(luar.sum())} px\n"
                   f"  D = G − luar = {a(G.sum())} − {a(luar.sum())} = {a(D.sum())} px"),
        "tabel": None,
        "gambar": [(_garis(vis, (x0, x1, y0, y1), skala=1), "dikupas: pink dari kiri, jingga dari kanan, ungu dari atas, toska dari bawah; biru = D (tersisa)")]})

    # ---------------- M5 kontak tepi
    se = _lingkaran(C.ERODE_RADIUS)
    E = cv2.erode(D.astype(np.uint8), se) > 0
    lab, n = _label(E)
    T = K & ~(cv2.erode(K.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    rows, ud, kd, kc = [], [], [], []
    for k in range(1, n + 1):
        m = lab == k
        ar = int(m.sum())
        kt = int((m & T).sum())
        bts = C.AIR_CONTACT_RATIO * np.sqrt(ar)
        if ar < 20:
            kep = "diabaikan (< 20 px)"
            kc.append(k)
        elif kt > bts:
            kep = "UDARA LUAR → dibuang"
            ud.append(k)
        else:
            kep = "kandidat paru"
            kd.append(k)
        rows.append((ar, kt, bts, kep))
    rows.sort(key=lambda r: -r[0])
    A_ = (cv2.dilate(np.isin(lab, kd).astype(np.uint8), se) > 0) & D
    assert np.array_equal(A_, seg["tanpa_udara"])
    tab5 = {"judul": "setiap potongan sesudah erosi (terbesar dulu)", "kolom": ["no", "luas |C|", "kontak |C ∧ T|", f"batas {C.AIR_CONTACT_RATIO}·√luas", "keputusan"],
            "baris": [[i + 1, a(r[0]), a(r[1]), a(r[2], 1), r[3]] for i, r in enumerate(rows[:12])], "sorot": None}
    contoh5 = ""
    if rows:
        r0 = rows[0]
        contoh5 = (f"\nCONTOH potongan terbesar: luas = {a(r0[0])} px → √luas = {a(np.sqrt(r0[0]), 1)}; kontak = {a(r0[1])} px; "
                   f"{a(r0[1])} {'>' if r0[1] > r0[2] else '≤'} {a(r0[2], 1)} → {r0[3]}")
    vis5 = lapis(np.where(K, I, redup), [(np.isin(lab, ud), PINK), (np.isin(lab, kd), HIJAU), (np.isin(lab, kc), ABU), (T, KUNING)], .65)
    out.append({
        "kode": "M5", "judul": "M5 · erosi → potongan → aturan kontak tepi → kembalikan bentuk (A)",
        "tujuan": "Sisa udara luar kadang tersambung ke paru lewat celah tipis sehingga lolos M4. Erosi memutus sambungan tipis, "
                  "lalu setiap potongan dinilai: udara luar menempel PANJANG di tepi kotak, paru paling-paling menyentuh sedikit.",
        "aturan": [f"Erosi D dengan cakram radius {C.ERODE_RADIUS} px: piksel tetap 1 hanya bila SEMUA tetangga dalam cakram 1 → jembatan ≤ {2 * C.ERODE_RADIUS} px putus.",
                   "Beri nomor setiap potongan (8 tetangga).",
                   "Cincin tepi T = 2 px paling luar kotak.",
                   "Untuk setiap potongan: kontak = banyak pikselnya yang ada di T; batas = 1,0 × √luas (sisi persegi dengan luas sama, supaya satuan panjang dibanding panjang).",
                   "kontak > batas → udara luar, dibuang. Luas < 20 px → bintik, diabaikan. Selainnya → kandidat paru.",
                   f"Kandidat dikembalikan ke bentuk asli: dilasi cakram yang sama, lalu ∧ D → A."],
        "hitung": (f"E = D ⊖ cakram r{C.ERODE_RADIUS}: {a(D.sum())} → {a(E.sum())} px, {n} potongan\n"
                   f"T (cincin tepi kotak) = {a(T.sum())} px\n"
                   f"udara luar dibuang: {len(ud)} potongan · kandidat paru: {len(kd)} · bintik diabaikan: {len(kc)}"
                   + contoh5 +
                   f"\nA = (kandidat ⊕ cakram r{C.ERODE_RADIUS}) ∧ D = {a(A_.sum())} px"
                   + ("\nCATATAN: T kosong (kotak = seluruh citra), aturan kontak tidak bisa bekerja; hanya M4 yang membuang udara." if T.sum() == 0 else "")),
        "tabel": tab5,
        "gambar": [(_garis(vis5, (x0, x1, y0, y1), skala=1), "hijau = kandidat paru, pink = udara luar (dibuang), abu = bintik, kuning = cincin tepi T"),
                   (_garis(lapis(I, [(A_, HIJAU)]), (x0, x1, y0, y1), skala=1), f"A (bentuk dikembalikan): {a(A_.sum())} px")]})

    # ---------------- M6 closing
    S = seg["tersambung"]
    nA, nS = _label(A_)[1], _label(S)[1]
    out.append({
        "kode": "M6", "judul": "M6 · closing: sambung paru yang terpotong bayangan iga",
        "tujuan": "Bayangan iga yang terang memotong paru menjadi beberapa potongan. Tanpa disambung, M7 hanya akan memilih satu potongan dan sisa paru hilang.",
        "aturan": [f"Dilasi A dengan cakram radius {C.CLOSE_RADIUS} px: setiap piksel 1 'menebal' {C.CLOSE_RADIUS} px → celah ≤ ~{2 * C.CLOSE_RADIUS} px tertutup.",
                   f"Erosi dengan cakram yang sama: tepi luar kembali ke tempat semula, tetapi celah yang sudah tertutup tetap tertutup.",
                   "Batasi tetap di dalam kotak (∧ K)."],
        "hitung": (f"S = ((A ⊕ cakram r{C.CLOSE_RADIUS}) ⊖ cakram r{C.CLOSE_RADIUS}) ∧ K\n"
                   f"A = {a(A_.sum())} px, {nA} potongan  →  S = {a(S.sum())} px, {nS} potongan\n"
                   f"piksel yang ditambah closing (celah & lekukan) = {a((S & ~A_).sum())} px"
                   + (f"\n{a((A_ & ~S).sum())} px A hilang (bagian A di luar kotak? seharusnya 0)" if (A_ & ~S).sum() else "")),
        "tabel": None,
        "gambar": [(_garis(lapis(I, [(A_, HIJAU), (S & ~A_, TOSCA)]), (x0, x1, y0, y1), skala=1), "hijau = A, toska = ditambah closing (celah iga)")]})

    # ---------------- M7 pilih terbesar per sisi
    labc, nc = _label(S)
    terbaik = {"kanan": (0, 0), "kiri": (0, 0)}
    info = []
    for k in range(1, nc + 1):
        m = labc == k
        ar = int(m.sum())
        cy, cx = ndi.center_of_mass(m)
        ok_l = ar >= C.MIN_LUNG_FRACTION * H * W
        ok_y = C.LUNG_Y_RANGE[0] * H <= cy <= C.LUNG_Y_RANGE[1] * H
        sd = "kanan" if cx < mid else "kiri"
        if ok_l and ok_y:
            terbaik[sd] = max(terbaik[sd], (ar, k))
        info.append((k, ar, cy, cx, ok_l, ok_y, sd))
    pilih = {k for _, k in terbaik.values() if k > 0}
    assert np.array_equal(np.isin(labc, list(pilih)), seg["dua_terbesar"])
    rows7 = []
    for k, ar, cy, cx, ok_l, ok_y, sd in sorted(info, key=lambda r: -r[1]):
        if k in pilih:
            kep = f"DIPILIH: terbesar di sisi {sd} pasien"
        elif not ok_l:
            kep = f"dibuang: luas < {int(C.MIN_LUNG_FRACTION * 100)}% citra"
        elif not ok_y:
            kep = f"dibuang: pusat y di luar {int(C.LUNG_Y_RANGE[0] * 100)}–{int(C.LUNG_Y_RANGE[1] * 100)}% tinggi"
        else:
            kep = f"dibuang: ada yang lebih besar di sisi {sd}"
        rows7.append([len(rows7) + 1, a(ar), a(100 * ar / (H * W), 2), a(cy, 1), a(cx, 1), f"{a(cx, 1)} {'<' if cx < mid else '≥'} {mid} → {sd}",
                      "ya" if ok_l else "TIDAK", "ya" if ok_y else "TIDAK", kep])
    lmin = C.MIN_LUNG_FRACTION * H * W
    out.append({
        "kode": "M7", "judul": "M7 · pilih 1 potongan terbesar di setiap sisi garis tengah",
        "tujuan": "Manusia punya tepat 2 paru, satu di setiap sisi tulang belakang, dan paru adalah ruang gelap TERBESAR di sisinya. "
                  "Sisa potongan (trakea, bayangan perut, sisa udara) dibuang.",
        "aturan": [f"Syarat luas: |C| ≥ {int(C.MIN_LUNG_FRACTION * 100)}% citra = {a(C.MIN_LUNG_FRACTION, 2)} × {a(H * W)} = {a(lmin)} px.",
                   f"Syarat posisi: pusat y potongan di {int(C.LUNG_Y_RANGE[0] * 100)}–{int(C.LUNG_Y_RANGE[1] * 100)}% tinggi = y {a(C.LUNG_Y_RANGE[0] * H, 1)} – {a(C.LUNG_Y_RANGE[1] * H, 1)} "
                   "(bukan leher di atas, bukan perut di bawah).",
                   f"Sisi: pusat x < garis tengah ({mid}) → paru KANAN pasien (kiri gambar, konvensi foto PA); selainnya paru KIRI pasien.",
                   "Dari yang lolos kedua syarat, ambil 1 yang PALING LUAS di setiap sisi."],
        "hitung": (f"S punya {nc} potongan.\n"
                   f"terpilih: kanan = {a(terbaik['kanan'][0])} px, kiri = {a(terbaik['kiri'][0])} px → total {a(seg['dua_terbesar'].sum())} px\n"
                   f"dibuang: {nc - len(pilih)} potongan, {a(S.sum() - seg['dua_terbesar'].sum())} px"),
        "tabel": {"judul": "setiap potongan sesudah closing", "kolom": ["no", "luas", "% citra", "pusat y", "pusat x", "sisi", "luas ≥ 3%?", "pusat y 15–85%?", "keputusan"],
                  "baris": rows7[:12], "sorot": None},
        "gambar": [(_garis(lapis(I, [(S & ~seg["dua_terbesar"], ABU), (seg["kanan"] & seg["dua_terbesar"], (80, 80, 235)), (seg["kiri"] & seg["dua_terbesar"], JINGGA)]),
                           (x0, x1, y0, y1), mid, skala=1), "biru = paru kanan pasien, jingga = paru kiri pasien, abu = dibuang, garis hijau = garis tengah")]})

    # ---------------- M8 isi lubang + QC
    dua = seg["dua_terbesar"]
    paru = seg["paru"]
    lub = paru & ~dua
    lk, li = int((seg["kanan"] & ~dua).sum()), int((seg["kiri"] & ~dua).sum())
    lo_q, hi_q = C.LUNG_AREA_RANGE
    out.append({
        "kode": "M8", "judul": "M8 · isi lubang + QC",
        "tujuan": "Bercak TB yang TERANG di dalam paru lolos Otsu sebagai 'terang', sehingga jadi lubang di masker. Justru itu tanda penyakitnya, "
                  "jadi harus ikut dihitung fitur Arya. QC menolak hasil yang tidak masuk akal supaya tidak diam-diam salah.",
        "aturan": ["Untuk setiap paru: 'air' dituang dari tepi citra lewat piksel 0. Piksel 0 yang tidak bisa dicapai air = terkurung penuh oleh paru = lubang → dijadikan 1.",
                   "QC lolos bila tepat 2 paru ditemukan DAN luas kedua paru "
                   f"{int(lo_q * 100)}–{int(hi_q * 100)}% citra.",
                   f"Luas < {int(lo_q * 100)}% → segmentasi pecah; > {int(hi_q * 100)}% → udara luar ikut. Foto yang gagal QC tidak dipakai melatih/menilai model."],
        "hitung": (f"lubang diisi: paru kanan +{a(lk)} px, paru kiri +{a(li)} px\n"
                   f"paru akhir = {a(dua.sum())} + {a(lk + li)} = {a(paru.sum())} px (kanan {a(seg['kanan'].sum())}, kiri {a(seg['kiri'].sum())})\n"
                   f"luas = {a(paru.sum())} / {a(H * W)} = {a(100 * paru.sum() / (H * W), 1)}%   syarat {int(lo_q * 100)}–{int(hi_q * 100)}%\n"
                   f"jumlah paru = {seg['n_komponen']['paru']} (syarat 2)\n"
                   f"QC: {'LOLOS' if seg['ok'] else 'GAGAL: ' + seg['alasan']}"),
        "tabel": None,
        "gambar": [(_garis(lapis(I, [(seg["kanan"] & ~lub, (80, 80, 235)), (seg["kiri"] & ~lub, JINGGA), (lub, KUNING)]), (x0, x1, y0, y1), skala=1),
                    f"paru akhir; kuning = lubang yang diisi ({a(lub.sum())} px)")]})
    return out


def _ke_penuh(m_kotak: np.ndarray, shape, kotak) -> np.ndarray:
    x0, x1, y0, y1 = kotak
    out = np.zeros(shape, bool)
    out[y0:y1 + 1, x0:x1 + 1] = m_kotak
    return out


# ================================================================ untuk demo HTML
def png_uri(im: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(im).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def untuk_demo(pre: dict, seg: dict) -> list[dict]:
    """Sama dengan buku(), gambar diubah jadi data URI PNG."""
    return [{**s, "gambar": [[png_uri(im), cap, round(im.shape[1] / im.shape[0], 2)] for im, cap in s["gambar"]]} for s in buku(pre, seg)]


# ================================================================ untuk aplikasi Streamlit (app_uji.py tab 2)
def tampilkan_st(pre: dict, seg: dict, nama: str = "") -> None:
    """Isi SAMA dengan kartu 'Hitungan nyata' di demo HTML (tab Ridlo)."""
    import hashlib

    import pandas as pd
    import streamlit as st

    @st.cache_data(max_entries=6, show_spinner="Menghitung ulang Otsu dan M1–M8 untuk rontgen ini …")
    def _buku(kunci: str, _pre: dict, _seg: dict) -> list:
        return buku(_pre, _seg)

    kunci = nama + "_" + hashlib.md5(np.ascontiguousarray(pre["halus"]).tobytes()).hexdigest()
    B = _buku(kunci, pre, seg)
    st.markdown("#### 📒 Hitungan nyata langkah demi langkah (rontgen ini)")
    st.caption("Bukan hanya rumus: setiap langkah menunjukkan tujuan, aturan yang dipakai, lalu angka rontgen ini dimasukkan ke rumus "
               "(banyak piksel, jumlah, rata-rata, varians, total, dan cek), plus gambarnya. Dihitung ulang dengan fungsi dan parameter "
               "yang sama dengan pipeline dan dicek sama dengan hasilnya. Isinya sama dengan demo HTML (menu 1).")
    for i, b in enumerate(B):
        with st.expander(b["judul"], expanded=i == 0):
            st.success(f"🎯 **Tujuan:** {b['tujuan']}")
            st.markdown("**📏 Aturan yang dipakai**\n" + "\n".join(f"{j + 1}. {t}" for j, t in enumerate(b["aturan"])))
            st.markdown("**🧮 Hitungan dengan angka rontgen ini**")
            st.code(b["hitung"], language=None)
            T = b.get("tabel")
            if T:
                st.caption(T["judul"])
                df = pd.DataFrame(T["baris"], columns=T["kolom"]).astype(str)
                if T.get("sorot") is not None:
                    j = T["sorot"]
                    st.dataframe(df.style.apply(lambda r: ["font-weight:700;background-color:rgba(61,90,254,.25)" if r.name == j else "" for _ in r], axis=1),
                                 hide_index=True, width="stretch")
                else:
                    st.dataframe(df, hide_index=True, width="stretch")
            g = b["gambar"]
            cols = st.columns([max(1.0, im.shape[1] / im.shape[0]) for im, _ in g])
            for c, (im, cap) in zip(cols, g):
                c.image(im, caption=cap, width="stretch")
