"""Aplikasi uji: drag-and-drop satu rontgen, lihat setiap tahap sampai keputusan TB / Normal, lengkap dengan
input vs output, matriks piksel, rumus, dan hitungan di titik yang dipilih. Isinya sama dengan hasil/demo_paru.html,
tetapi untuk rontgen apa pun yang diunggah.

Jalankan lewat MULAI.bat menu 2, atau:
    .venv\\Scripts\\python.exe -m streamlit run app_uji.py

Semua perhitungan memakai fungsi yang SAMA dengan pipeline (paru/satu_citra.py + model hasil/4_model/model.pkl),
jadi skor rontgen dari data uji sama persis dengan hasil/5_evaluasi/skor_uji.csv.
Coba citra dari folder data_uji_holdout\\ (20% data yang tidak dipakai melatih). Alat belajar, bukan alat diagnosis.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from paru import config as C  # noqa: E402
from paru.satu_citra import proses_lengkap  # noqa: E402
from paru.tahap1_praproses import clahe_satu_petak, grayscale, kernel_gauss, resize_tetangga  # noqa: E402
from paru.tahap2_segmentasi import otsu  # noqa: E402
from paru.tahap3_fitur import FEATURE_NAMES, arti_fitur  # noqa: E402
from paru.tahap4_model import langkah_prediksi, muat_model  # noqa: E402
from paru.tahap5_evaluasi import auc_rank, confusion  # noqa: E402
from paru.demo import kode_sumber  # noqa: E402
import belajar  # noqa: E402
import materi  # noqa: E402

ROOT = Path(__file__).resolve().parent
HASIL = ROOT / "hasil" if (ROOT / "hasil" / "4_model" / "model.pkl").exists() else ROOT / "hasil_uji"   # hasil_uji = data sintetis
HOLDOUT = ROOT / "data_uji_holdout"
N = C.TARGET_SIZE

PINK, BLUE, NBLUE, GOOD, WARN = "#e8407f", "#3d5afe", "#2f6bf0", "#3fd3a3", "#f2a65a"
KANAN, KIRI = (80, 80, 235), (235, 140, 50)
BG, FG, GRID = "#131937", "#c9cff0", "#323a68"

st.set_page_config(page_title="TBChestXray", page_icon="🫁", layout="wide")
st.markdown("""<style>
.vonis{border-radius:14px;padding:18px 20px;color:#fff;min-height:140px;display:flex;flex-direction:column;justify-content:center;gap:6px}
.vonis .v1{font-size:1.9rem;font-weight:800;line-height:1.1}
.vonis .v2{font-size:.95rem;opacity:.92}
.vonis.tb{background:linear-gradient(120deg,#b8285f,#e8407f)}
.vonis.nr{background:linear-gradient(120deg,#2a3fd4,#3d7bff)}
.vonis.na{background:linear-gradient(120deg,#6b4a12,#b07a20)}
.kunci{border:2px solid transparent;border-radius:14px;background:linear-gradient(#131937,#131937) padding-box,linear-gradient(100deg,#6f8bff,#a678ff,#ff6fa6) border-box;padding:10px 14px;margin:4px 0 12px}
.kunci .t{font-size:.72rem;letter-spacing:.12em;color:#ff6fa6;font-weight:700}
.kunci .g{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px;margin-top:6px}
.kunci .c{background:#1c2452;border-radius:10px;padding:7px 10px}
.kunci .c b{display:block;font-size:1.25rem;color:#9fb0ff}
.kunci .c.tb b{color:#ff8dbb}.kunci .c.nr b{color:#8fb0ff}.kunci .c.ok b{color:#3fd3a3}
.kunci .c span{font-size:.8rem;color:#c9cff0}
.leg{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:.8rem;color:#aab3dc;margin:2px 0 8px}
.leg i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px;vertical-align:-1px}
[data-testid=stTable] th,[data-testid=stTable] td{padding:2px 5px!important;font-size:.76rem}
.mudah{background:#171a3d;border-left:4px solid #7d8fff;border-radius:10px;padding:10px 14px;margin-bottom:10px}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- pembantu
def f(v, d: int = 3) -> str:
    """Angka gaya Indonesia: koma desimal, titik ribuan."""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    s = f"{v:,.{d}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def pc(v, d: int = 1) -> str:
    return f(100 * v, d) + "%"


def kunci(items) -> None:
    st.markdown('<div class="kunci"><div class="t">★ POIN PENTING</div><div class="g">' +
                "".join(f'<div class="c {c}"><b>{v}</b><span>{t}</span></div>' for v, t, c in items) + "</div></div>",
                unsafe_allow_html=True)


def legenda(items) -> None:
    st.markdown('<div class="leg">' + "".join(
        f'<span><i style="background:{c}"></i>{t}</span>' if k == "box" else
        f'<span><i style="background:none;border:2px solid {c}"></i>{t}</span>' if k == "ring" else
        f'<span><i style="height:3px;width:18px;background:{c}"></i>{t}</span>' for k, c, t in items) + "</div>",
                unsafe_allow_html=True)


def mudah(items) -> None:
    st.markdown('<div class="mudah"><b>💡 Bacaan mudah</b><ol style="margin:4px 0 0">' +
                "".join(f"<li>{i}</li>" for i in items) + "</ol></div>", unsafe_allow_html=True)


def rgb(a: np.ndarray, biner: bool = False) -> np.ndarray:
    g = (a.astype(np.uint8) * 255) if biner else a.astype(np.uint8)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)


def overlay(gray: np.ndarray, masks, alpha=0.5) -> np.ndarray:
    out = rgb(gray).astype(np.float64)
    for m, c in masks:
        out[m] = out[m] * (1 - alpha) + np.array(c) * alpha
    return out.clip(0, 255).astype(np.uint8)


def kotak(im: np.ndarray, seg: dict, garis: bool = True) -> np.ndarray:
    out = im.copy()
    sc = out.shape[0] / N
    x0, x1, y0, y1 = (int(v * sc) for v in seg["toraks"]["kotak"])
    cv2.rectangle(out, (x0, y0), (x1, y1), (255, 210, 60), max(1, int(sc)))
    if garis:
        mid = int(seg["toraks"]["garis_tengah"] * sc)
        cv2.line(out, (mid, y0), (mid, y1), (90, 230, 140), max(1, int(sc)))
    return out


def titik(im: np.ndarray, x: int, y: int, ukuran: int = 8) -> np.ndarray:
    out = im.copy()
    sc = out.shape[0] / N
    h = int(ukuran * sc / 2)
    cv2.rectangle(out, (int(x * sc) - h, int(y * sc) - h), (int(x * sc) + h, int(y * sc) + h), (255, 77, 109), max(1, int(sc)))
    return out


# ---------------------------------------------------------------- gambar yang bisa DIKLIK untuk memilih titik (sama seperti demo HTML)
import base64  # noqa: E402
import hashlib  # noqa: E402

import streamlit.components.v1 as components  # noqa: E402

_KLIK = components.declare_component("klik_citra", path=str(ROOT / "komponen" / "klik_citra"))
_KLIK_N: dict = {}


def klik_img(col, im: np.ndarray, caption: str = "", width="stretch", **_) -> None:
    """Pengganti col.image() untuk citra 256-an yang menampilkan titik inspeksi: klik → titik (x, y) pindah ke sana.
    Nilai klik dibaca di atas slider titik (lihat 'titik inspeksi bersama'), jadi semua tab ikut berubah."""
    ok, buf = cv2.imencode(".png", cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_RGB2BGR) if im.ndim == 3 else im)
    dasar = "klik_" + hashlib.md5(caption.encode("utf-8")).hexdigest()[:10]
    _KLIK_N[dasar] = _KLIK_N.get(dasar, 0) + 1
    arg = dict(src="data:image/png;base64," + base64.b64encode(buf.tobytes()).decode(), caption=caption, n=N,
               lebar=None if width == "stretch" else int(width), key=f"{dasar}_{_KLIK_N[dasar]}", default=None)
    if hasattr(col, "__enter__"):
        with col:
            _KLIK(**arg)
    else:
        _KLIK(**arg)


def gambar(w=7.0, h=2.6):
    fig, ax = plt.subplots(figsize=(w, h), facecolor=BG)
    ax.set_facecolor(BG)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.tick_params(colors=FG, labelsize=8)
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)
    ax.title.set_color(FG)
    return fig, ax


def tampil(fig) -> None:
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def matriks(a: np.ndarray, cx: int, cy: int, n: int = 7, biner: bool = False, selisih: bool = False):
    """Potongan n x n berpusat di (cx, cy); sel tengah diberi bingkai pink."""
    H, W = a.shape[:2]
    h = n // 2
    ys = range(max(0, cy - h), min(H, cy - h + n))
    xs = range(max(0, cx - h), min(W, cx - h + n))
    df = pd.DataFrame([[int(a[yy, xx]) for xx in xs] for yy in ys], index=[f"y={yy}" for yy in ys], columns=[f"x={xx}" for xx in xs])

    def warna(v):
        if selisih:
            return f"background-color: rgba(232,64,127,{min(.8, v / 30):.2f})" if v > 0 else (f"background-color: rgba(47,107,240,{min(.8, -v / 30):.2f})" if v < 0 else "")
        if biner:
            return "background-color: rgba(232,64,127,.45)" if v else ""
        return ""

    sty = df.style.map(warna)
    if cy in ys and cx in xs:
        sty = sty.set_properties(subset=pd.IndexSlice[[f"y={cy}"], [f"x={cx}"]], **{"border": "2px solid #ff4d6d", "font-weight": "bold"})
    return sty


def statistik(a: np.ndarray, biner: bool) -> dict:
    v = a.astype(np.float64)
    d = {"Ukuran": " × ".join(str(s) for s in a.shape[:2]) + (f" × {a.shape[2]} kanal" if a.ndim == 3 else ""),
         "Jumlah piksel": f(a.shape[0] * a.shape[1], 0), "Jenis nilai": "biner 0 / 1" if biner else "abu-abu 0–255",
         "Banyak nilai berbeda": f(len(np.unique(a)), 0), "Min / maks": f"{int(v.min())} / {int(v.max())}"}
    if biner:
        d["Piksel bernilai 1"] = f"{f(int(v.sum()), 0)} ({pc(v.mean())})"
    else:
        d["Rata-rata"] = f(v.mean(), 1)
        d["Simpangan baku (kontras)"] = f(v.std(), 1)
    return d


def clahe_titik(rs: np.ndarray, x: int, y: int) -> dict:
    """CLAHE manual di satu piksel: LUT 4 petak terdekat + interpolasi bilinear (sama dengan OpenCV, beda ≤ 1 level)."""
    T = N // C.CLAHE_TILE[0]
    lut = lambda ty, tx: clahe_satu_petak(rs[ty * T:(ty + 1) * T, tx * T:(tx + 1) * T])  # noqa: E731
    v = int(rs[y, x])
    txf, tyf = x / T - .5, y / T - .5
    tx1, ty1 = int(np.floor(txf)), int(np.floor(tyf))
    xa, ya = txf - tx1, tyf - ty1
    tx2, ty2 = min(tx1 + 1, 7), min(ty1 + 1, 7)
    tx1, ty1 = max(tx1, 0), max(ty1, 0)
    petak = [(ty1, tx1), (ty1, tx2), (ty2, tx1), (ty2, tx2)]
    l = [int(lut(a, b)["lut"][v]) for a, b in petak]
    sendiri = lut(min(7, y // T), min(7, x // T))
    val = (l[0] * (1 - xa) + l[1] * xa) * (1 - ya) + (l[2] * (1 - xa) + l[3] * xa) * ya
    return {"v": v, "l": l, "xa": xa, "ya": ya, "petak": petak, "val": val, "batas": sendiri["batas"],
            "lebih": sendiri["kelebihan"], "cdf": int(sendiri["cdf"][v]), "lut_sendiri": int(sendiri["lut"][v])}


def gauss_titik(cl: np.ndarray, x: int, y: int) -> float:
    k = kernel_gauss()
    r = (len(k) - 1) // 2
    pad = np.pad(cl.astype(np.float64), r, mode="reflect")   # reflect = BORDER_REFLECT_101 OpenCV
    return float((np.outer(k, k) * pad[y:y + 2 * r + 1, x:x + 2 * r + 1]).sum())


@st.cache_data
def _kode() -> dict:
    return kode_sumber()


def kode(tab: str) -> None:
    """Kode Python asli dari paket paru/ (inspect.getsource): yang tampil = yang dijalankan."""
    items = _kode().get(tab, [])
    with st.expander(f"Kode Python tahap ini ({len(items)} fungsi, diambil langsung dari paru/{items[0]['file'] if items else ''})"):
        nm = st.selectbox("fungsi", [i["nama"] for i in items], key=f"kode_{tab}")
        st.code(next(i["kode"] for i in items if i["nama"] == nm), language="python")


def evaluasi_md(sk: pd.DataFrame, thr: float) -> tuple[dict, str]:
    """Confusion matrix + rumus akurasi, sensitivitas, spesifisitas, AUC dengan angka asli data uji."""
    y = (sk["kelas"] == "TB").astype(int).to_numpy()
    s = sk["skor"].to_numpy()
    c = confusion(y, s, thr)
    tp, fn, tn, fp = c["TP"], c["FN"], c["TN"], c["FP"]
    n = tp + fn + tn + fp
    n1, n0 = int(y.sum()), int((1 - y).sum())
    auc = auc_rank(y, s)
    md = "\n".join([
        "| | diprediksi TB | diprediksi Normal |",
        "|---|---|---|",
        f"| **TB asli** | ✔ TP = {tp} | ✘ FN = {fn} |",
        f"| **Normal asli** | ✘ FP = {fp} | ✔ TN = {tn} |",
        "",
        f"- **Akurasi** = (TP + TN) / n = ({tp} + {tn}) / {n} = **{pc((tp + tn) / n)}**",
        f"- **Sensitivitas** = TP / (TP + FN) = {tp} / {tp + fn} = **{pc(tp / max(1, tp + fn))}** (TB tertangkap)",
        f"- **Spesifisitas** = TN / (TN + FP) = {tn} / {tn + fp} = **{pc(tn / max(1, tn + fp))}** (Normal benar)",
        f"- **AUC** = peluang skor TB acak > skor Normal acak, dari {n1} × {n0} = {f(n1 * n0, 0)} pasangan = **{f(auc)}** "
        "(tidak bergantung threshold; rumus peringkat: (Σ peringkat TB − n₁(n₁+1)/2) / (n₁·n₀))",
        f"- Pembanding: model \"selalu Normal\" akurasinya {pc(n0 / n)} tetapi sensitivitas 0%.",
    ])
    return c, md


@st.cache_resource(show_spinner="Memuat model ...")
def model_dan_ringkasan():
    m = muat_model(HASIL / "4_model" / "model.pkl")
    r = json.loads((HASIL / "ringkasan.json").read_text(encoding="utf-8"))
    st_f = pd.read_csv(HASIL / "3_fitur" / "statistik_fitur_latih.csv")
    sk = pd.read_csv(HASIL / "5_evaluasi" / "skor_uji.csv")
    bag = pd.read_csv(HASIL / "0_data" / "pembagian.csv", usecols=["file", "kelas", "bagian"])
    return m, r, st_f, sk, bag


@st.cache_data(show_spinner="Menghitung semua tahap ...", max_entries=8)
def analisis(data: bytes) -> dict | None:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    gray = grayscale(img[:, :, :3] if img.ndim == 3 else img)
    h, w = gray.shape
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    sq = cv2.copyMakeBorder(gray, top, side - h - top, left, side - w - left, cv2.BORDER_CONSTANT, value=0)
    r = proses_lengkap(gray)
    file_rgb = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2RGB) if img.ndim == 3 else img
    file_sq = cv2.copyMakeBorder(file_rgb, top, side - h - top, left, side - w - left, cv2.BORDER_CONSTANT, value=0)
    return {"img": file_rgb, "img_sq": file_sq, "kanal": 1 if img.ndim == 2 else img.shape[2], "gray": gray, "sq": sq, "r": r,
            "nearest": resize_tetangga(sq)}


if not (HASIL / "4_model" / "model.pkl").exists():
    st.error("Model belum ada. Jalankan pipeline dulu: MULAI.bat menu 3 (atau menu 4 untuk data sintetis).")
    st.stop()
model, R, STAT, SKOR, BAGIAN = model_dan_ringkasan()
E, M4, D0 = R["tahap5"], R["tahap4"], R["tahap0"]
THR = float(model["threshold"])
STT = STAT.set_index("fitur")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🫁 TBChestXray")
    st.caption("Deteksi Tuberkulosis pada Citra Rontgen Dada dengan Segmentasi Paru Otsu, 12 Fitur Statistik-Tekstur, dan Logistic Regression. **Alat belajar, bukan alat diagnosis.**")
    if HASIL.name == "hasil_uji":
        st.warning("Model dari data SINTETIS: angkanya tidak bermakna medis.")
    st.markdown(f"**Model:** Logistic Regression (C = {M4['C']}, balanced), 12 fitur  \n"
                f"**Threshold:** {f(THR)} (sensitivitas latih {pc(M4['sens_latih'])})  \n"
                f"**Data latih:** {f(M4['n_latih'], 0)} citra ({f(M4['n_tb'], 0)} TB)")
    ci = E["ci95"]
    st.markdown(f"**Kinerja di data uji ({f(E['n_uji'], 0)} citra)**")
    st.markdown(f"- AUC: **{f(E['auc'])}** (CI {f(ci['auc'][0])}–{f(ci['auc'][1])})\n"
                f"- Akurasi: **{pc(E['akurasi'])}** (CI {pc(ci['akurasi'][0])}–{pc(ci['akurasi'][1])})\n"
                f"- Sensitivitas: **{pc(E['sensitivitas'])}** (CI {pc(ci['sensitivitas'][0])}–{pc(ci['sensitivitas'][1])})\n"
                f"- Spesifisitas: **{pc(E['spesifisitas'])}** (CI {pc(ci['spesifisitas'][0])}–{pc(ci['spesifisitas'][1])})\n"
                f"- AUC subset NLM: **{f(E.get('auc_nlm'))}**")
    with st.expander("Cara menghitung AUC dan akurasi"):
        st.markdown(evaluasi_md(SKOR, THR)[1])
        st.caption("Dihitung ulang dari hasil/5_evaluasi/skor_uji.csv. Tab 5 punya slider threshold.")
    st.divider()
    st.header("Pilih citra dari data uji")
    daftar = sorted(HOLDOUT.glob("*/*.png")) if HOLDOUT.exists() else []
    opsi = ["(tidak ada)"] + [f"{p.parent.name}/{p.name}" for p in daftar]
    awal = st.query_params.get("contoh", "")   # contoh: localhost:8501/?contoh=TB/Tuberculosis-103.png
    pilih = st.selectbox("atau tarik file ke kotak di kanan", opsi, index=opsi.index(awal) if awal in opsi else 0, key="pilih_holdout")
    if not daftar:
        st.caption("Folder data_uji_holdout belum ada. Jalankan pipeline (menu 3) supaya data uji disalin ke sana.")
    st.caption(f"Demo lengkap untuk 2 contoh: `{(HASIL / 'demo_paru.html')}` (menu 1).")

# ---------------------------------------------------------------- unggah
st.title("TBChestXray · aplikasi uji")
st.caption("Deteksi Tuberkulosis pada Citra Rontgen Dada dengan Segmentasi Paru Otsu, 12 Fitur Statistik-Tekstur, dan Logistic Regression, langkah demi langkah.")
up = st.file_uploader("Tarik dan lepas (drag-and-drop) satu citra rontgen dada di sini", type=["png", "jpg", "jpeg", "bmp"], key="upload")
data, nama, label = None, None, None
if up is not None:
    data, nama = up.getvalue(), up.name
elif pilih != "(tidak ada)":
    p_ = HOLDOUT / pilih
    data, nama, label = p_.read_bytes(), p_.name, p_.parent.name
if data is None:
    st.info("Unggah satu citra atau pilih dari daftar di samping. Aplikasi menampilkan 11 tahap pipeline (input vs output, "
            "matriks, rumus, hitungan), pra-proses, segmentasi Otsu, 12 fitur, keputusan logistic regression, "
            "dan evaluasi AUC/akurasi, memakai kode yang sama persis dengan pipeline.")
    st.stop()
A = analisis(data)
if A is None:
    st.error("File tidak bisa dibaca sebagai gambar.")
    st.stop()
r = A["r"]
pre, seg, ex = r["pre"], r["seg"], r["extra"]
hit = BAGIAN[BAGIAN["file"] == nama]
bagian = hit["bagian"].iloc[0] if len(hit) else None
if len(hit):
    label = label or hit["kelas"].iloc[0]
lab = None if not label else ("TB" if label.lower().startswith("tub") or label == "TB" else "Normal")
ada_paru = bool(seg["kanan"].any() and seg["kiri"].any())
P = langkah_prediksi(model, np.array([r["fitur"][k] for k in FEATURE_NAMES]), THR) if ada_paru else None

# ---------------------------------------------------------------- ringkasan keputusan
c1, c2, c3, c4, c5 = st.columns([1.5, 1, 1, 1, 1])
with c1:
    if P is None:
        st.markdown('<div class="vonis na"><div class="v1">TIDAK BISA DINILAI</div><div class="v2">Paru kanan atau kiri tidak ditemukan. Dalam praktik foto seperti ini dibaca manual.</div></div>', unsafe_allow_html=True)
    elif P["keputusan"] == "TB":
        st.markdown(f'<div class="vonis tb"><div class="v1">SUSPEK TB</div><div class="v2">Peluang TB {pc(P["p"])} ≥ threshold {f(THR)}. Perlu pemeriksaan lanjutan (tes dahak/TCM, dokter).</div></div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="vonis nr"><div class="v1">Tidak suspek</div><div class="v2">Peluang TB {pc(P["p"])} &lt; threshold {f(THR)}.</div></div>', unsafe_allow_html=True)
c2.metric("Peluang TB (skor)", "–" if P is None else f(P["p"], 4))
c3.metric("Threshold", f(THR, 4), delta=None if P is None else f(P["p"] - THR, 4), delta_color="inverse")
c4.metric("QC segmentasi", "lolos" if seg["ok"] else "gagal", help=seg["alasan"] or "2 paru, luas wajar")
benar = None if (P is None or lab is None) else (P["keputusan"] == lab)
c5.metric("Label asli", lab or "tidak diketahui", delta=None if benar is None else ("benar" if benar else "salah"),
          delta_color="normal" if benar else "inverse")
if bagian == "latih":
    st.warning("Citra ini termasuk data LATIH. Model sudah pernah melihatnya, jadi hasilnya bukan penilaian yang jujur.")
if not seg["ok"]:
    st.warning(f"QC segmentasi gagal ({seg['alasan']}). Di pipeline citra seperti ini tidak dipakai melatih atau menilai model.")

# titik inspeksi bersama untuk semua tab (awal: tengah paru kanan)
if st.session_state.get("px_file") != nama:
    ys, xs = np.nonzero(seg["kanan"]) if seg["kanan"].any() else (np.array([N // 2]), np.array([N // 2]))
    st.session_state["px_x"], st.session_state["px_y"] = int(np.median(xs)), int(np.median(ys))
    st.session_state["px_file"] = nama
_KLIK_N.clear()
_klik = [v for k_, v in st.session_state.items() if str(k_).startswith("klik_") and isinstance(v, dict) and "t" in v]
if _klik:
    _baru = max(_klik, key=lambda v: v["t"])
    if _baru["t"] != st.session_state.get("klik_t_proses"):
        st.session_state["klik_t_proses"] = _baru["t"]
        st.session_state["px_x"] = int(np.clip(_baru["x"], 4, N - 5))
        st.session_state["px_y"] = int(np.clip(_baru["y"], 4, N - 5))
st.caption("🖱️ Klik gambar mana saja yang bertanda kotak merah muda untuk memindahkan titik yang diperiksa (atau geser slider).")
k1, k2 = st.columns(2)
k1.slider("Titik yang diperiksa: kolom x (dipakai semua tab untuk matriks dan hitungan)", 4, N - 5, key="px_x")
k2.slider("baris y", 4, N - 5, key="px_y")
X, Y = st.session_state["px_x"], st.session_state["px_y"]

tabs = st.tabs(["0. Pipeline 11 tahap", "1. Pra-proses (Afif)", "2. Segmentasi Otsu (Ridlo)", "3. Fitur (Arya)",
                "4. Keputusan LR (Wuli)", "5. Evaluasi AUC & akurasi (Bryan)", "Kelas & kondisi paru (Mia)", "📚 Belajar mendalam",
                "🎓 Panduan ujian"])
from types import SimpleNamespace  # noqa: E402
BL = belajar.konteks(A, r, model, THR, STAT, SKOR, R, P, X, Y,
                     SimpleNamespace(f=f, pc=pc, kotak=kotak, titik=titik, klik=klik_img, clahe_titik=clahe_titik, gauss_titik=gauss_titik),
                     nama, bagian, HASIL, ROOT)

# ================================================================ 0. PIPELINE
sq, rs, cl, hl = A["sq"], pre["resize"], pre["clahe"], pre["halus"]
fk = sq.shape[0] / N
o1, o2 = seg["toraks"]["otsu"], seg["otsu"]


def flag(x, y) -> str:
    nm = [("tubuh", seg["toraks"]["tubuh"]), ("gelap (Otsu 2)", seg["gelap"]), ("dikupas/udara luar", seg["udara"]),
          ("kandidat paru", seg["tanpa_udara"]), ("setelah closing", seg["tersambung"]), ("2 terbesar", seg["dua_terbesar"]),
          ("paru kanan", seg["kanan"]), ("paru kiri", seg["kiri"])]
    return ", ".join(t for t, m in nm if m[y, x]) or "tidak ada"


def hit_gray(x, y):
    v = int(sq[int(y * fk), int(x * fk)])
    return f"piksel file ({int(x * fk)}, {int(y * fk)}): R = G = B = {v}\nY = 0,299·{v} + 0,587·{v} + 0,114·{v} = **{v}**"


def hit_resize(x, y):
    if abs(fk - 2) > 1e-9:
        return f"File {sq.shape[0]}×{sq.shape[0]} → faktor {f(fk, 2)}: setiap piksel baru = rata-rata blok {f(fk, 2)}×{f(fk, 2)} (INTER_AREA). Nilai di ({x}, {y}) = **{rs[y, x]}**"
    b = [int(sq[2 * y, 2 * x]), int(sq[2 * y, 2 * x + 1]), int(sq[2 * y + 1, 2 * x]), int(sq[2 * y + 1, 2 * x + 1])]
    return f"blok asli ({2 * x}..{2 * x + 1}, {2 * y}..{2 * y + 1})\n= ({' + '.join(map(str, b))}) / 4 = {f(sum(b) / 4, 2)} → **{round(sum(b) / 4)}**   OpenCV: **{rs[y, x]}**"


def hit_clahe(x, y):
    c = clahe_titik(rs, x, y)
    return (f"nilai lama v = {c['v']};  batas clip = {f(C.CLAHE_CLIP, 1)} × 1.024 / 256 = {c['batas']};  kelebihan di petak ini = {c['lebih']}\n"
            f"LUT petak sendiri: CDF[{c['v']}] = {c['cdf']} → round({c['cdf']} × 255 / 1.024) = {c['lut_sendiri']}\n"
            f"4 petak terdekat {[(a + 1, b + 1) for a, b in c['petak']]} → LUT[{c['v']}] = {c['l']}\n"
            f"bobot a = {f(c['xa'])}, b = {f(c['ya'])}\n"
            f"hasil = ({c['l'][0]}·{f(1 - c['xa'], 2)} + {c['l'][1]}·{f(c['xa'], 2)})·{f(1 - c['ya'], 2)} + ({c['l'][2]}·{f(1 - c['xa'], 2)} + {c['l'][3]}·{f(c['xa'], 2)})·{f(c['ya'], 2)}"
            f" = {f(c['val'], 2)} → **{round(c['val'])}**   OpenCV: **{cl[y, x]}**")


def hit_gauss(x, y):
    k = kernel_gauss()
    r_ = (len(k) - 1) // 2
    return (f"bobot tengah = {f(k[r_] ** 2, 4)}, pojok = {f(k[0] ** 2, 6)}; piksel tengah sebelum = {cl[y, x]}\n"
            f"Σ bobot × piksel ({len(k)}×{len(k)} = {len(k) ** 2} suku, tepi dipantulkan) = {f(gauss_titik(cl, x, y))} → **{round(gauss_titik(cl, x, y))}**   OpenCV: **{hl[y, x]}**")


def hit_o1(x, y):
    v = int(hl[y, x])
    return f"piksel ({x}, {y}) = {v}, t₁ = {o1['t']}\n{v} {'>' if v > o1['t'] else '≤'} {o1['t']} → **{1 if v > o1['t'] else 0}** ({'tubuh' if v > o1['t'] else 'latar'})"


def hit_o2(x, y):
    v = int(hl[y, x])
    ik = bool(seg["kotak"][y, x])
    g = ik and v <= o2["t"]
    return f"piksel ({x}, {y}) = {v}, t₂ = {o2['t']}, {'di dalam' if ik else 'di luar'} kotak toraks\n→ **{int(g)}** ({'gelap' if g else 'bukan gelap'})"


def hit_mask(a_in, a_out):
    return lambda x, y: f"penanda piksel ({x}, {y}): {flag(x, y)}\ninput = {int(a_in[y, x])} → output = **{int(a_out[y, x])}**"


TAHAP = [
    dict(t="Grayscale", who="Afif", a=A["img_sq"], b=sq, bin_a=False, bin_b=False, lab_a=f"file, {A['kanal']} kanal", lab_b="abu-abu, 1 kanal",
         apa="File dibaca dan diubah menjadi satu angka kecerahan per piksel (0 = hitam, 255 = putih). Kalau file 3 kanal dengan R = G = B, nilainya tidak berubah; hanya jumlah kanal yang menjadi 1.",
         rumus="Y = 0,299·R + 0,587·G + 0,114·B   (hijau berbobot terbesar karena mata paling peka terhadap hijau)", hitung=hit_gray),
    dict(t="Resize → 256", who="Afif", a=sq, b=rs, bin_a=False, bin_b=False, lab_a=f"{sq.shape[0]}×{sq.shape[0]} = {f(sq.size, 0)} piksel", lab_b=f"{N}×{N} = {f(N * N, 0)} piksel",
         apa="Ukuran diperkecil. Setiap blok 2×2 piksel asli dirata-rata menjadi 1 piksel baru (OpenCV INTER_AREA). Jumlah piksel tinggal ¼: proses lebih cepat, bentuk paru tetap, noise halus teredam. Foto yang tidak persegi diberi pinggiran hitam dulu supaya tidak gepeng.",
         rumus="piksel_baru(x, y) = [a(2x,2y) + a(2x+1,2y) + a(2x,2y+1) + a(2x+1,2y+1)] / 4", hitung=hit_resize),
    dict(t="CLAHE", who="Afif", a=rs, b=cl, bin_a=False, bin_b=False, lab_a="hasil resize", lab_b="sesudah CLAHE (kontras naik)",
         apa="Kontras dinaikkan per petak 32×32 (8×8 petak). Histogram tiap petak dipotong di batas clip, kelebihannya dibagi rata, lalu histogram kumulatif (CDF) dijadikan tabel pengganti (LUT). Nilai akhir dicampur dari 4 petak terdekat. Hanya untuk membantu Otsu; fitur memakai citra resize.",
         rumus=f"batas clip = {C.CLAHE_CLIP} × 1.024 / 256 = {int(C.CLAHE_CLIP * 4)}\nLUT[v] = round(CDF[v] × 255 / 1.024)\nhasil = (L₁(1−a) + L₂a)(1−b) + (L₃(1−a) + L₄a)b", hitung=hit_clahe),
    dict(t="Gaussian σ = 2", who="Afif", a=cl, b=hl, bin_a=False, bin_b=False, lab_a="sesudah CLAHE", lab_b="sesudah Gaussian (lebih halus)",
         apa=f"Setiap piksel diganti rata-rata berbobot tetangganya (lonceng Gauss 13×13). Bintik kecil meredup, bentuk besar tetap. Tanpa Gaussian ada {seg['n_komponen']['tanpa_halus']} potongan gelap di kotak toraks; dengan Gaussian {seg['n_komponen']['gelap']}.",
         rumus="G(x) = exp(−x² / (2σ²)) / jumlah,  σ = 2\nnilai baru = Σ G(dx)·G(dy) · piksel(x+dx, y+dy)", hitung=hit_gauss),
    dict(t="Otsu 1 → batas toraks", who="Ridlo", a=hl, b=seg["toraks"]["tubuh"], bin_a=False, bin_b=True, lab_a="citra halus 0–255", lab_b=f"tubuh = piksel > t₁ = {o1['t']}", box=True,
         apa=f"Otsu mencoba semua t = 0…255 dan memilih t yang paling memisahkan gelap dan terang: t₁ = {o1['t']} memisahkan tubuh dari latar. Dari profil kolom/baris tubuh didapat kotak toraks (kuning) dan garis tengah (hijau, tulang belakang). Di luar kotak tidak dipakai lagi.",
         rumus="σ²_B(t) = w₀·w₁·(μ₀ − μ₁)²  → pilih t dengan σ²_B terbesar\ntubuh = 1 bila piksel > t₁", hitung=hit_o1),
    dict(t="Otsu 2 → piksel gelap", who="Ridlo", a=hl, b=seg["gelap"], bin_a=False, bin_b=True, lab_a="citra halus 0–255", lab_b=f"gelap = piksel ≤ t₂ = {o2['t']} di kotak", box=True,
         apa=f"Otsu dihitung ulang hanya di dalam kotak, sehingga t₂ = {o2['t']} memisahkan paru (gelap, berisi udara) dari tulang dan jantung (terang). 256 kemungkinan nilai menjadi 2 nilai. Udara di samping tubuh ikut terpilih: {seg['n_komponen']['gelap']} potongan.",
         rumus="gelap = 1 bila piksel ≤ t₂ dan di dalam kotak toraks", hitung=hit_o2),
    dict(t="Kupas tepi + buang udara luar", who="Ridlo", a=seg["gelap"], b=seg["tanpa_udara"], bin_a=True, bin_b=True, lab_a="gelap (Otsu 2)", lab_b="kandidat paru", box=True,
         apa=f"Membersihkan noise: dari setiap sisi kotak program berjalan ke dalam; piksel gelap sebelum menabrak dinding dada adalah udara di luar tubuh dan dibuang. Lalu erosi radius {C.ERODE_RADIUS} memutus sambungan tipis, dan potongan yang menempel panjang di tepi kotak dibuang ({seg['n_komponen']['udara']} potongan). Sisa {seg['n_komponen']['kandidat']} kandidat paru.",
         rumus=f"kupas: telusuri dari tepi; selama gelap → buang (atas/bawah maks {int(C.KUPAS_MAKS_ATAS_BAWAH * 100)}% tinggi kotak)\nerosi lingkaran r = {C.ERODE_RADIUS}; udara luar: sentuhan tepi > {C.AIR_CONTACT_RATIO} × √luas",
         hitung=hit_mask(seg["gelap"], seg["tanpa_udara"])),
    dict(t="Closing + 2 terbesar", who="Ridlo", a=seg["tanpa_udara"], b=seg["dua_terbesar"], bin_a=True, bin_b=True, lab_a="kandidat paru", lab_b="1 potongan kanan + 1 kiri", box=True,
         apa=f"Closing (dilasi lalu erosi, r = {C.CLOSE_RADIUS}) menyambung potongan paru yang terpotong bayangan iga. Lalu diambil potongan terbesar di kiri dan di kanan garis tengah; sisanya dibuang sebagai noise.",
         rumus="closing = erosi(dilasi(masker)); label potongan terhubung → terbesar per sisi garis tengah", hitung=hit_mask(seg["tanpa_udara"], seg["dua_terbesar"])),
    dict(t="Isi lubang → masker paru", who="Ridlo", a=seg["dua_terbesar"], b=seg["paru"], bin_a=True, bin_b=True, lab_a="2 potongan terbesar", lab_b=f"masker akhir ({pc(seg['luas_paru'])} citra)", warna=True,
         apa=f"Lubang di dalam paru ditutup (biasanya bercak TB yang terang, jadi bagian sakit ikut terhitung). QC: 2 paru, luas {int(C.LUNG_AREA_RANGE[0] * 100)}–{int(C.LUNG_AREA_RANGE[1] * 100)}% → {'lolos' if seg['ok'] else 'gagal: ' + seg['alasan']}.",
         rumus="isi lubang: daerah 0 yang tidak tersambung ke tepi → 1", hitung=hit_mask(seg["dua_terbesar"], seg["paru"])),
]

with tabs[0]:
    belajar.dasar_kotak([0])   # dasar & rumus baku paling atas (isi sama dengan demo HTML)
    kunci([[f"{len(TAHAP) + 2} tahap", "urutan sama untuk setiap gambar", ""], ["0–255 → 0/1", "Otsu mengubah abu-abu menjadi masker", "tb"],
           [f(int(seg["paru"].sum()), 0), "piksel paru di masker akhir", "nr"], ["–" if P is None else pc(P["p"]), "peluang TB rontgen ini", "tb" if P and P["keputusan"] == "TB" else "nr"]])
    nama_t = [f"{i + 1} · {t['t']}" for i, t in enumerate(TAHAP)] + ["10 · 12 fitur", "11 · Logistic regression"]
    pil = st.radio("Pilih tahap", nama_t, horizontal=True, key="tahap")
    i_t = nama_t.index(pil)
    if i_t < len(TAHAP):
        T = TAHAP[i_t]
        st.subheader(f"Tahap {pil} ({T['who']})")
        st.markdown(T["apa"])

        def gb(a, biner, sisi_b):
            im = rgb(a, biner) if a.ndim == 2 else a
            if sisi_b and T.get("warna"):
                im = overlay(rs, [(seg["kanan"], KANAN), (seg["kiri"], KIRI)], .85)
            if T.get("box") and (biner or sisi_b):
                im = kotak(im, seg)
            return titik(im, X, Y)
        a1, a2 = st.columns(2)
        klik_img(a1, gb(T["a"], T["bin_a"], False), caption=f"INPUT · {T['lab_a']}", width="stretch")
        klik_img(a2, gb(T["b"], T["bin_b"], True), caption=f"OUTPUT · {T['lab_b']}", width="stretch")
        legenda([("ring", "#ff4d6d", "titik yang diperiksa")] + ([("ring", "#ffd23c", "kotak toraks"), ("line", "#5ae68c", "garis tengah")] if T.get("box") else [])
                + ([("box", "rgb(80,80,235)", "paru kanan"), ("box", "rgb(235,140,50)", "paru kiri")] if T.get("warna") else []))
        b1, b2 = st.columns(2)
        with b1:
            st.markdown("**Rumus dan cara kerja**")
            st.code(T["rumus"], language=None)
            st.markdown(f"**Hitungan di titik ({X}, {Y})**")
            st.markdown(T["hitung"](X, Y).replace("\n", "  \n"))
        with b2:
            st.markdown("**Input vs output: nilai apa yang ada di gambar?**")
            sa, sb = statistik(T["a"], T["bin_a"]), statistik(T["b"], T["bin_b"])
            st.table(pd.DataFrame({"Input": pd.Series(sa), "Output": pd.Series(sb)}).fillna("–"))
        st.markdown("**Bedanya input dan output**")
        a, b = T["a"], T["b"]
        if a.shape[:2] != b.shape[:2]:
            if abs(fk - 2) < 1e-9:
                man = np.round((sq[0::2, 0::2].astype(float) + sq[0::2, 1::2] + sq[1::2, 0::2] + sq[1::2, 1::2]) / 4)
                d = np.abs(man - rs)
                st.markdown(f"Bukti untuk seluruh {f(N * N, 0)} piksel: rata-rata 2×2 manual sama persis dengan OpenCV di **{pc((d == 0).mean())}** piksel, beda maksimal **{int(d.max())}** level. "
                            f"Rata-rata kecerahan {f(float(sq.mean()), 1)} → {f(float(rs.mean()), 1)}; jumlah piksel tinggal ¼.")
            else:
                st.markdown(f"Ukuran {a.shape[1]}×{a.shape[0]} → {b.shape[1]}×{b.shape[0]}.")
        elif not T["bin_a"] and not T["bin_b"]:
            if a.ndim == 3:
                st.markdown("Kanal R, G, B digabung menjadi 1 kanal abu-abu.")
            elif np.array_equal(a, b):
                st.info("Input dan output sama persis (0% piksel berubah): file ini sudah abu-abu 1 kanal, jadi grayscale tidak mengubah apa pun.")
            else:
                d = b.astype(int) - a.astype(int)
                im = np.full(d.shape + (3,), 30, np.uint8)
                im[d > 0] = (np.array([232, 64, 127]) * np.clip(d[d > 0] / 40, .25, 1)[:, None]).astype(np.uint8)
                im[d < 0] = (np.array([47, 107, 240]) * np.clip(-d[d < 0] / 40, .25, 1)[:, None]).astype(np.uint8)
                cA, cB = st.columns([1, 1])
                klik_img(cA, titik(im, X, Y), caption="peta selisih output − input", width="stretch")
                cB.markdown(f"- piksel berubah: **{pc((d != 0).mean())}**\n- rata-rata |selisih|: **{f(np.abs(d).mean(), 1)}** level\n"
                            f"- naik paling banyak +{int(d.max())}, turun paling banyak {int(d.min())}")
                with cB:
                    legenda([("box", "rgb(232,64,127)", "lebih terang"), ("box", "rgb(47,107,240)", "lebih gelap"), ("box", "#1e1e1e", "sama")])
        elif not T["bin_a"] and T["bin_b"]:
            cA, cB = st.columns(2)
            klik_img(cA, kotak(titik(overlay(a, [(b.astype(bool), (232, 64, 127))], .5), X, Y), seg), caption="output ditumpuk di atas input", width="stretch")
            cB.markdown(f"- 256 kemungkinan nilai → **2 nilai** (0 dan 1)\n- piksel bernilai 1: **{f(int(b.sum()), 0)}** dari {f(b.size, 0)} ({pc(b.mean())})\n"
                        "- kecerahan asli tidak hilang: citra input tetap disimpan dan dipakai Arya")
            with cB:
                legenda([("box", "rgb(232,64,127)", "piksel yang menjadi 1")])
        else:
            a_, b_ = a.astype(bool), b.astype(bool)
            im = np.full((N, N, 3), 15, np.uint8)
            im[a_ & b_] = (216, 219, 232)
            im[a_ & ~b_] = (232, 64, 127)
            im[~a_ & b_] = (47, 107, 240)
            cA, cB = st.columns(2)
            klik_img(cA, kotak(titik(im, X, Y), seg), caption="perubahan masker", width="stretch")
            cB.markdown(f"- dibuang (1 → 0): **{f(int((a_ & ~b_).sum()), 0)}** piksel\n- ditambah (0 → 1): **{f(int((~a_ & b_).sum()), 0)}** piksel\n"
                        f"- piksel bernilai 1: {f(int(a_.sum()), 0)} → {f(int(b_.sum()), 0)}")
            with cB:
                legenda([("box", "#d8dbe8", "tetap 1"), ("box", "rgb(232,64,127)", "dibuang"), ("box", "rgb(47,107,240)", "ditambah")])
        st.markdown("**Matriks piksel di titik yang sama**")
        m1, m2, m3 = st.columns(3)
        if a.shape[:2] != b.shape[:2]:
            m1.caption(f"input 8×8 di sekitar ({int(X * fk)}, {int(Y * fk)})")
            m1.table(matriks(a, int(X * fk), int(Y * fk), 8))
            m2.caption("output 4×4")
            m2.table(matriks(b, X, Y, 4))
        else:
            aa = a[:, :, 0] if a.ndim == 3 else a
            cx, cy = (int(X * fk), int(Y * fk)) if aa.shape[0] != N else (X, Y)
            m1.caption("input 7×7" + (" (kanal R)" if a.ndim == 3 else ""))
            m1.table(matriks(aa, cx, cy, 7, T["bin_a"]))
            m2.caption("output 7×7")
            m2.table(matriks(b, cx, cy, 7, T["bin_b"]))
            if T["bin_a"] == T["bin_b"]:
                m3.caption("selisih output − input")
                m3.table(matriks(b.astype(int) - aa.astype(int), cx, cy, 7, selisih=True))
    elif i_t == len(TAHAP):
        st.subheader("10 · 12 fitur (Arya)")
        if not ada_paru:
            st.warning("Fitur tidak bisa dihitung: paru kanan atau kiri tidak ditemukan.")
        else:
            st.markdown("Masker dipakai sebagai cetakan di atas citra **resize** (bukan CLAHE). Kecerahan dibandingkan dengan rata-rata kotak toraksnya sendiri (z-score), lalu dari setiap paru dihitung 5 angka dan dari keduanya 2 angka asimetri. Ribuan piksel → 12 angka.")
            z = ex["z"]
            zz = np.clip((z + 2.5) / 5, 0, 1)
            zm = np.dstack([zz * 232 + (1 - zz) * 47, zz * 64 + (1 - zz) * 107, zz * 127 + (1 - zz) * 240]).astype(np.uint8)
            zm[~seg["paru"]] = (rs[~seg["paru"]] * .3).astype(np.uint8)[:, None]
            a1, a2 = st.columns(2)
            klik_img(a1, titik(overlay(rs, [(~seg["paru"], (0, 0, 0))], .65), X, Y), caption="INPUT · resize + masker paru", width="stretch")
            klik_img(a2, titik(zm, X, Y), caption="OUTPUT perantara · z-score di paru", width="stretch")
            legenda([("box", PINK, "z > 0 (lebih terang dari toraks)"), ("box", NBLUE, "z < 0 (lebih gelap)")])
            v = int(rs[Y, X])
            st.markdown(f"z = (piksel − rata2_toraks) / sd_toraks = ({v} − {f(ex['mu_toraks'], 2)}) / {f(ex['sd_toraks'], 2)} = **{f((v - ex['mu_toraks']) / ex['sd_toraks'])}** "
                        f"({'di paru, ikut dihitung' if seg['paru'][Y, X] else 'di luar paru, tidak dihitung'})")
            st.dataframe(pd.DataFrame([{"fitur": k, "nilai": round(r["fitur"][k], 4), "median TB": round(STT.loc[k, "TB_median"], 4),
                                        "median Normal": round(STT.loc[k, "Normal_median"], 4)} for k in FEATURE_NAMES]), hide_index=True, width="stretch")
    else:
        st.subheader("11 · Logistic regression → keputusan (Wuli)")
        if P is None:
            st.warning("Tidak ada keputusan: segmentasi gagal.")
        else:
            sm = sum(t["kontribusi"] for t in P["tabel"])
            st.code(f"x′ = (x − rata2_latih) / sd_latih\ns = b + Σ w·x′ = {f(P['intercept'])} + ({f(sm)}) = {f(P['s'])}\n"
                    f"p = 1 / (1 + e^(−s)) = {f(P['p'], 4)}\np {'≥' if P['p'] >= THR else '<'} threshold {f(THR)} → ŷ = {1 if P['keputusan'] == 'TB' else 0} ({P['keputusan']})", language=None)
            st.caption("Rincian, kalkulator, dan grafik sigmoid ada di tab 4.")
    with st.expander("Pembanding: tahapan deep learning (CNN), tidak dipakai di sini"):
        st.markdown("\n".join([
            "Deep learning (CNN) tidak dipakai karena tujuan tugas ini pipeline yang setiap langkahnya bisa dihitung tangan. "
            "Bagian ini hanya untuk menjawab pertanyaan \"apa bedanya?\".",
            "",
            "1. **Input**: resize ke 224×224, nilai dinormalkan (mirip tahap Afif, tanpa segmentasi).",
            "2. **Konvolusi**: puluhan filter 3×3 digeser di atas citra. Angka filter **dipelajari**, bukan ditentukan manusia.",
            "3. **ReLU** (nilai negatif → 0) dan **pooling** (perkecil 2×), diulang belasan lapis: garis → tekstur → bentuk.",
            "4. **Lapisan akhir** (fully connected) + sigmoid → peluang TB, sama seperti tahap Wuli.",
            "5. **Latihan**: ribuan iterasi backpropagation di GPU, biasanya dengan augmentasi (putar, geser)."]))
        sob = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
        w3 = rs[Y - 1:Y + 2, X - 1:X + 2].astype(int)
        suku = " + ".join(f"({sob[i, j]})·{w3[i, j]}" for i in range(3) for j in range(3) if sob[i, j])
        st.markdown(f"**Contoh 1 konvolusi di titik ({X}, {Y})** dengan filter Sobel tegak (pendeteksi tepi):")
        baris = [" ".join(f"{v:3d}" for v in row) for row in w3]
        st.code("\n".join([f"filter [-1 0 1]   piksel 3×3 resize   {baris[0]}",
                           f"       [-2 0 2]                       {baris[1]}",
                           f"       [-1 0 1]                       {baris[2]}",
                           f"hasil = {suku} = {int((sob * w3).sum())}"]), language=None)
        st.caption("Gaussian di tahap Afif juga konvolusi, tetapi filternya tetap. CNN mempelajari ribuan filter seperti ini sendiri.")
        st.table(pd.DataFrame([["Fitur", "dirancang manusia, punya arti (median, luas, ...)", "dipelajari sendiri, sulit diartikan"],
                               ["Jumlah parameter", "13 (12 bobot + 1 intercept)", "jutaan (ResNet-18 ±11 juta)"],
                               ["Bisa dihitung tangan", "ya, seperti di aplikasi ini", "tidak"],
                               ["Perangkat", "laptop biasa, beberapa menit", "butuh GPU, jam"],
                               ["Risiko menyontek", f"dicek per sumber: AUC NLM {f(E.get('auc_nlm'))}", "tinggi: bisa belajar ciri rumah sakit (DeGrave dkk. 2021)"],
                               ["AUC", f"{f(E['auc'])} (data uji ini)", "±0,99 di paper dataset ini (Rahman dkk. 2020)"]],
                              columns=["Aspek", "Pipeline ini (Otsu + 12 fitur + LR)", "CNN"]).set_index("Aspek"))
    kode("pipa")

# ================================================================ 1. PRA-PROSES
with tabs[1]:
    belajar.dasar_kotak([2, 3])   # dasar & rumus baku paling atas (isi sama dengan demo HTML)
    belajar.materi_tahap("afif", HASIL)   # data yang dipakai, kamus simbol, simulasi mini bergerak, ilustrasi (sama dengan demo)
    kunci([[f"{sq.shape[0]} → {N}", "resize: jumlah piksel tinggal ¼", ""], ["rata-rata 2×2", "bukan ambil 1 piksel (cegah aliasing)", ""],
           [f"clip {int(C.CLAHE_CLIP * 4)}", "CLAHE per petak 32×32 + interpolasi", ""], ["fitur ← resize", "CLAHE dan Gaussian hanya untuk Otsu", "nr"]])
    mudah(["<b>Grayscale</b>: 3 angka warna per titik menjadi 1 angka kecerahan 0–255.",
           "<b>Resize</b>: setiap 4 titik (kotak 2×2) dirata-rata menjadi 1 titik.",
           "<b>CLAHE</b>: kontras dinaikkan per petak kecil, dibatasi supaya noise tidak ikut menyala.",
           "<b>Gaussian</b>: sedikit diburamkan supaya bintik kecil tidak membuat Otsu salah memotong paru."])
    st.markdown(f"Citra asli: **{A['gray'].shape[1]}×{A['gray'].shape[0]} px**, {A['kanal']} kanal. Urutan: grayscale → padding ke persegi → resize {N} "
                f"(rata-rata) → CLAHE (clip {C.CLAHE_CLIP}, petak {C.CLAHE_TILE[0]}×{C.CLAHE_TILE[1]}) → Gaussian σ = {C.SMOOTH_SIGMA}.")
    cols = st.columns(5)
    for col, (im, cap) in zip(cols, [(A["img"], f"Asli ({A['kanal']} kanal)"), (A["gray"], f"Grayscale {A['gray'].shape[1]}×{A['gray'].shape[0]}"),
                                     (rs, f"Resize {N}×{N}"), (cl, "CLAHE"), (hl, f"Gaussian σ = {C.SMOOTH_SIGMA}")]):
        col.image(im, caption=cap, width="stretch")
    st.markdown("**Bukti ukuran berubah: digambar sesuai jumlah pikselnya** (lebar sebenarnya, tidak diregangkan)")
    u1, u2 = st.columns([2, 1])
    klik_img(u1, titik(rgb(sq), X, Y, 32), caption=f"SEBELUM · {sq.shape[0]} × {sq.shape[0]} = {f(sq.size, 0)} piksel", width=min(512, sq.shape[0]))
    klik_img(u2, titik(rgb(rs), X, Y, 32), caption=f"SESUDAH · {N} × {N} = {f(N * N, 0)} piksel (¼)", width=N)
    st.markdown("**Zoom daerah yang sama** (kotak pink di atas): piksel asli vs piksel baru")

    def zoom(a, cx, cy, n, k):
        H = a.shape[0]
        x0, y0 = int(np.clip(cx - n // 2, 0, H - n)), int(np.clip(cy - n // 2, 0, H - n))
        z = cv2.resize(a[y0:y0 + n, x0:x0 + n], (n * k, n * k), interpolation=cv2.INTER_NEAREST)
        z = rgb(z)
        z[::k, :] = (z[::k, :] * .7).astype(np.uint8)
        z[:, ::k] = (z[:, ::k] * .7).astype(np.uint8)
        return z
    z1, z2, z3 = st.columns(3)
    z1.image(zoom(sq, int(X * fk), int(Y * fk), 64, 4), caption="asli 64×64 piksel", width="stretch")
    z2.image(zoom(rs, X, Y, 32, 8), caption="resize 32×32 (rata-rata, dipakai)", width="stretch")
    z3.image(zoom(A["nearest"], X, Y, 32, 8), caption="pembanding nearest (ambil 1 piksel): bergerigi", width="stretch")
    st.markdown("**Resize di titik yang dipilih:** " + hit_resize(X, Y).replace("\n", "  \n"))
    st.markdown("**Histogram: CLAHE menyebarkan nilai sehingga kontras naik**")
    fig, ax = gambar(8, 2.4)
    ax.hist(rs.ravel(), bins=128, alpha=.6, color="#9aa5c8", label="sebelum CLAHE (resize)")
    ax.hist(cl.ravel(), bins=128, alpha=.6, color=PINK, label="sesudah CLAHE")
    ax.legend(facecolor=BG, labelcolor=FG, fontsize=8, edgecolor=GRID)
    ax.set_xlabel("nilai piksel")
    tampil(fig)
    p1, p2 = st.columns(2)
    with p1:
        st.markdown("**CLAHE di titik yang dipilih**")
        st.markdown(hit_clahe(X, Y).replace("\n", "  \n"))
        c_ = clahe_titik(rs, X, Y)
        T_ = N // C.CLAHE_TILE[0]
        tile = clahe_satu_petak(rs[(Y // T_) * T_:(Y // T_ + 1) * T_, (X // T_) * T_:(X // T_ + 1) * T_])
        fig, ax = gambar(6, 2.2)
        ax.bar(range(256), tile["hist"], color="#9aa5c8", width=1)
        ax.axhline(tile["batas"], color=PINK, ls="--", lw=1.2, label=f"batas clip {tile['batas']}")
        ax.set_ylim(0, max(tile["batas"] * 1.6, 1))
        ax.legend(facecolor=BG, labelcolor=FG, fontsize=8, edgecolor=GRID)
        ax.set_title("histogram petak ini", fontsize=9)
        tampil(fig)
    with p2:
        st.markdown("**Gaussian di titik yang dipilih**")
        st.markdown(hit_gauss(X, Y).replace("\n", "  \n"))
        k = kernel_gauss()
        fig, ax = gambar(6, 2.2)
        ax.bar(np.arange(len(k)) - len(k) // 2, k, color=BLUE)
        ax.set_title(f"kernel Gaussian σ = {C.SMOOTH_SIGMA} (lebar {len(k)})", fontsize=9)
        tampil(fig)
    st.markdown("**Matriks 7×7 di titik yang dipilih**")
    m = st.columns(3)
    for col, (a, nm) in zip(m, [(rs, "resize"), (cl, "CLAHE"), (hl, "Gaussian")]):
        col.caption(nm)
        col.table(matriks(a, X, Y, 7))
    kode("afif")

# ================================================================ 2. SEGMENTASI
with tabs[2]:
    belajar.dasar_kotak([4, 5, 6, 7, 8, 9, 10])   # dasar & rumus baku paling atas (isi sama dengan demo HTML)
    kunci([[f"t₂ = {o2['t']}", "batas gelap Otsu 2 rontgen ini", ""], ["kupas tepi", "buang gelap di luar dinding dada", ""],
           [f"{seg['n_komponen']['paru']} paru", "ditemukan (harus 2)", "ok" if seg["n_komponen"]["paru"] == 2 else "tb"], [pc(seg["luas_paru"]), "luas paru / citra", "nr"]])
    mudah(["Paru terlihat <b>gelap</b> karena berisi udara; tulang dan jantung <b>terang</b>.",
           "Otsu mencoba semua batas t dari 0 sampai 255 dan memilih yang membuat kelompok gelap dan terang paling terpisah.",
           "Otsu 1 di seluruh citra → tubuh dan <b>kotak toraks</b>. Otsu 2 di dalam kotak → paru.",
           "Noise dibersihkan: daerah gelap di luar dinding dada dikupas, potongan kecil dibuang, lubang ditutup."])
    belajar.materi_masking(BL, "app")    # data yang dipakai, kamus simbol, animasi M1–M8
    st.markdown("**Animasi Otsu: geser t, lihat piksel mana yang dianggap gelap**")
    mode = st.radio("Otsu", ["Otsu 2 · dalam kotak toraks", "Otsu 1 · seluruh citra"], horizontal=True, key="omode")
    o = o2 if mode.startswith("Otsu 2") else o1
    t = st.slider("t", 0, 255, int(o["t"]), key=f"t_{mode}_{nama}")
    dalam = seg["kotak"] if mode.startswith("Otsu 2") else np.ones_like(seg["kotak"])
    gel = (hl <= t) & dalam
    hist = o["hist"].astype(float)
    pp = hist / max(hist.sum(), 1)
    w0 = pp[:t + 1].sum()
    w1 = 1 - w0
    mu0 = (np.arange(t + 1) * pp[:t + 1]).sum() / w0 if w0 > 0 else 0
    mu1 = (np.arange(t + 1, 256) * pp[t + 1:]).sum() / w1 if w1 > 0 else 0
    s1, s2 = st.columns(2)
    im = overlay(hl, [(gel, (40, 120, 255))], .55)
    if mode.startswith("Otsu 2"):
        im[~seg["kotak"]] = (im[~seg["kotak"]] * .45).astype(np.uint8)
        im = kotak(im, seg, False)
    klik_img(s1, titik(im, X, Y), caption=f"biru = piksel ≤ t = {t}", width="stretch")
    with s2:
        fig, ax = gambar(6, 2.6)
        ax.bar(range(256), o["hist"], color=[NBLUE if i <= t else "#5d6589" for i in range(256)], width=1)
        ax2 = ax.twinx()
        ax2.plot(o["sigma_b2"], color="#c79bff", lw=1.5)
        ax2.axis("off")
        ax.axvline(t, color=PINK, lw=1.5)
        ax.axvline(o["t"], color=GOOD, lw=1.2, ls="--")
        ax.set_title("histogram dan σ²_B(t)", fontsize=9)
        tampil(fig)
        legenda([("box", NBLUE, "≤ t"), ("box", "#5d6589", "> t"), ("line", "#c79bff", "σ²_B(t)"), ("line", PINK, "t sekarang"), ("line", GOOD, "t terbaik")])
        st.code(f"w₀ = {f(w0)}  μ₀ = {f(mu0, 1)}   w₁ = {f(w1)}  μ₁ = {f(mu1, 1)}\n"
                f"σ²_B(t) = w₀·w₁·(μ₀ − μ₁)² = {f(w0 * w1 * (mu0 - mu1) ** 2, 1)}\n"
                f"terbaik: t* = {o['t']}, σ²_B = {f(float(o['sigma_b2'][o['t']]), 1)}", language=None)
    st.markdown("**Langkah demi langkah sampai masker paru**")
    cols = st.columns(5)
    langkah = [(overlay(cl, [(seg["gelap"], (40, 120, 255))], .6), "1 · Otsu 2: gelap"),
               (overlay(cl, [(seg["udara"], (255, 60, 140)), (seg["tanpa_udara"], (40, 200, 120))], .6), "2 · kupas tepi: pink dibuang, hijau kandidat"),
               (overlay(cl, [(seg["tersambung"], (40, 200, 200))], .6), "3 · closing"),
               (overlay(cl, [(seg["tersambung"] & ~seg["dua_terbesar"], (120, 120, 120)), (seg["dua_terbesar"], (255, 170, 40))], .6), "4 · 2 terbesar (abu = dibuang)"),
               (overlay(cl, [(seg["kanan"], KANAN), (seg["kiri"], KIRI)], .6), "5 · isi lubang: kanan biru, kiri jingga")]
    for col, (im, cap) in zip(cols, langkah):
        col.image(kotak(im, seg), caption=cap, width="stretch")
    _kp = belajar._komponen_paru(seg)
    _dibuang = _kp["tabel"][_kp["tabel"]["keputusan"] == "dibuang"]
    st.caption("Rumus lengkap setiap masker (M1–M8), arti tiap komponen, dan alasannya: tab 📚 Belajar mendalam → bab 4b Masking lengkap.")
    with st.expander(f"Dasar keputusan setiap gambar di atas: kenapa ada yang dibuang? ({len(_dibuang)} potongan abu-abu di langkah 4)", expanded=True):
        st.markdown(
            f"1. **Otsu 2 (biru)**: masker dibuat dari **kecerahan**. Piksel halus ≤ t₂ = {o2['t']} di dalam kotak toraks = gelap = berisi udara. "
            "Tulang, jantung, diafragma, dan hati menahan sinar-X sehingga terang dan tidak masuk.\n"
            "2. **Kupas tepi (pink = dibuang)**: gelap yang tersambung lurus ke tepi kotak tanpa menabrak piksel terang ada di **luar** dinding dada "
            "(udara samping tubuh, ketiak, leher). Paru selalu terhalang dinding dada yang terang, jadi tidak ikut terkupas. "
            f"Dari atas/bawah hanya boleh {int(C.KUPAS_MAKS_ATAS_BAWAH * 100)}% tinggi kotak, supaya puncak/dasar paru yang menyentuh tepi foto tidak terbuang.\n"
            f"3. **Closing**: celah sempit (< {2 * C.CLOSE_RADIUS} px) karena bayangan iga disambung.\n"
            f"4. **2 terbesar (abu = dibuang)**: manusia punya tepat 2 paru. Setiap potongan harus luas ≥ {int(C.MIN_LUNG_FRACTION * 100)}% citra dan pusatnya di "
            f"{int(C.LUNG_Y_RANGE[0] * 100)}–{int(C.LUNG_Y_RANGE[1] * 100)}% tinggi citra; dari yang lolos, hanya **1 yang paling luas** di tiap sisi garis tengah yang disimpan.\n"
            "5. **Batas bawah** paru berhenti di tempat piksel menjadi terang (kubah diafragma, hati, jantung). Bagian paru di balik diafragma tertutup bayangan terang, "
            "jadi memang tidak bisa dilihat metode berbasis kecerahan.")
        if len(_dibuang):
            st.dataframe(_dibuang[["no", "luas (px)", "% citra", "pusat y", "sisi garis tengah", "alasan"]], hide_index=True, width="stretch")
        st.caption("Penjelasan lengkap (jejak keputusan per piksel, sebab batas bawah per kolom): tab 📚 Belajar mendalam → bab 8b.")
    st.markdown("**Perbandingan: citra awal · hasil Otsu · masker akhir** (nilai 8×8 di titik yang dipilih)")
    q1, q2, q3 = st.columns(3)
    klik_img(q1, titik(rgb(hl), X, Y), caption="citra halus (0–255)", width="stretch")
    klik_img(q2, titik(kotak(rgb(seg["gelap"], True), seg, False), X, Y), caption=f"Otsu 2: 1 bila ≤ {o2['t']} dan di kotak", width="stretch")
    klik_img(q3, titik(rgb(seg["paru"], True), X, Y), caption="masker akhir: 1 = paru", width="stretch")
    q1.table(matriks(hl, X, Y, 8))
    q2.table(matriks(seg["gelap"], X, Y, 8, True))
    q3.table(matriks(seg["paru"], X, Y, 8, True))
    st.markdown(f"Citra awal punya {len(np.unique(hl))} nilai berbeda; masker hanya 0 dan 1. Potongan: tanpa Gaussian {seg['n_komponen']['tanpa_halus']}, "
                f"gelap {seg['n_komponen']['gelap']}, udara luar dibuang {seg['n_komponen']['udara']}, kandidat {seg['n_komponen']['kandidat']}, paru {seg['n_komponen']['paru']}.")
    if seg["ok"]:
        st.success("QC lolos: 2 paru, luas wajar.")
    else:
        st.error(f"QC gagal: {seg['alasan']}. Di pipeline, citra seperti ini tidak dipakai melatih atau menilai model.")
    st.dataframe(pd.DataFrame(R["tahap2"]).rename(columns={"persen_berhasil": "% berhasil"}), hide_index=True, width="stretch")
    with st.expander("Batas toraks dari Otsu 1: profil kolom/baris, kotak K, garis tengah (rinci)"):
        belajar.bab_kotak(BL)
    with st.expander("Masking lengkap M1–M8: rumus, arti setiap komponen, angka rontgen ini, dan alasannya", expanded=True):
        belajar.bab_masking(BL, dengan_materi=False)
    kode("ridlo")

# ================================================================ 3. FITUR
with tabs[3]:
    belajar.dasar_kotak([11])   # dasar & rumus baku paling atas (isi sama dengan demo HTML)
    belajar.materi_tahap("arya", HASIL)   # data yang dipakai, kamus simbol, simulasi mini bergerak, ilustrasi (sama dengan demo)
    if not ada_paru:
        st.warning("Fitur tidak bisa dihitung karena paru kanan atau kiri tidak ditemukan.")
    else:
        top3 = STAT.assign(k=(STAT["auc_satu_fitur"] - .5).abs()).nlargest(3, "k")
        kunci([["12 angka", "5 per paru + 2 asimetri", ""]] + [[rw.fitur.replace("_", " "), f"AUC 1 fitur {f(rw.auc_satu_fitur, 2)}", "tb" if rw.auc_satu_fitur >= .5 else "nr"] for rw in top3.itertuples()])
        tab = pd.DataFrame([{"fitur": k, "nilai": round(r["fitur"][k], 4), "median TB (latih)": round(STT.loc[k, "TB_median"], 4),
                             "median Normal (latih)": round(STT.loc[k, "Normal_median"], 4),
                             "lebih mirip": "TB" if abs(r["fitur"][k] - STT.loc[k, "TB_median"]) < abs(r["fitur"][k] - STT.loc[k, "Normal_median"]) else "Normal",
                             "arti": arti_fitur(k)} for k in FEATURE_NAMES])
        st.dataframe(tab, hide_index=True, width="stretch")
        a, b = st.columns(2)
        z = ex["z"]
        zz = np.clip((z + 2.5) / 5, 0, 1)
        zm = np.dstack([zz * 232 + (1 - zz) * 47, zz * 64 + (1 - zz) * 107, zz * 127 + (1 - zz) * 240]).astype(np.uint8)
        zm[~seg["paru"]] = (rs[~seg["paru"]] * .3).astype(np.uint8)[:, None]
        klik_img(a, titik(zm, X, Y), caption="peta z di paru: pink = lebih terang dari toraks, biru = lebih gelap", width="stretch")
        kk = np.clip(ex["kasar"] / 2.5, 0, 1)
        km = (np.dstack([kk, kk ** 2, .2 * (1 - kk)]) * 255).astype(np.uint8)
        km[~seg["paru"]] = (rs[~seg["paru"]] * .3).astype(np.uint8)[:, None]
        klik_img(b, titik(km, X, Y), caption="peta kekasaran lokal (std 7×7): terang = belang", width="stretch")
        v = int(rs[Y, X])
        win = rs[max(0, Y - 3):Y + 4, max(0, X - 3):X + 4].astype(float)
        F = r["fitur"]
        st.code(f"z = (piksel − rata2_toraks) / sd_toraks = ({v} − {f(ex['mu_toraks'], 2)}) / {f(ex['sd_toraks'], 2)} = {f((v - ex['mu_toraks']) / ex['sd_toraks'])}\n"
                f"std lokal 7×7 di ({X}, {Y}) = {f(win.std(), 2)} → / sd_toraks = {f(win.std() / ex['sd_toraks'])}\n"
                f"median = nilai tengah z;  std = √(Σ(piksel − rata2)² / n);  homogenitas GLCM = Σ P(i,j) / (1 + (i − j)²)\n"
                f"asim_luas   = |{f(F['kanan_luas'])} − {f(F['kiri_luas'])}| = {f(F['asim_luas'])}\n"
                f"asim_median = |{f(F['kanan_median'])} − ({f(F['kiri_median'])})| = {f(F['asim_median'])}", language=None)
    kode("arya")

# ================================================================ 4. KEPUTUSAN
with tabs[4]:
    belajar.dasar_kotak([12])   # dasar & rumus baku paling atas (isi sama dengan demo HTML)
    belajar.materi_tahap("wuli", HASIL)   # data yang dipakai, kamus simbol, simulasi mini bergerak, ilustrasi (sama dengan demo)
    if P is None:
        st.warning("Tidak ada keputusan: segmentasi gagal.")
    else:
        bob = sorted(P["tabel"], key=lambda t_: t_["bobot"])
        kunci([[f"+{f(bob[-1]['bobot'], 2)}", f"{bob[-1]['fitur']}: paling mendorong ke TB", "tb"], [f(bob[0]["bobot"], 2), f"{bob[0]['fitur']}: paling mendorong ke Normal", "nr"],
               [f(THR), "threshold (90% TB latih tertangkap)", ""], [pc(P["p"]), "peluang TB rontgen ini", "tb" if P["keputusan"] == "TB" else "nr"]])
        df = pd.DataFrame(P["tabel"])[["fitur", "x", "rata2_latih", "sd_latih", "x_std", "bobot", "kontribusi"]]
        df["arah"] = np.where(df["kontribusi"] > 0, "▲ ke TB", "▼ ke Normal")
        st.dataframe(df.style.format({c_: "{:.3f}" for c_ in df.columns if c_ not in ("fitur", "arah")})
                     .map(lambda v: f"color: {PINK}" if v == "▲ ke TB" else f"color: {NBLUE}", subset=["arah"]), hide_index=True, width="stretch")
        sm = sum(t_["kontribusi"] for t_ in P["tabel"])
        st.code(f"x′ = (x − rata2_latih) / sd_latih      ← rata2 dan sd HANYA dari data latih\n"
                f"s  = b + Σ w·x′ = {f(P['intercept'])} + ({f(sm)}) = {f(P['s'])}\n"
                f"p  = 1 / (1 + e^(−s)) = 1 / (1 + {f(float(np.exp(-P['s'])), 4)}) = {f(P['p'], 4)}\n"
                f"p {'≥' if P['p'] >= THR else '<'} threshold {f(THR)} → ŷ = {1 if P['keputusan'] == 'TB' else 0} ({P['keputusan']})"
                + (f"      label asli y = {1 if lab == 'TB' else 0} ({lab})" if lab else ""), language=None)
        g1, g2 = st.columns(2)
        with g1:
            fig, ax = gambar(5.5, 2.8)
            ss = np.linspace(-6, 6, 200)
            ax.plot(ss, 1 / (1 + np.exp(-ss)), color="#7d8fff", lw=2, label="sigmoid")
            ax.axhline(THR, color=WARN, ls="--", lw=1.2, label="threshold")
            ax.axvline(np.clip(P["s"], -6, 6), color=PINK if P["keputusan"] == "TB" else NBLUE, lw=1.8, label="s rontgen ini")
            ax.set_xlabel("s")
            ax.set_ylabel("p")
            ax.legend(facecolor=BG, labelcolor=FG, fontsize=8, edgecolor=GRID)
            tampil(fig)
        with g2:
            fig, ax = gambar(5.5, 2.8)
            bins = np.linspace(0, 1, 41)
            ax.hist(SKOR.loc[SKOR["kelas"] == "Normal", "skor"], bins, color=NBLUE, alpha=.7, label="Normal (uji)")
            ax.hist(SKOR.loc[SKOR["kelas"] == "TB", "skor"], bins, color=PINK, alpha=.7, label="TB (uji)")
            ax.axvline(THR, color=WARN, ls="--", lw=1.2, label="threshold")
            ax.axvline(P["p"], color="#ffffff", lw=1.8, label="rontgen ini")
            ax.set_xlabel("skor (peluang TB)")
            ax.legend(facecolor=BG, labelcolor=FG, fontsize=8, edgecolor=GRID)
            tampil(fig)
        with st.expander("Kalkulator logistic: geser fitur, hitung y", expanded=True):
            st.markdown("**y** = label asli (1 = TB, 0 = Normal). **p** = peluang TB dari model. **ŷ** = jawaban model: 1 bila p ≥ threshold. "
                        "Geser x′ (fitur yang sudah distandardisasi; 0 = rata-rata data latih).")
            y_asli = st.radio("label asli y", [1, 0], index=0 if lab == "TB" else 1, horizontal=True, format_func=lambda v: f"{v} ({'TB' if v else 'Normal'})", key=f"ly_{nama}")
            cols = st.columns(3)
            xs = []
            for i, t_ in enumerate(P["tabel"]):
                xs.append(cols[i % 3].slider(t_["fitur"], -5.0, 5.0, float(np.clip(t_["x_std"], -5, 5)), .05, key=f"lc_{i}_{nama}"))
            s_ = P["intercept"] + sum(t_["bobot"] * x_ for t_, x_ in zip(P["tabel"], xs))
            p_ = 1 / (1 + np.exp(-s_))
            yh = int(p_ >= THR)
            ll = -(y_asli * np.log(max(p_, 1e-12)) + (1 - y_asli) * np.log(max(1 - p_, 1e-12)))
            st.code(f"s = b + Σ w·x′ = {f(P['intercept'])} + ({f(s_ - P['intercept'])}) = {f(s_)}\n"
                    f"p = 1 / (1 + e^(−s)) = {f(p_, 4)}\nŷ = {yh} ({'TB' if yh else 'Normal'})   y asli = {y_asli} → {'✔ benar' if yh == y_asli else '✘ salah'}\n"
                    f"log-loss = −[y·ln p + (1−y)·ln(1−p)] = {f(ll)}", language=None)
        with st.expander("Apa yang dilakukan logistic regression saat latihan"):
            st.markdown(f"1. **Standardisasi**: rata-rata dan sd tiap fitur dari {f(M4['n_latih'], 0)} foto latih; x′ = (x − rata2) / sd.\n"
                        "2. **Mulai** dengan w = 0, b = 0 → p = 0,5 untuk semua foto.\n"
                        "3. **Prediksi** p = 1 / (1 + e^(−(b + Σ w·x′))) untuk setiap foto latih.\n"
                        f"4. **Ukur kesalahan** L = Σ bobot_kelas · log-loss + ‖w‖² / (2C); bobot TB × {f(M4['n_latih'] / (2 * M4['n_tb']), 2)}, Normal × {f(M4['n_latih'] / (2 * M4['n_normal']), 2)}.\n"
                        "5. **Gradien** ∂L/∂wⱼ = Σ bobot_kelas · (p − y) · x′ⱼ + wⱼ / C.\n"
                        f"6. **Perbarui** w dan b (solver lbfgs), ulangi 3–6; berhenti setelah {M4['iterasi']} iterasi (log-loss latih {f(M4['log_loss_latih'])}).\n"
                        f"7. **Pilih threshold** di data latih supaya ≥ 90% TB tertangkap → {f(THR)}.")
    kode("wuli")

# ================================================================ 5. EVALUASI
with tabs[5]:
    belajar.dasar_kotak([13])   # dasar & rumus baku paling atas (isi sama dengan demo HTML)
    belajar.materi_tahap("bryan", HASIL)   # data yang dipakai, kamus simbol, simulasi mini bergerak, ilustrasi (sama dengan demo)
    kunci([[f(E["auc"]), "AUC data uji", "ok"], [pc(E["sensitivitas"]), "sensitivitas: TB tertangkap", "tb"], [pc(E["spesifisitas"]), "spesifisitas: Normal benar", "nr"],
           [f(E.get("auc_nlm")), "AUC NLM: tidak menyontek rumah sakit", ""]])
    st.caption(f"Rontgen yang sedang dibuka hanya satu titik. Angka di bawah dihitung dari semua {len(SKOR)} citra uji (hasil/5_evaluasi/skor_uji.csv).")
    thr = st.slider("Threshold (geser untuk melihat semua angka berubah)", 0.0, 1.0, THR, 0.005, key="thr_eval")
    c, md = evaluasi_md(SKOR, thr)
    e1, e2 = st.columns([1.2, 1])
    e1.markdown(md)
    with e2:
        from sklearn.metrics import roc_curve
        yv = (SKOR["kelas"] == "TB").astype(int)
        fpr, tpr, _ = roc_curve(yv, SKOR["skor"])
        fig, ax = gambar(4.2, 4.0)
        ax.fill_between(fpr, tpr, color=BLUE, alpha=.18)
        ax.plot(fpr, tpr, color="#7d8fff", lw=2, label=f"ROC (AUC {f(E['auc'])})")
        ax.plot([0, 1], [0, 1], color="#5d6589", ls="--", lw=1, label="tebak koin")
        ax.scatter([c["FP"] / max(1, c["FP"] + c["TN"])], [c["TP"] / max(1, c["TP"] + c["FN"])], color=PINK, zorder=3, label="threshold slider")
        ax.set_xlabel("1 − spesifisitas")
        ax.set_ylabel("sensitivitas")
        ax.legend(facecolor=BG, labelcolor=FG, fontsize=8, edgecolor=GRID, loc="lower right")
        tampil(fig)
    if abs(thr - THR) > 1e-9:
        st.info(f"Threshold resmi model: {f(THR)} (dipilih di data latih). AUC tidak berubah karena tidak bergantung threshold.")
    if P is not None:
        st.caption(f"Rontgen ini: skor {f(P['p'])} → {'TB' if P['p'] >= thr else 'Normal'} pada threshold {f(thr)}.")
    st.markdown("**Per sumber: apakah model menyontek asal rumah sakit?**")
    st.dataframe(pd.DataFrame(R["per_sumber"]), hide_index=True, width="stretch")
    st.caption("Hanya NLM yang punya TB dan Normal sekaligus. AUC NLM yang hampir sama dengan AUC semua → model memang melihat paru.")
    kode("bryan")

# ================================================================ KELAS
with tabs[6]:
    belajar.dasar_kotak([1])   # dasar & rumus baku paling atas (isi sama dengan demo HTML)
    belajar.materi_tahap("mia", HASIL)   # data yang dipakai, kamus simbol, simulasi mini bergerak, ilustrasi (sama dengan demo)
    sp = {f"{rw['bagian']}{rw['kelas']}": rw["n"] for rw in D0["split"]}
    q = {rw["kelas"]: rw for rw in R["tahap2"] if rw["sumber"] == "SEMUA"}
    src = {}
    for rw in D0["sumber"]:
        src.setdefault(rw["sumber"], {})[rw["kelas"]] = rw["n"]
    k1, k2 = st.columns(2)
    for col, kls, yv_, n_, ciri in [(k1, "TB", 1, D0["n_tb_file"], ["Bercak putih berawan (infiltrat, konsolidasi), paling sering di bagian atas paru",
                                                                   "Kavitas: lubang gelap berdinding tebal", "Fibrosis: paru mengerut dan mengecil",
                                                                   "Efusi pleura: cairan menutup sudut bawah paru", "Sering satu sisi → kanan dan kiri tidak simetris"]),
                                    (k2, "Normal", 0, D0["n_normal_file"], ["Paru gelap merata karena berisi udara", "Hanya garis halus pembuluh darah dan bayangan iga",
                                                                            "Kanan dan kiri hampir simetris", "Sudut bawah samping paru tajam"])]:
        with col:
            st.markdown(f"### {'🩷' if kls == 'TB' else '💙'} {kls} · label y = {yv_}")
            st.markdown(f"- Jumlah file: **{f(n_, 0)}**\n- Latih / uji: {f(sp.get('latih' + kls, 0), 0)} / {f(sp.get('uji' + kls, 0), 0)}\n"
                        f"- Sumber: {', '.join(f'{k} {f(v[kls], 0)}' for k, v in src.items() if v.get(kls))}\n- Segmentasi berhasil: {f(q[kls]['persen_berhasil'], 1)}%")
            st.markdown("**Kondisi paru yang terlihat:**\n" + "\n".join(f"- {c_}" for c_ in ciri))
    st.markdown("**Kondisi itu terlihat di angka (median data latih)**")
    fs = [k for k in ["kanan_median", "kiri_median", "kanan_glcm_homogen", "kanan_kasar_lokal", "kanan_luas", "asim_median"] if k in STT.index]
    st.dataframe(pd.DataFrame([{"fitur": k, "arti": arti_fitur(k), "median TB": round(STT.loc[k, "TB_median"], 3), "median Normal": round(STT.loc[k, "Normal_median"], 3),
                                "AUC 1 fitur": round(STT.loc[k, "auc_satu_fitur"], 2)} for k in fs]), hide_index=True, width="stretch")
    st.caption("Label diambil dari folder dataset (Tuberculosis → y = 1, Normal → y = 0). Program belajar meniru label itu dari 12 angka.")
    kode("mia")

# ================================================================ BELAJAR MENDALAM (belajar.py)
with tabs[7]:
    belajar.tampilkan(A, r, model, THR, STAT, SKOR, R, P, X, Y,
                      SimpleNamespace(f=f, pc=pc, kotak=kotak, titik=titik, klik=klik_img, clahe_titik=clahe_titik, gauss_titik=gauss_titik),
                      nama, bagian, HASIL, ROOT)

# ================================================================ PANDUAN UJIAN (isi sama dengan tab 'Panduan ujian' di demo HTML)
with tabs[8]:
    st.markdown("Satu baris per tahap: siapa yang menjelaskan, bukti visual mana yang ditunjukkan, dan apa tujuan teknisnya.")
    st.dataframe(pd.DataFrame(materi.UJIAN_TAHAP, columns=["tahap", "pemilik", "bukti visual (demo HTML)", "tujuan teknis"]),
                 hide_index=True, width="stretch")
    st.markdown("**Alur satu kalimat**")
    st.markdown(materi.UJIAN_ALUR.format(auc=f(E["auc"]), sens=pc(E["sensitivitas"]), spes=pc(E["spesifisitas"]), auc_nlm=f(E.get("auc_nlm"))),
                unsafe_allow_html=True)
    kol = st.columns(2)
    for j, (siapa, qs) in enumerate(materi.UJIAN_QA.items()):
        with kol[j % 2]:
            st.markdown(f"**{siapa}**")
            for q_, a_ in qs:
                with st.expander(q_):
                    st.markdown(a_)
    st.markdown("**Pertanyaan untuk seluruh tim**")
    for q_, a_ in materi.UJIAN_TIM:
        with st.expander(q_):
            st.markdown(a_)
