"""Tab BELAJAR MENDALAM untuk app_uji.py.

Untuk SATU rontgen yang sedang dibuka, setiap tahap pipeline dibedah:
    data apa yang masuk -> apa yang dihitung -> bagaimana menghitungnya (dengan angka asli) -> keputusan program -> data keluar,
lengkap dengan visual (citra, histogram, kurva, tabel, peta).

Modul ini TIDAK mengubah pipeline. Semua angka diambil dari hasil paru/satu_citra.proses_lengkap() yang sama
dengan pipeline. Langkah perantara yang tidak disimpan pipeline (misalnya tabel komponen saat membuang udara luar)
dihitung ulang memakai fungsi dan parameter yang SAMA, lalu dicek sama persis dengan keluaran pipeline (tanda ✔).
"""
from __future__ import annotations

import inspect
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import ndimage as ndi

from paru import config as C
from paru.tahap0_data import pack_bits, phash_langkah
from paru.tahap1_praproses import clahe_satu_petak, kernel_gauss
from paru.tahap2_segmentasi import _label, _lingkaran, batas_toraks, kupas_tepi, otsu
from paru.tahap3_fitur import FEATURE_NAMES, arti_fitur, glcm_manual, glcm_region, peta_kasar, zscore_toraks
from paru.tahap4_model import skor, threshold_sensitivitas
from paru.tahap5_evaluasi import auc_pasangan, auc_rank, confusion

N = C.TARGET_SIZE
BG, FG, GRID = "#131937", "#c9cff0", "#323a68"
PINK, BLUE, NBLUE, GOOD, WARN, UNGU, ABU = "#e8407f", "#3d5afe", "#2f6bf0", "#3fd3a3", "#f2a65a", "#c79bff", "#5d6589"
KANAN, KIRI = (80, 80, 235), (235, 140, 50)

from materi import BAB  # noqa: E402  (judul bab dipakai bersama dengan demo HTML)

CSS = """<style>
.bl-k{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px;margin:6px 0 16px}
.bl-k>div{background:#1a2150;border-radius:12px;padding:10px 13px;border-top:3px solid #7d8fff;font-size:.88rem;line-height:1.45}
.bl-k>div.h{border-top-color:#c79bff}.bl-k>div.p{border-top-color:#e8407f}.bl-k>div.o{border-top-color:#3fd3a3}
.bl-k b.t{display:block;font-size:.72rem;letter-spacing:.1em;color:#9fb0ff;margin-bottom:4px}
.bl-step{margin:22px 0 6px;padding:6px 12px;border-left:4px solid #e8407f;background:#171a3d;border-radius:0 10px 10px 0;font-weight:700}
.bl-why{background:#161c44;border:1px dashed #4a5596;border-radius:10px;padding:9px 13px;margin:8px 0;font-size:.88rem}
.bl-ok{color:#3fd3a3;font-weight:700}.bl-no{color:#ff6f91;font-weight:700}
</style>"""


# ================================================================ pembantu tampilan
def _kartu(masuk: str, hitung: str, putus: str, keluar: str) -> None:
    st.markdown(f'<div class="bl-k"><div><b class="t">📥 DATA MASUK</b>{masuk}</div><div class="h"><b class="t">🧮 YANG DIHITUNG</b>{hitung}</div>'
                f'<div class="p"><b class="t">⚖️ KEPUTUSAN PROGRAM</b>{putus}</div><div class="o"><b class="t">📤 DATA KELUAR</b>{keluar}</div></div>',
                unsafe_allow_html=True)


def _step(n, judul: str) -> None:
    st.markdown(f'<div class="bl-step">Langkah {n} · {judul}</div>', unsafe_allow_html=True)


def _why(teks: str) -> None:
    st.markdown(f'<div class="bl-why">🤔 <b>Kenapa begini?</b> {teks}</div>', unsafe_allow_html=True)


def _cek(sama: bool, apa: str) -> None:
    st.markdown(f'<span class="{"bl-ok" if sama else "bl-no"}">{"✔" if sama else "✘"} {apa}</span>', unsafe_allow_html=True)


def _fig(n: int = 1, w: float = 7.0, h: float = 2.6, rows: int = 1):
    fig, axs = plt.subplots(rows, n, figsize=(w, h), facecolor=BG)
    axs = np.atleast_1d(axs).ravel()
    for ax in axs:
        ax.set_facecolor(BG)
        for sp in ax.spines.values():
            sp.set_color(GRID)
        ax.tick_params(colors=FG, labelsize=7.5)
        ax.xaxis.label.set_color(FG)
        ax.yaxis.label.set_color(FG)
        ax.xaxis.label.set_fontsize(8)
        ax.yaxis.label.set_fontsize(8)
        ax.title.set_color(FG)
        ax.title.set_fontsize(9)
    return fig, axs


def _show(fig) -> None:
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def _leg(ax, loc="best") -> None:
    ax.legend(facecolor=BG, labelcolor=FG, fontsize=7, edgecolor=GRID, loc=loc)


def _heat(ax, a, cmap="magma", annot: str | None = None, fs: float = 5.5, vmin=None, vmax=None):
    im = ax.imshow(a, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    if annot:
        hi = np.nanmax(a) if vmax is None else vmax
        lo = np.nanmin(a) if vmin is None else vmin
        for (i, j), v in np.ndenumerate(a):
            c = "black" if (v - lo) > 0.6 * (hi - lo) else "white"
            ax.text(j, i, format(v, annot), ha="center", va="center", fontsize=fs, color=c)
    ax.set_xticks([])
    ax.set_yticks([])
    return im


def _rgb(a: np.ndarray, biner: bool = False) -> np.ndarray:
    g = (a.astype(np.uint8) * 255) if biner else np.clip(a, 0, 255).astype(np.uint8)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)


def _warnai(dasar: np.ndarray, masks, alpha: float = .6, redup: float = 1.0) -> np.ndarray:
    out = _rgb(dasar).astype(np.float64) * redup
    for m, c in masks:
        out[m] = out[m] * (1 - alpha) + np.array(c, dtype=np.float64) * alpha
    return out.clip(0, 255).astype(np.uint8)


def _besar(im: np.ndarray, k: int = 2) -> np.ndarray:
    return cv2.resize(im, (im.shape[1] * k, im.shape[0] * k), interpolation=cv2.INTER_NEAREST)


def _zoom(a: np.ndarray, cx: int, cy: int, n: int = 32, k: int = 8, biner: bool = False) -> np.ndarray:
    """Potongan n x n diperbesar k kali dengan garis kisi: setiap kotak = 1 piksel."""
    im = a if a.ndim == 3 else _rgb(a, biner)
    H = im.shape[0]
    x0, y0 = int(np.clip(cx - n // 2, 0, H - n)), int(np.clip(cy - n // 2, 0, H - n))
    z = cv2.resize(im[y0:y0 + n, x0:x0 + n], (n * k, n * k), interpolation=cv2.INTER_NEAREST)
    z[::k, :] = (z[::k, :] * .6).astype(np.uint8)
    z[:, ::k] = (z[:, ::k] * .6).astype(np.uint8)
    px, py = (cx - x0) * k, (cy - y0) * k
    cv2.rectangle(z, (px, py), (px + k - 1, py + k - 1), (255, 77, 109), 2)
    return z


def _kode(fns, judul: str = "Kode Python asli yang dijalankan") -> None:
    with st.expander(judul):
        for fn in fns:
            st.code(inspect.getsource(fn), language="python")


def _tabel_matriks(a: np.ndarray, fmt: str = "{:d}", sorot=None) -> None:
    df = pd.DataFrame(a)
    sty = df.style.format(fmt)
    if sorot is not None:
        sty = sty.apply(lambda col: [sorot(v) for v in col])
    st.dataframe(sty, width="stretch")


def _pilih_label(lab: np.ndarray, warna: dict, dasar: np.ndarray, teks: dict | None = None) -> np.ndarray:
    """Komponen berwarna di atas citra redup, diperbesar 2x, nomor komponen ditulis di pusatnya."""
    out = _rgb(dasar).astype(np.float64) * .35
    for k, c in warna.items():
        out[lab == k] = c
    out = _besar(out.clip(0, 255).astype(np.uint8), 2)
    for k, (cy, cx) in (teks or {}).items():
        cv2.putText(out, str(k), (int(cx * 2) - 7, int(cy * 2) + 5), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, str(k), (int(cx * 2) - 7, int(cy * 2) + 5), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


# ================================================================ perhitungan ulang (fungsi & parameter sama dengan pipeline)
def _otsu_lengkap(o: dict) -> dict:
    """Semua besaran Otsu untuk setiap t, termasuk varians di dalam kelas (σ²_W) yang tidak disimpan pipeline."""
    hist = o["hist"].astype(np.float64)
    n = hist.sum()
    p = hist / n
    lv = np.arange(256, dtype=np.float64)
    w0 = np.cumsum(p)
    w1 = 1 - w0
    c1 = np.cumsum(p * lv)
    c2 = np.cumsum(p * lv ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        mu0 = c1 / w0
        mu1 = (c1[-1] - c1) / w1
        v0 = c2 / w0 - mu0 ** 2
        v1 = (c2[-1] - c2) / w1 - mu1 ** 2
    sb2 = np.nan_to_num(w0 * w1 * (mu0 - mu1) ** 2)
    sw2 = w0 * np.nan_to_num(v0) + w1 * np.nan_to_num(v1)
    valid = (w0 > 0) & (w1 > 1e-12)
    return {"n": n, "hist": hist, "p": p, "w0": w0, "w1": w1, "mu0": mu0, "mu1": mu1, "v0": v0, "v1": v1,
            "sb2": sb2, "sw2": sw2, "muT": c1[-1], "sT2": float(c2[-1] - c1[-1] ** 2), "valid": valid}


def _kupas_rinci(gelap: np.ndarray, kotak_t) -> dict:
    """Salinan langkah kupas_tepi() yang memisahkan 4 arah (untuk diwarnai). Gabungannya dicek = kupas_tepi()."""
    x0, x1, y0, y1 = kotak_t
    g = gelap[y0:y1 + 1, x0:x1 + 1].astype(np.uint8)
    hh, ww = g.shape
    b = C.KUPAS_BINGKAI
    gj = g.copy()
    gj[:b, :] = gj[-b:, :] = 1
    gj[:, :b] = gj[:, -b:] = 1

    def jalan(arr, axis, maks):
        run = np.cumprod(arr, axis=axis)
        panjang = run.sum(axis=axis, keepdims=True)
        return (run > 0) & (panjang <= maks), panjang

    mh = C.KUPAS_MAKS_ATAS_BAWAH * hh
    m_ki, p_ki = jalan(gj, 1, ww)
    m_ka, p_ka = jalan(gj[:, ::-1], 1, ww)
    m_at, p_at = jalan(gj, 0, mh)
    m_bw, p_bw = jalan(gj[::-1], 0, mh)
    arah = {"kiri": m_ki, "kanan": m_ka[:, ::-1], "atas": m_at, "bawah": m_bw[::-1]}
    full = {}
    for k, m in arah.items():
        z = np.zeros_like(gelap, dtype=bool)
        z[y0:y1 + 1, x0:x1 + 1] = m & (g > 0)
        full[k] = z
    return {"arah": full, "gj": gj, "g": g, "mh": mh, "ww": ww, "hh": hh,
            "p": {"kiri": p_ki[:, 0], "kanan": p_ka[:, 0], "atas": p_at[0], "bawah": p_bw[0]}}


def _komponen_udara(seg: dict, luar: np.ndarray) -> dict:
    """Langkah 3b segmentasi() diulang dengan rinci: tabel tiap komponen dan keputusannya."""
    kotak = seg["kotak"]
    gelap_dalam = seg["gelap"] & ~luar
    se_e = _lingkaran(C.ERODE_RADIUS)
    er = cv2.erode(gelap_dalam.astype(np.uint8), se_e) > 0
    lab, n = _label(er)
    tepi = kotak & ~(cv2.erode(kotak.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    rows, udara_ids, paru_ids, pusat = [], [], [], {}
    for k in range(1, n + 1):
        m = lab == k
        area = int(m.sum())
        kontak = int((m & tepi).sum())
        batas = C.AIR_CONTACT_RATIO * np.sqrt(area)
        if area < 20:
            kep = "terlalu kecil (< 20 px), diabaikan"
        elif kontak > batas:
            kep = "UDARA LUAR → dibuang"
            udara_ids.append(k)
        else:
            kep = "kandidat paru → disimpan"
            paru_ids.append(k)
        cy, cx = ndi.center_of_mass(m)
        if area >= 20:
            pusat[k] = (cy, cx)
        rows.append({"no": k, "luas (px, sesudah erosi)": area, "kontak tepi kotak (px)": kontak,
                     "batas = 1,0 × √luas": round(batas, 1), "kontak > batas?": "ya" if kontak > batas else "tidak", "keputusan": kep})
    udara = ((cv2.dilate(np.isin(lab, udara_ids).astype(np.uint8), se_e) > 0) & gelap_dalam) | luar
    tanpa = (cv2.dilate(np.isin(lab, paru_ids).astype(np.uint8), se_e) > 0) & gelap_dalam
    return {"gelap_dalam": gelap_dalam, "erosi": er, "lab": lab, "tepi": tepi, "tabel": pd.DataFrame(rows),
            "udara_ids": udara_ids, "paru_ids": paru_ids, "pusat": pusat, "udara": udara, "tanpa_udara": tanpa}


def _komponen_paru(seg: dict) -> dict:
    """Langkah 4 segmentasi() diulang: tabel komponen sesudah closing dan siapa yang terpilih."""
    h, w = seg["kotak"].shape
    mid = seg["toraks"]["garis_tengah"]
    labc, nc = _label(seg["tersambung"])
    rows, terbaik, pusat = [], {"kanan": (0, 0), "kiri": (0, 0)}, {}
    for k in range(1, nc + 1):
        m = labc == k
        area = int(m.sum())
        cy, cx = ndi.center_of_mass(m)
        pusat[k] = (cy, cx)
        ok_luas = area >= C.MIN_LUNG_FRACTION * h * w
        ok_y = C.LUNG_Y_RANGE[0] * h <= cy <= C.LUNG_Y_RANGE[1] * h
        sisi = "kanan" if cx < mid else "kiri"
        if ok_luas and ok_y:
            terbaik[sisi] = max(terbaik[sisi], (area, k))
        rows.append({"no": k, "luas (px)": area, "% citra": round(100 * area / (h * w), 2), "pusat y": round(cy, 1), "pusat x": round(cx, 1),
                     "sisi garis tengah": f"{sisi} (x {'<' if cx < mid else '≥'} {mid})",
                     f"luas ≥ {C.MIN_LUNG_FRACTION:.0%}?": "ya" if ok_luas else "tidak",
                     f"pusat y di {C.LUNG_Y_RANGE[0]:.0%}–{C.LUNG_Y_RANGE[1]:.0%}?": "ya" if ok_y else "tidak"})
    pilih = {s: k for s, (_, k) in terbaik.items() if k > 0}
    luas_min = C.MIN_LUNG_FRACTION * h * w
    for rw in rows:
        sisi = rw["sisi garis tengah"].split(" ")[0]
        dipilih = next((s for s, k in pilih.items() if k == rw["no"]), None)
        rw["keputusan"] = f"DIPILIH: paru {dipilih}" if dipilih else "dibuang"
        if dipilih:
            rw["alasan"] = f"lolos 2 syarat dan paling luas di sisi {sisi}"
        elif rw["luas (px)"] < luas_min:
            rw["alasan"] = (f"terlalu kecil: {rw['luas (px)']} px < {C.MIN_LUNG_FRACTION:.0%} × {h * w} = {luas_min:.0f} px "
                            "(sisa bayangan, pembuluh, celah antar-iga)")
        elif not (C.LUNG_Y_RANGE[0] * h <= rw["pusat y"] <= C.LUNG_Y_RANGE[1] * h):
            rw["alasan"] = (f"pusat y = {rw['pusat y']} di luar {C.LUNG_Y_RANGE[0] * h:.0f}–{C.LUNG_Y_RANGE[1] * h:.0f} "
                            f"({'leher/bahu' if rw['pusat y'] < C.LUNG_Y_RANGE[0] * h else 'perut: gas lambung/usus'})")
        else:
            a_menang = terbaik[sisi][0]
            rw["alasan"] = (f"lolos 2 syarat, tetapi kalah luas dari potongan no {terbaik[sisi][1]} ({a_menang} px) di sisi {sisi}: "
                            "satu sisi garis tengah hanya boleh 1 paru")
    return {"labc": labc, "tabel": pd.DataFrame(rows), "pilih": pilih, "pusat": pusat, "terbaik": terbaik}


def _jejak_piksel(c, x: int, y: int, luar: np.ndarray, ku: dict, kp: dict) -> list[dict]:
    """Ikuti SATU piksel melewati setiap aturan segmentasi; berhenti di aturan yang membuangnya."""
    seg = c.seg
    x0, x1, y0, y1 = seg["toraks"]["kotak"]
    t2 = seg["otsu"]["t"]
    v = int(c.hl[y, x])
    out = []

    def tambah(aturan, data, hasil, lanjut):
        out.append({"aturan": aturan, "data piksel ini": data, "hasil": hasil, "lanjut?": "✔ lanjut" if lanjut else "✘ BERHENTI di sini"})
        return lanjut

    if not tambah("1 · di dalam kotak toraks? (Otsu 1 + profil 25%)", f"x = {x} di {x0}…{x1}, y = {y} di {y0}…{y1}",
                  "ya" if seg["kotak"][y, x] else "tidak: di luar daerah kerja", bool(seg["kotak"][y, x])):
        return out
    if not tambah(f"2 · gelap? (Otsu 2: nilai halus ≤ t₂ = {t2})", f"nilai halus = {v}",
                  f"{v} ≤ {t2} → gelap" if v <= t2 else f"{v} > {t2} → terang (tulang/jantung/diafragma/jaringan)", v <= t2):
        if seg["paru"][y, x]:
            out[-1]["hasil"] += "; nanti DIKEMBALIKAN oleh closing/isi lubang (lihat baris bawah)"
            out[-1]["lanjut?"] = "↪ lanjut lewat closing / isi lubang"
        else:
            return out
    if v <= t2:
        kr = _kupas_rinci(seg["gelap"], seg["toraks"]["kotak"])
        arah = [k for k, m in kr["arah"].items() if m[y, x]]
        if not tambah("3 · dikupas dari tepi?", "jalan lurus dari tepi kotak sampai piksel terang pertama",
                      f"ya, dari {' & '.join(arah)}: gelap tersambung lurus ke tepi = dianggap di luar dinding dada" if luar[y, x]
                      else "tidak: terhalang piksel terang (dinding dada)", not luar[y, x]):
            return out
        lanjut = bool(ku["tanpa_udara"][y, x])
        if ku["udara"][y, x]:
            hasil = "termasuk potongan yang menempel panjang di tepi kotak → udara luar"
        elif lanjut:
            hasil = "termasuk potongan kandidat paru"
        else:
            hasil = f"hilang saat erosi r = {C.ERODE_RADIUS} (bagian sangat tipis atau potongan < 20 px)"
        if not tambah(f"4 · udara luar? (kontak tepi > {C.AIR_CONTACT_RATIO} × √luas)", "potongan sesudah erosi", hasil, lanjut or bool(seg["paru"][y, x])):
            return out
    k = int(kp["labc"][y, x])
    if not seg["tersambung"][y, x]:
        if seg["paru"][y, x]:
            tambah("5 · closing", "tidak tertutup closing", "tetapi berada di dalam paru → diisi sebagai lubang", True)
        else:
            tambah("5 · closing", "-", "tidak termasuk masker sesudah closing", False)
            return out
    else:
        if not tambah(f"5 · closing r = {C.CLOSE_RADIUS}", f"potongan no {k}",
                      "sudah 1 sebelumnya" if seg["tanpa_udara"][y, x] else "DITAMBAHKAN closing (celah sempit ditutup)", True):
            return out
        rw = kp["tabel"][kp["tabel"]["no"] == k]
        dip = k in kp["pilih"].values()
        if not tambah("6 · potongan terpilih? (1 terbesar per sisi garis tengah)", f"potongan no {k}",
                      rw["alasan"].iloc[0] if len(rw) else "-", dip or bool(seg["paru"][y, x])):
            return out
    akhir = "paru kanan" if seg["kanan"][y, x] else "paru kiri" if seg["kiri"][y, x] else "bukan paru"
    tambah("7 · isi lubang → masker akhir", "", f"= {akhir}" + (" (diisi sebagai lubang)" if seg["paru"][y, x] and not seg["dua_terbesar"][y, x] else ""),
           bool(seg["paru"][y, x]))
    return out


SEBAB_BAWAH = {
    "terang": ("piksel di bawahnya TERANG (> t₂): kubah diafragma, hati/limpa, jantung", (242, 166, 90)),
    "kupas_bawah": ("gelap, tetapi tersambung lurus ke tepi BAWAH kotak (≤ 15% tinggi) → dikupas", (232, 64, 127)),
    "kupas_samping": ("gelap dan tersambung lurus ke tepi KIRI/KANAN kotak → dikupas (udara luar, atau paru yang menyentuh tepi foto)", (255, 60, 60)),
    "udara": ("gelap, tetapi masuk potongan udara luar", (255, 110, 160)),
    "erosi": (f"gelap, tetapi terputus saat erosi r = {C.ERODE_RADIUS} (sambungan tipis)", (199, 155, 255)),
    "lain": ("gelap, tetapi potongan lain yang tidak tersambung (gas lambung/usus) → dibuang", (63, 211, 200)),
    "kotak": ("sudah sampai batas bawah kotak toraks", (255, 210, 60)),
}


def _sebab_batas_bawah(c, luar: np.ndarray, ku: dict, kp: dict, kr: dict) -> dict:
    """Untuk setiap kolom paru: piksel tepat DI BAWAH ujung bawah masker, dan aturan mana yang menghentikan paru di situ."""
    seg = c.seg
    t2 = seg["otsu"]["t"]
    y1 = seg["toraks"]["kotak"][3]
    titik_ujung, hitung = [], {k: 0 for k in SEBAB_BAWAH}
    for s in ("kanan", "kiri"):
        m = seg[s]
        if not m.any():
            continue
        k_pilih = kp["pilih"].get(s, -1)
        for x in np.where(m.any(axis=0))[0]:
            yb = int(np.where(m[:, x])[0].max())
            yy = yb + 1
            if yy > y1 or yy >= N:
                sb = "kotak"
            elif c.hl[yy, x] > t2:
                sb = "terang"
            elif luar[yy, x]:
                sb = "kupas_bawah" if kr["arah"]["bawah"][yy, x] or kr["arah"]["atas"][yy, x] else "kupas_samping"
            elif ku["udara"][yy, x]:
                sb = "udara"
            elif seg["tersambung"][yy, x] and kp["labc"][yy, x] != k_pilih:
                sb = "lain"
            else:
                sb = "erosi"
            hitung[sb] += 1
            titik_ujung.append((s, int(x), yb, sb))
    return {"titik": titik_ujung, "hitung": hitung}


def _peringatan_foto_rapat(c, kr: dict) -> None:
    """Deteksi 2 keadaan yang membuat aturan segmentasi berperilaku lain: kotak = seluruh citra, dan paru menyentuh tepi kiri/kanan."""
    seg = c.seg
    x0, x1, y0, y1 = seg["toraks"]["kotak"]
    if (x1 - x0 + 1) * (y1 - y0 + 1) >= 0.97 * N * N:
        st.warning(f"**Foto terpotong rapat: kotak toraks = hampir seluruh citra** (x {x0}…{x1}, y {y0}…{y1}). Otsu 1 tidak menemukan latar hitam, "
                   f"karena tubuh mengisi seluruh foto. Setiap kolom dan baris punya > {C.PROFILE_THRESHOLD:.0%} piksel 'tubuh', jadi kotak tidak memotong apa pun. "
                   f"Akibatnya Otsu 2 menghitung piksel yang SAMA dengan Otsu 1, sehingga t₂ = t₁ = {seg['otsu']['t']}.")
    lab, _ = _label(seg["gelap"] | seg["paru"])                    # daerah gelap yang tersambung dengan paru
    ids = np.unique(lab[seg["paru"]])
    samping = (kr["arah"]["kiri"] | kr["arah"]["kanan"]) & np.isin(lab, ids[ids > 0]) & ~seg["paru"]
    if samping.sum() > 0.05 * max(1, seg["paru"].sum()):
        st.info(f"**{samping.sum():,} piksel gelap yang tersambung dengan paru dikupas dari tepi kiri/kanan** (merah di gambar). ".replace(",", ".")
                + "Kupas tepi berjalan dari tepi kotak ke dalam selama piksel masih gelap, dan berhenti di piksel terang pertama (biasanya dinding dada). "
                "Daerah merah bisa berupa (a) **udara di luar tubuh** yang memang benar dibuang, atau (b) **bagian paru yang menyentuh tepi foto**: "
                "kalau foto dipotong pas di paru sehingga dinding dada tidak terlihat, tidak ada piksel terang yang menghentikan langkah, jadi paru ikut "
                f"terbuang. Dari kiri/kanan panjang kupas tidak dibatasi (dari atas/bawah dibatasi {C.KUPAS_MAKS_ATAS_BAWAH:.0%} tinggi kotak). "
                "Kalau merahnya menempel langsung di bawah/samping paru dengan batas lurus, itu kasus (b): keterbatasan aturan, bukan salah hitung.")
        im = _warnai(c.hl, [(seg["kanan"], KANAN), (seg["kiri"], KIRI), (samping, (255, 60, 60))], .6)
        st.image(c.H.kotak(im, seg, False), caption="merah = gelap di sebelah paru yang terbuang oleh kupas dari kiri/kanan", width=360)

# ================================================================ BAB · KENAPA MASKER BEGINI
def bab_kenapa(c) -> None:
    f, pc, seg = c.f, c.pc, c.seg
    X, Y = c.X, c.Y
    x0, x1, y0, y1 = seg["toraks"]["kotak"]
    t2 = seg["otsu"]["t"]
    luar = kupas_tepi(seg["gelap"], seg["toraks"]["kotak"])
    kr = _kupas_rinci(seg["gelap"], seg["toraks"]["kotak"])
    ku = _komponen_udara(seg, luar)
    kp = _komponen_paru(seg)
    st.subheader("Kenapa masker paru berbentuk begini? Dasar setiap keputusan")
    _peringatan_foto_rapat(c, kr)
    _kartu("Citra halus (sesudah CLAHE + Gaussian) dan semua masker perantara dari bab 4–8.",
           "Untuk satu piksel: aturan mana yang dilewati dan mana yang menghentikannya. Untuk batas bawah: aturan apa yang menghentikan paru di setiap kolom.",
           "Masker hanya berdasarkan <b>kecerahan</b> (gelap = berisi udara) dan <b>bentuk/posisi</b> (tersambung, menempel tepi, luas, sisi garis tengah). "
           "Tidak ada aturan tentang penyakit.",
           "Penjelasan untuk setiap piksel yang dibuang atau dipertahankan.")
    _step(1, "Masker dibuat berdasarkan apa?")
    st.markdown(f"""
| # | Aturan | Dasar fisik / alasan | Angka rontgen ini |
|---|---|---|---|
| 1 | Daerah kerja = **kotak toraks** | kolom/baris yang > 25% isinya tubuh (Otsu 1); latar & label di pinggir foto tidak ikut | x {x0}…{x1}, y {y0}…{y1} |
| 2 | **Gelap** = nilai halus ≤ t₂ | paru berisi udara → sinar-X tembus → film gelap; tulang, jantung, diafragma, hati menahan sinar → terang | t₂ = {t2} (dipilih Otsu otomatis) |
| 3 | **Kupas tepi**: gelap yang tersambung lurus ke tepi kotak dibuang | paru selalu dikelilingi dinding dada yang terang; gelap yang bisa dicapai dari luar tanpa menabrak terang = udara di luar tubuh | {f(int(luar.sum()), 0)} px dikupas |
| 4 | **Udara luar**: potongan yang menempel tepi lebih dari √luas dibuang | paru tidak menempel panjang di tepi kotak; udara samping tubuh/ketiak menempel | {len(ku['udara_ids'])} potongan dibuang |
| 5 | **Closing** r = {C.CLOSE_RADIUS} | bayangan iga memotong paru menjadi pita-pita; celah < {2 * C.CLOSE_RADIUS} px disambung | {f(int((seg['tersambung'] & ~seg['tanpa_udara']).sum()), 0)} px ditambah |
| 6 | **1 potongan terbesar per sisi** garis tengah, luas ≥ {C.MIN_LUNG_FRACTION:.0%}, pusat y {C.LUNG_Y_RANGE[0]:.0%}–{C.LUNG_Y_RANGE[1]:.0%} | manusia punya tepat 2 paru, kanan & kiri tulang belakang, di tengah tinggi foto | {len(kp['tabel'])} potongan → {len(kp['pilih'])} dipilih |
| 7 | **Isi lubang** | bercak TB terang di dalam paru tetap bagian paru | {f(int((seg['paru'] & ~seg['dua_terbesar']).sum()), 0)} px diisi |
""")
    _step(2, f"Jejak keputusan untuk titik ({X}, {Y}) — geser slider x/y di atas untuk titik lain")
    jejak = _jejak_piksel(c, X, Y, luar, ku, kp)
    j1, j2 = st.columns([1, 1.6])
    im = _warnai(c.hl, [(seg["kanan"], KANAN), (seg["kiri"], KIRI)], .45)
    c.H.klik(j1, c.H.titik(c.H.kotak(im, seg), X, Y, 10), caption="kotak merah = titik yang dilacak", width="stretch")
    j2.dataframe(pd.DataFrame(jejak), hide_index=True, width="stretch")
    akhir = "PARU " + ("KANAN" if seg["kanan"][Y, X] else "KIRI") if seg["paru"][Y, X] else "BUKAN PARU"
    j2.markdown(f"Kesimpulan: piksel ({X}, {Y}) = **{akhir}**. Baris terakhir tabel = aturan yang memutuskan.")
    _step(3, "Kenapa batas BAWAH paru terpotong di situ?")
    sb = _sebab_batas_bawah(c, luar, ku, kp, kr)
    tot = max(1, sum(sb["hitung"].values()))
    im = _rgb(c.rs).copy()
    for _, x, yb, k in sb["titik"]:
        im[max(0, yb - 1):yb + 2, x] = SEBAB_BAWAH[k][1]
    im = c.H.kotak(im, seg, False)
    hy = C.KUPAS_MAKS_ATAS_BAWAH * (y1 - y0 + 1)
    im[int(C.LUNG_Y_RANGE[1] * N), :] = (120, 120, 140)
    b1, b2 = st.columns([1, 1.3])
    b1.image(_besar(im, 2), caption="ujung bawah masker di setiap kolom, diwarnai menurut sebabnya; garis abu = 85% tinggi citra", width="stretch")
    with b2:
        rows = [{"sebab paru berhenti": SEBAB_BAWAH[k][0], "jumlah kolom": n_, "%": round(100 * n_ / tot, 1)} for k, n_ in sb["hitung"].items() if n_]
        st.dataframe(pd.DataFrame(rows).sort_values("jumlah kolom", ascending=False), hide_index=True, width="stretch")
        st.markdown("".join(f'<span style="display:inline-block;width:11px;height:11px;background:rgb{w_};border-radius:2px;margin:0 4px 0 10px"></span>{k}'
                            for k, (_, w_) in SEBAB_BAWAH.items() if sb["hitung"][k]), unsafe_allow_html=True)
    st.markdown(f"""
**Cara membacanya.** Batas bawah **tidak** ditentukan oleh garis yang dipasang manusia. Program tidak tahu di mana diafragma.
Paru berhenti di baris pertama tempat salah satu aturan di atas gagal. Biasanya (sebab jingga):
- **Kubah diafragma** melengkung ke atas. Di bawahnya ada hati (kanan) dan limpa/lambung (kiri), yang padat → terang → nilai halus > t₂ = {t2}.
- **Paru bagian belakang bawah** sebenarnya masih ada di balik kubah diafragma (sudut kostofrenikus posterior), tetapi di foto PA bayangannya
  tertumpuk hati/diafragma sehingga terang. Segmentasi berbasis kecerahan memang **tidak bisa** melihatnya. Ini keterbatasan metode, bukan bug.
- Di sisi kiri bawah, **bayangan jantung** juga terang, jadi paru kiri bawah dekat garis tengah terpotong lebih tinggi.
- **Gas lambung** (gelembung gelap di bawah diafragma kiri) gelap, tetapi terpisah dari paru oleh diafragma yang terang. Ia menjadi potongan
  sendiri dengan pusat y rendah atau luas kecil → dibuang di aturan 6 (sebab hijau tosca).
- Kupas dari bawah hanya boleh menempuh {C.KUPAS_MAKS_ATAS_BAWAH:.0%} tinggi kotak = {f(hy, 1)} px. Lintasan gelap yang lebih panjang dianggap paru
  yang menyentuh tepi foto, jadi **tidak** dikupas (pengaman supaya paru tidak ikut terbuang).
""")
    kanan_x = [x for s, x, _, _ in sb["titik"] if s == "kanan"]
    kiri_x = [x for s, x, _, _ in sb["titik"] if s == "kiri"]
    pilihan = [("kolom titik slider", X)] + ([("tengah paru kanan", int(np.median(kanan_x)))] if kanan_x else []) + \
              ([("tengah paru kiri", int(np.median(kiri_x)))] if kiri_x else [])
    nm = st.radio("Kolom yang diplot", [p[0] for p in pilihan], horizontal=True, key="bl_kenapa_kolom")
    xc = dict(pilihan)[nm]
    col_paru = np.where(seg["paru"][:, xc])[0]
    fig, (ax,) = _fig(1, 9, 2.8)
    ax.plot(np.arange(N), c.hl[:, xc], color="#ffffff", lw=1.6, label=f"nilai halus di kolom x = {xc}")
    ax.axhline(t2, color=WARN, ls="--", label=f"t₂ = {t2}")
    for yy in col_paru:
        ax.axvspan(yy - .5, yy + .5, color=GOOD, alpha=.15, lw=0)
    ax.axvline(y0, color="#ffd23c", lw=1)
    ax.axvline(y1, color="#ffd23c", lw=1, label="batas kotak")
    if len(col_paru):
        yb = int(col_paru.max())
        ax.axvline(yb, color=PINK, lw=1.5, label=f"ujung bawah paru y = {yb}")
    ax.set_xlabel("y (atas → bawah)")
    ax.set_xlim(0, N - 1)
    _leg(ax, "upper left")
    _show(fig)
    if len(col_paru) and col_paru.max() + 1 < N:
        yb = int(col_paru.max())
        st.markdown(f"Hijau = baris yang masuk paru. Di y = {yb} nilai halus = {c.hl[yb, xc]}; satu baris di bawahnya (y = {yb + 1}) nilainya "
                    f"**{c.hl[yb + 1, xc]}** → {'> t₂: terang, paru berhenti' if c.hl[yb + 1, xc] > t2 else '≤ t₂: masih gelap, berhenti karena aturan lain (lihat tabel sebab)'}.")
    _step(4, "Kenapa di langkah '2 terbesar' ada potongan yang dibuang (abu-abu)?")
    st.markdown("Sesudah closing, masker masih berisi beberapa potongan terpisah. Setiap potongan diuji **berurutan**:")
    st.code(f"syarat A: luas ≥ {C.MIN_LUNG_FRACTION:.0%} × {N * N} = {C.MIN_LUNG_FRACTION * N * N:.0f} px      → kalau tidak: terlalu kecil untuk paru\n"
            f"syarat B: pusat y di {C.LUNG_Y_RANGE[0] * N:.0f}–{C.LUNG_Y_RANGE[1] * N:.0f}                → kalau tidak: di leher/bahu atau di perut\n"
            f"sisi    : pusat x < garis tengah {seg['toraks']['garis_tengah']} → sisi kanan pasien, selain itu kiri\n"
            "pilih   : dari yang lolos A dan B, ambil 1 yang PALING LUAS di setiap sisi; sisanya dibuang", language=None)
    warna_k = {int(k): (110, 110, 120) for k in kp["tabel"]["no"]}
    for s, k in kp["pilih"].items():
        warna_k[k] = KANAN if s == "kanan" else KIRI
    k1, k2 = st.columns([1, 1.6])
    k1.image(_pilih_label(kp["labc"], warna_k, c.hl, kp["pusat"]), caption="nomor = potongan; abu = dibuang", width="stretch")
    k2.dataframe(kp["tabel"][["no", "luas (px)", "% citra", "pusat y", "sisi garis tengah", "keputusan", "alasan"]], hide_index=True, width="stretch")
    _why("Kenapa hanya yang terbesar? Paru adalah daerah gelap terbesar di setiap sisi dada. Potongan gelap lain (celah antar-iga yang lolos closing, "
         "trakea, gas lambung, bayangan di bawah ketiak) lebih kecil. Kalau ikut dihitung, fitur seperti median dan luas akan tercampur daerah yang bukan paru. "
         "Konsekuensinya: kalau satu paru terbelah dua oleh bercak besar, potongan yang lebih kecil ikut terbuang; sebagian dikembalikan oleh closing dan isi lubang.")


# ================================================================ (BAB 0 di bawah)


@st.cache_data(show_spinner=False)
def _csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner="Melatih ulang logistic regression dengan gradient descent ...")
def _latih_gd(path: str, iters: int = 2000, eta: float = 1.0) -> dict:
    """Logistic regression dilatih ulang 'dengan tangan' (gradient descent biasa), fungsi rugi sama dengan scikit-learn:
    L = Σ bobot_kelas·log-loss + ‖w‖²/(2C). Dipakai untuk menunjukkan bahwa bobot model memang hasil minimisasi ini."""
    df = pd.read_csv(path)
    L = df[(df["bagian"] == "latih") & df["seg_ok"].astype(bool)]
    X = L[FEATURE_NAMES].to_numpy(dtype=np.float64)
    y = L["label"].to_numpy(dtype=np.float64)
    mu, sd = X.mean(0), X.std(0)
    Xs = (X - mu) / sd
    n, n1 = len(y), int(y.sum())
    n0 = n - n1
    cw = np.where(y == 1, n / (2 * n1), n / (2 * n0))
    w, b = np.zeros(X.shape[1]), 0.0
    hist_loss, hist_w, hist_b = [], [], []
    g0w = g0b = None
    for it in range(iters):
        p = 1 / (1 + np.exp(-(Xs @ w + b)))
        pc_ = np.clip(p, 1e-12, 1 - 1e-12)
        loss = (cw * -(y * np.log(pc_) + (1 - y) * np.log(1 - pc_))).sum() + (w @ w) / (2 * C.LR_C)
        e = cw * (p - y)
        gw = Xs.T @ e + w / C.LR_C
        gb = e.sum()
        if it == 0:
            g0w, g0b = gw / n, gb / n
        if it < 50 or it % 10 == 0:
            hist_loss.append((it, loss / n))
            hist_w.append((it, w.copy()))
            hist_b.append(b)
        w = w - eta * gw / n
        b = b - eta * gb / n
    return {"w": w, "b": b, "mu": mu, "sd": sd, "n": n, "n1": n1, "n0": n0, "cw1": n / (2 * n1), "cw0": n / (2 * n0),
            "loss": hist_loss, "hw": hist_w, "hb": hist_b, "g0w": g0w, "g0b": g0b, "iters": iters, "eta": eta,
            "X": X, "y": y}


@st.cache_data(show_spinner=False)
def _bootstrap_auc(y: tuple, s: tuple, n: int = 500, seed: int = C.SEED) -> np.ndarray:
    y, s = np.asarray(y), np.asarray(s)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            out.append(auc_rank(y[i], s[i]))
    return np.array(out)


# ================================================================ BAB 0 · PETA BESAR
def bab_peta(c) -> None:
    f, seg, pre, ex = c.f, c.seg, c.pre, c.ex
    st.subheader("Peta besar: dari file PNG sampai keputusan TB / Normal")
    st.markdown("Pipeline ini adalah rangkaian fungsi. Keluaran satu tahap menjadi masukan tahap berikutnya. "
                "Di setiap tahap **bentuk data berubah**: gambar warna → gambar abu-abu → gambar biner (0/1) → 12 angka → 1 peluang → 1 keputusan. "
                "Bab-bab berikutnya membedah setiap panah di diagram ini dengan angka asli rontgen yang sedang dibuka.")
    nl = int(seg["paru"].sum())
    p_txt = "–" if c.P is None else f(c.P["p"], 3)
    dot = f"""digraph G {{
 rankdir=LR; bgcolor="transparent"; nodesep=.25; ranksep=.35;
 node [shape=box, style="rounded,filled", fillcolor="#1a2150", color="#7d8fff", fontcolor="#e6e9ff", fontname="Helvetica", fontsize=10];
 edge [color="#9aa5c8", fontcolor="#c9cff0", fontname="Helvetica", fontsize=8];
 subgraph cluster_mia {{ label="Mia · data"; fontcolor="#9fb0ff"; color="#323a68"; style=rounded; d [label="Dataset\\n4.200 file\\npHash + bagi 80/20"]; }}
 subgraph cluster_afif {{ label="Afif · pra-proses"; fontcolor="#9fb0ff"; color="#323a68"; style=rounded;
   g [label="Grayscale\\nY = .299R+.587G+.114B"]; r [label="Resize 256\\nrata-rata 2×2"]; cl [label="CLAHE\\nclip 2,0, petak 8×8"]; ga [label="Gaussian\\nσ = 2"]; }}
 subgraph cluster_ridlo {{ label="Ridlo · segmentasi"; fontcolor="#ff8dbb"; color="#e8407f"; style=rounded;
   o1 [label="Otsu 1\\nt₁ = {seg['toraks']['otsu']['t']}"]; bx [label="Kotak toraks\\n+ garis tengah"]; o2 [label="Otsu 2\\nt₂ = {seg['otsu']['t']}"];
   kp [label="Kupas tepi\\n+ buang udara luar"]; mo [label="Closing\\n+ 2 terbesar"]; fh [label="Isi lubang\\n+ QC"]; }}
 subgraph cluster_arya {{ label="Arya · fitur"; fontcolor="#9fb0ff"; color="#323a68"; style=rounded; fe [label="12 fitur\\nz-score, std, GLCM,\\nkasar, luas, asimetri"]; }}
 subgraph cluster_wuli {{ label="Wuli · model"; fontcolor="#9fb0ff"; color="#323a68"; style=rounded; lr [label="Logistic regression\\ns = b + Σ w·x′\\np = 1/(1+e^(−s))"]; }}
 subgraph cluster_bryan {{ label="Bryan · evaluasi"; fontcolor="#9fb0ff"; color="#323a68"; style=rounded; ev [label="AUC, sens, spes\\ndi data uji"]; }}
 d -> g [label="file PNG"]; g -> r [label="{c.gray.shape[1]}×{c.gray.shape[0]}\\nuint8"]; r -> cl [label="256×256"]; cl -> ga [label="256×256"];
 ga -> o1 [label="citra halus"]; o1 -> bx [label="masker tubuh 0/1"]; bx -> o2 [label="piksel di kotak"]; o2 -> kp [label="masker gelap"];
 kp -> mo [label="kandidat paru"]; mo -> fh [label="2 potongan"]; fh -> fe [label="masker paru\\n{f(nl, 0)} px"]; r -> fe [label="kecerahan asli\\n(bukan CLAHE)", style=dashed];
 fe -> lr [label="vektor 12 angka"]; lr -> ev [label="p = {p_txt}"]; d -> ev [label="label asli (y)", style=dashed];
}}"""
    st.graphviz_chart(dot, width="stretch")

    st.markdown("**Bentuk data di setiap tahap (angka asli rontgen ini)**")
    z = ex.get("z")
    arr = [("File asli", "Mia", c.A["img"], "dibaca dari disk"), ("Grayscale", "Afif", c.gray, "1 angka kecerahan per piksel"),
           ("Persegi (padding hitam)", "Afif", c.sq, "supaya tidak gepeng saat diperkecil"), ("Resize", "Afif", c.rs, "dipakai fitur (kecerahan asli)"),
           ("CLAHE", "Afif", c.cl, "kontras lokal naik, hanya untuk Otsu"), ("Gaussian (citra halus)", "Afif", c.hl, "masukan Otsu"),
           ("Otsu 1: tubuh", "Ridlo", seg["toraks"]["tubuh"], "1 = tubuh, 0 = latar"), ("Kotak toraks", "Ridlo", seg["kotak"], "daerah kerja Otsu 2"),
           ("Otsu 2: gelap", "Ridlo", seg["gelap"], "1 = kandidat udara/paru"), ("Kandidat paru", "Ridlo", seg["tanpa_udara"], "udara luar sudah dibuang"),
           ("Sesudah closing", "Ridlo", seg["tersambung"], "potongan tersambung"), ("2 terbesar", "Ridlo", seg["dua_terbesar"], "1 kanan + 1 kiri"),
           ("Masker paru", "Ridlo", seg["paru"], "cetakan untuk fitur")]
    if z is not None:
        arr.append(("Peta z-score", "Arya", z, "kecerahan relatif toraks (bilangan real)"))
    rows = []
    for nm, who, a, arti in arr:
        a2 = np.asarray(a)
        biner = a2.dtype == bool
        rows.append({"tahap": nm, "pemilik": who, "bentuk": " × ".join(map(str, a2.shape)), "tipe": "biner (bool)" if biner else str(a2.dtype),
                     "min": f(float(a2.min()), 2 if a2.dtype.kind == "f" else 0), "maks": f(float(a2.max()), 2 if a2.dtype.kind == "f" else 0),
                     "nilai berbeda": f(len(np.unique(a2)), 0), "jumlah angka": f(a2.size, 0), "arti": arti})
    if c.P is not None:
        rows += [{"tahap": "12 fitur", "pemilik": "Arya", "bentuk": "12", "tipe": "float64", "min": "", "maks": "", "nilai berbeda": "12", "jumlah angka": "12", "arti": "ringkasan paru"},
                 {"tahap": "skor s", "pemilik": "Wuli", "bentuk": "1", "tipe": "float64", "min": f(c.P["s"]), "maks": "", "nilai berbeda": "1", "jumlah angka": "1", "arti": "b + Σ w·x′"},
                 {"tahap": "peluang p", "pemilik": "Wuli", "bentuk": "1", "tipe": "float64", "min": f(c.P["p"], 4), "maks": "", "nilai berbeda": "1", "jumlah angka": "1", "arti": "sigmoid(s)"},
                 {"tahap": "keputusan ŷ", "pemilik": "Wuli", "bentuk": "1", "tipe": "0/1", "min": c.P["keputusan"], "maks": "", "nilai berbeda": "1", "jumlah angka": "1", "arti": f"p ≥ {f(c.THR)} ?"}]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.markdown("**Berapa banyak angka yang dibawa ke tahap berikutnya?** Pipeline adalah proses *meringkas*: jutaan angka → satu keputusan.")
    labels = ["file", "abu-abu\n256²", "masker\nparu", "12 fitur", "p"]
    vals = [c.A["img"].size, N * N, max(nl, 1), 12, 1]
    fig, (ax,) = _fig(1, 7, 2.4)
    ax.bar(labels, vals, color=[ABU, NBLUE, PINK, GOOD, WARN])
    ax.set_yscale("log")
    for i, v in enumerate(vals):
        ax.text(i, v * 1.3, f(v, 0), ha="center", color=FG, fontsize=8)
    ax.set_ylabel("jumlah angka (skala log)")
    ax.set_ylim(.5, vals[0] * 8)
    _show(fig)
    cols = st.columns(6)
    for col, (im, cap) in zip(cols, [(c.rs, "resize"), (c.cl, "CLAHE"), (c.hl, "halus"), (_rgb(seg["gelap"], True), "Otsu 2"),
                                     (_rgb(seg["tanpa_udara"], True), "kandidat"),
                                     (_warnai(c.rs, [(seg["kanan"], KANAN), (seg["kiri"], KIRI)], .7), "masker paru")]):
        col.image(im, caption=cap, width="stretch")
    _why("Model (logistic regression) tidak bisa membaca gambar mentah 65.536 piksel dengan bermakna. Tugas tahap 1–3 adalah membuang yang tidak penting "
         "(latar, tulang, label huruf) dan meringkas paru menjadi 12 angka yang punya arti medis. Tahap 4 cukup menimbang 12 angka itu.")


# ================================================================ BAB 1 · DATA (MIA)
def bab_data(c) -> None:
    f, pc = c.f, c.pc
    st.subheader("Data: label, gambar kembar (pHash), dan pembagian 80/20")
    _kartu("Satu file PNG + nama foldernya (<i>Tuberculosis</i> → y = 1, <i>Normal</i> → y = 0).",
           "Sidik jari 64 bit (pHash): 32×32 → DCT → 8×8 frekuensi rendah → bit = nilai > median.",
           "Jarak Hamming ≤ 5 bit dengan foto lain → dianggap <b>kembar</b>, dimasukkan satu grup; satu grup selalu di sisi yang sama (latih atau uji).",
           "Kolom <code>label</code>, <code>grup</code>, <code>bagian</code> (latih/uji) di <code>hasil/0_data/pembagian.csv</code>.")
    ph = phash_langkah(c.gray)
    hx = f"{int(pack_bits(ph['bits'])):016x}"
    _step(1, "Perkecil ke 32×32 (detail halus dibuang, bentuk besar tetap)")
    a1, a2, a3 = st.columns(3)
    a1.image(_besar(_rgb(ph["kecil"]), 8), caption="32×32 piksel (diperbesar)", width="stretch")
    with a2:
        fig, (ax,) = _fig(1, 3.2, 3.2)
        _heat(ax, np.log1p(np.abs(ph["dct"])), "magma")
        ax.add_patch(plt.Rectangle((-.5, -.5), C.PHASH_KEEP, C.PHASH_KEEP, fill=False, ec=GOOD, lw=1.5))
        ax.set_title("DCT 32×32: log|koefisien|\nkotak hijau = 8×8 frekuensi terendah")
        _show(fig)
    with a3:
        fig, (ax,) = _fig(1, 3.2, 3.2)
        _heat(ax, ph["bits"].reshape(8, 8).astype(int), "gray", "d", 8, 0, 1)
        ax.set_title(f"64 bit: 1 bila > median ({f(ph['median'], 1)})")
        _show(fig)
    _step(2, "DCT = mengubah gambar menjadi jumlah pola gelombang")
    st.markdown("DCT (Discrete Cosine Transform) menulis ulang 32×32 piksel sebagai jumlah 1.024 pola kosinus. Koefisien kiri-atas = pola paling kasar "
                "(terang/gelap global, paru kiri vs kanan). Hanya 8×8 koefisien kiri-atas yang dipakai, jadi pHash tahan terhadap noise, kompresi JPEG, "
                "dan perubahan kontras kecil, tetapi berubah bila isi foto berbeda.")
    st.code("D(u,v) = a(u)·a(v)·Σₓ Σᵧ f(x,y)·cos[(2x+1)uπ/64]·cos[(2y+1)vπ/64]      x, y, u, v = 0..31", language=None)
    st.markdown("**8×8 koefisien terendah** (pink = di atas median → bit 1):")
    _tabel_matriks(ph["rendah"], "{:.0f}", lambda v: f"background-color: rgba(232,64,127,.45)" if v > ph["median"] else "")
    st.markdown(f"Sidik jari rontgen ini (64 bit → 16 digit heksadesimal): **`{hx}`**")
    db = _csv(str(c.HASIL / "semua_citra.csv")) if (c.HASIL / "semua_citra.csv").exists() else None
    if db is not None and "phash" in db.columns:
        row = db[db["file"] == c.nama]
        if len(row):
            _cek(row["phash"].iloc[0] == hx, f"sama dengan pHash yang dihitung pipeline untuk {c.nama} ({row['phash'].iloc[0]})")
        _step(3, "Bandingkan dengan semua foto lain: jarak Hamming")
        st.markdown("Jarak Hamming = jumlah bit yang berbeda = jumlah angka 1 pada (hash A XOR hash B). Contoh: 1011 XOR 1001 = 0010 → jarak 1.")
        me = int(hx, 16)
        hs = db["phash"].fillna("").astype(str)
        d = np.array([bin(me ^ int(h, 16)).count("1") if h else 99 for h in hs])
        db2 = db.assign(hamming=d)
        db2 = db2[db2["file"] != c.nama].nsmallest(6, "hamming")
        db2["keputusan"] = np.where(db2["hamming"] <= C.HAMMING_MAX, f"≤ {C.HAMMING_MAX} → KEMBAR (satu grup)", "beda foto")
        st.dataframe(db2[["file", "kelas", "sumber", "bagian", "hamming", "keputusan"]], hide_index=True, width="stretch")
        cols = st.columns(4)
        cols[0].image(c.rs, caption=f"rontgen ini ({c.nama})", width="stretch")
        for col, rw in zip(cols[1:], db2.head(3).itertuples()):
            p = c.ROOT / str(rw.path)
            if p.exists():
                im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE)
                col.image(cv2.resize(im, (256, 256)), caption=f"{rw.file} · Hamming {rw.hamming}", width="stretch")
        fig, (ax,) = _fig(1, 7, 2.2)
        ax.hist(d[d < 99], bins=np.arange(0, 65), color=NBLUE)
        ax.axvline(C.HAMMING_MAX + .5, color=PINK, ls="--", lw=1.2, label=f"batas kembar ≤ {C.HAMMING_MAX}")
        ax.set_xlabel("jarak Hamming rontgen ini ke setiap foto di dataset")
        ax.set_ylabel("jumlah foto")
        _leg(ax)
        _show(fig)
        _why("Kalau foto kembar (pasien sama, foto ulang) ada di latih DAN uji, model cukup 'hafal' fotonya dan nilai uji terlihat bagus padahal palsu (kebocoran data). "
             "Karena itu kembar dikelompokkan dan satu grup tidak boleh terbelah.")
    _step(4, "Kelas timpang dan pembagian 80/20")
    d0 = c.R["tahap0"]
    sp = pd.DataFrame(d0["split"]).pivot(index="bagian", columns="kelas", values="n").fillna(0).astype(int)
    k1, k2 = st.columns([1, 1.3])
    k1.dataframe(sp, width="stretch")
    k1.markdown(f"Model bodoh yang **selalu menjawab Normal** sudah akurat **{pc(d0['baseline_selalu_normal'])}**, padahal tidak menangkap satu TB pun. "
                "Karena itu evaluasi memakai sensitivitas, spesifisitas, dan AUC, dan model dilatih dengan <code>class_weight='balanced'</code>.", unsafe_allow_html=True)
    with k2:
        fig, (ax,) = _fig(1, 4.5, 2.4)
        x = np.arange(len(sp.index))
        ax.bar(x - .2, sp.get("TB", 0), .4, color=PINK, label="TB")
        ax.bar(x + .2, sp.get("Normal", 0), .4, color=NBLUE, label="Normal")
        ax.set_xticks(x, sp.index)
        _leg(ax)
        ax.set_title("bertingkat: proporsi TB sama di latih dan uji")
        _show(fig)
    if c.bagian:
        st.info(f"Rontgen ini ada di bagian **{c.bagian}**.")


# ================================================================ BAB 2 · SINYAL
def bab_sinyal(c) -> None:
    f, seg = c.f, c.seg
    X, Y = c.X, c.Y
    st.subheader("Citra adalah sinyal 2 dimensi")
    _kartu("Matriks 256×256 angka 0–255. Piksel (x, y) = nilai fungsi f(x, y).",
           "Profil garis (sinyal 1D), histogram (sebaran nilai), spektrum frekuensi (FFT), konvolusi.",
           "Tidak ada keputusan di bab ini: bab ini cara <b>melihat</b> data supaya keputusan di Otsu dan fitur masuk akal.",
           "Pemahaman: paru = lembah sinyal (gelap), tulang/jantung = bukit (terang), noise = riak cepat (frekuensi tinggi).")
    _step(1, f"Ambil satu baris piksel (y = {Y}) → sinyal 1D")
    x0, x1, y0, y1 = seg["toraks"]["kotak"]
    t2 = seg["otsu"]["t"]
    fig, (ax,) = _fig(1, 9, 3)
    xs = np.arange(N)
    pr = seg["paru"][Y]
    for xi in np.where(pr)[0]:
        ax.axvspan(xi - .5, xi + .5, color=GOOD, alpha=.12, lw=0)
    ax.plot(xs, c.rs[Y], color="#9aa5c8", lw=1, label="resize (dipakai fitur)")
    ax.plot(xs, c.cl[Y], color=PINK, lw=.9, alpha=.8, label="CLAHE")
    ax.plot(xs, c.hl[Y], color="#ffffff", lw=1.6, label="halus (masukan Otsu)")
    ax.axhline(t2, color=WARN, ls="--", lw=1.2, label=f"t₂ Otsu = {t2}")
    ax.axvline(x0, color="#ffd23c", lw=1)
    ax.axvline(x1, color="#ffd23c", lw=1)
    ax.axvline(seg["toraks"]["garis_tengah"], color="#5ae68c", lw=1)
    ax.axvline(X, color="#ff4d6d", lw=1, ls=":")
    ax.set_xlabel("x (kolom)")
    ax.set_ylabel("nilai piksel")
    ax.set_xlim(0, N - 1)
    _leg(ax, "upper right")
    _show(fig)
    st.markdown(f"Hijau muda = piksel yang akhirnya masuk masker paru. Garis kuning = kotak toraks, hijau = garis tengah, titik merah = x = {X}. "
                f"**Lihat keputusan Otsu sebagai sinyal:** di dalam kotak, setiap titik garis putih yang berada **di bawah** garis jingga (≤ {t2}) menjadi 'gelap'. "
                f"Dua lembah lebar di kiri dan kanan garis tengah = dua paru. Bukit di tengah = tulang belakang + jantung.")
    a1, a2 = st.columns(2)
    with a1:
        fig, (ax,) = _fig(1, 4.6, 2.6)
        ax.plot(np.arange(N), c.hl[:, X], color="#ffffff", lw=1.3, label=f"kolom x = {X} (halus)")
        ax.axhline(t2, color=WARN, ls="--", lw=1)
        ax.axvline(Y, color="#ff4d6d", lw=1, ls=":")
        ax.set_xlabel("y (baris, atas → bawah)")
        _leg(ax)
        _show(fig)
    a2.image(_garis_bantu(c), caption="baris (pink) & kolom (biru) yang diplot", width="stretch")
    _step(2, "Histogram = sebaran nilai sinyal (dasar Otsu)")
    fig, (ax,) = _fig(1, 9, 2.4)
    ax.hist(c.rs.ravel(), bins=128, alpha=.55, color="#9aa5c8", label="resize")
    ax.hist(c.hl.ravel(), bins=128, alpha=.55, color=PINK, label="halus")
    ax.set_xlabel("nilai piksel")
    ax.set_ylabel("jumlah piksel")
    _leg(ax)
    _show(fig)
    st.markdown("Histogram membuang informasi **posisi** dan hanya menyimpan **berapa banyak** piksel di tiap nilai. Otsu hanya melihat histogram ini. "
                "Puncak di kiri = latar hitam + paru, puncak kanan = jaringan lunak & tulang. Otsu mencari lembah pemisah di antaranya (bab 4).")
    _step(3, "Spektrum frekuensi (FFT): Gaussian = filter lolos-rendah")
    st.markdown("Transformasi Fourier menulis citra sebagai jumlah gelombang. Pusat spektrum = frekuensi rendah (perubahan lambat: bentuk paru), "
                "pinggir = frekuensi tinggi (perubahan cepat: tepi tajam, noise). Gaussian meredam pinggir, sehingga bintik kecil hilang tetapi bentuk paru tetap.")
    def spek(a):
        F = np.fft.fftshift(np.fft.fft2(a.astype(np.float64) - a.mean()))
        return np.abs(F) ** 2
    Pc, Ph = spek(c.cl), spek(c.hl)
    fig, axs = _fig(2, 7, 3.2)
    vmax = np.log1p(Pc).max()
    _heat(axs[0], np.log1p(Pc), "magma", vmin=0, vmax=vmax)
    axs[0].set_title("spektrum CLAHE (sebelum Gaussian)")
    _heat(axs[1], np.log1p(Ph), "magma", vmin=0, vmax=vmax)
    axs[1].set_title("spektrum sesudah Gaussian σ = 2")
    _show(fig)
    yy, xx = np.indices((N, N))
    rr = np.hypot(yy - N // 2, xx - N // 2).astype(int)
    cnt = np.bincount(rr.ravel())
    rc = (np.bincount(rr.ravel(), Pc.ravel()) / cnt)[:N // 2]
    rh = (np.bincount(rr.ravel(), Ph.ravel()) / cnt)[:N // 2]
    fr = np.arange(N // 2) / N
    teori = np.exp(-4 * np.pi ** 2 * C.SMOOTH_SIGMA ** 2 * fr ** 2)
    fig, axs = _fig(2, 9, 2.8)
    axs[0].semilogy(fr, rc, color=PINK, label="CLAHE")
    axs[0].semilogy(fr, rh, color="#ffffff", label="halus")
    axs[0].set_xlabel("frekuensi (siklus/piksel)")
    axs[0].set_ylabel("daya rata-rata")
    _leg(axs[0])
    axs[1].semilogy(fr[1:], (rh / rc)[1:], color=GOOD, lw=2, label="terukur: daya halus / daya CLAHE")
    axs[1].semilogy(fr[1:], teori[1:], color=WARN, ls="--", label="teori |H(f)|² = e^(−4π²σ²f²)")
    axs[1].set_ylim(1e-8, 2)
    axs[1].set_xlabel("frekuensi (siklus/piksel)")
    _leg(axs[1])
    _show(fig)
    k = np.searchsorted(-teori, -.5)
    st.markdown(f"Di frekuensi rendah kurva hijau (diukur dari citra ini) menempel kurva jingga (rumus): Gaussian σ = {C.SMOOTH_SIGMA} melewatkan frekuensi rendah dan meredam "
                f"frekuensi tinggi. Daya tinggal separuh pada f ≈ {f(fr[min(k, len(fr) - 1)], 3)} siklus/piksel (≈ gelombang {f(1 / max(fr[min(k, len(fr) - 1)], 1e-9), 0)} px). "
                "Di frekuensi tinggi kurva hijau berhenti turun dan mendatar karena hasil Gaussian dibulatkan ke bilangan bulat 0–255: pembulatan menambah noise kecil di semua frekuensi, dan noise itu lebih besar dari sisa sinyal yang sudah diredam.")
    _step(4, f"Konvolusi = jendela berbobot yang digeser (contoh 1D di baris y = {Y})")
    kk = kernel_gauss()
    r = (len(kk) - 1) // 2
    pad = np.pad(c.cl[Y].astype(np.float64), r, mode="reflect")
    win = pad[X:X + 2 * r + 1]
    tab = pd.DataFrame({"geser dx": np.arange(-r, r + 1), "bobot G(dx)": kk.round(5), f"piksel CLAHE (x = {X}+dx)": win.astype(int),
                        "bobot × piksel": (kk * win).round(3)})
    b1, b2 = st.columns([1, 1.2])
    b1.dataframe(tab, hide_index=True, width="stretch", height=420)
    with b2:
        fig, (ax,) = _fig(1, 5, 2.4)
        ax.bar(np.arange(-r, r + 1), kk, color=BLUE)
        ax.set_title(f"kernel Gauss 1D σ = {C.SMOOTH_SIGMA}: G(x) = e^(−x²/2σ²) / Σ")
        _show(fig)
        sm1 = np.convolve(pad, kk[::-1], mode="valid")
        st.code(f"jumlah bobot = {f(kk.sum(), 4)}  (dinormalisasi supaya kecerahan rata-rata tidak berubah)\n"
                f"hasil 1D di x = {X}: Σ bobot × piksel = {f(float((kk * win).sum()), 3)}\n"
                f"Gaussian 2D = 1D mendatar lalu 1D tegak (kernel 'separable'):\n"
                f"  13 + 13 = 26 perkalian per piksel, bukan 13 × 13 = 169\n"
                f"hasil 2D di ({X}, {Y}) = {f(c.H.gauss_titik(c.cl, X, Y), 3)} → {round(c.H.gauss_titik(c.cl, X, Y))}"
                f"   (OpenCV: {c.hl[Y, X]})", language=None)
        fig, (ax,) = _fig(1, 5, 2.2)
        lo, hi = max(0, X - 40), min(N, X + 40)
        ax.plot(np.arange(lo, hi), c.cl[Y, lo:hi], color=PINK, label="sebelum (CLAHE)")
        ax.plot(np.arange(lo, hi), sm1[lo:hi], color="#ffffff", label="sesudah 1D mendatar")
        ax.axvline(X, color="#ff4d6d", ls=":")
        _leg(ax)
        _show(fig)


def _garis_bantu(c) -> np.ndarray:
    im = _rgb(c.hl)
    im[c.Y, :] = (232, 64, 127)
    im[:, c.X] = (61, 90, 254)
    return c.H.kotak(im, c.seg)


# ================================================================ BAB 3 · CLAHE & GAUSSIAN
def bab_praproses(c) -> None:
    f, seg = c.f, c.seg
    X, Y = c.X, c.Y
    st.subheader("CLAHE dan Gaussian, dihitung sampai angka terakhir")
    T = N // C.CLAHE_TILE[0]
    ty, tx = min(Y // T, 7), min(X // T, 7)
    tile = c.rs[ty * T:(ty + 1) * T, tx * T:(tx + 1) * T]
    m = clahe_satu_petak(tile)
    v = int(c.rs[Y, X])
    _kartu(f"Citra resize 256×256, dibagi 8×8 = 64 petak @ {T}×{T} = {T * T} piksel. Titik ({X}, {Y}) ada di petak baris {ty + 1}, kolom {tx + 1}.",
           "Per petak: histogram → potong di batas clip → bagi rata kelebihan → CDF → tabel pengganti (LUT). Lalu campur LUT 4 petak terdekat.",
           f"Setiap nilai v diganti LUT[v]. Batas clip = {C.CLAHE_CLIP} × {T * T}/256 = {m['batas']} piksel per level.",
           "Citra CLAHE (kontras lokal naik) → Gaussian σ = 2 → citra halus untuk Otsu.")
    _step(1, "Histogram petak, dipotong di batas clip")
    sisa = m["kelebihan"] % 256
    st.markdown(f"Petak ini punya {T * T} piksel. Kalau sebaran rata, setiap level 0–255 berisi {T * T}/256 = {T * T / 256:g} piksel. "
                f"CLAHE mengizinkan paling banyak {C.CLAHE_CLIP} kali itu = **{m['batas']}** piksel per level. "
                f"Kelebihan di atas batas = **{m['kelebihan']}** piksel, dibagi rata ke 256 level: masing-masing +{m['kelebihan'] // 256}"
                + (f", sisa {sisa} dibagikan 1-1 ke level yang berjarak sama." if sisa else "."))
    fig, axs = _fig(2, 9, 2.6)
    axs[0].bar(range(256), m["hist"], color="#9aa5c8", width=1)
    axs[0].axhline(m["batas"], color=PINK, ls="--", label=f"batas clip {m['batas']}")
    axs[0].axvline(v, color="#ff4d6d", ls=":", label=f"v = {v}")
    axs[0].set_title("① histogram asli petak")
    _leg(axs[0])
    axs[1].bar(range(256), m["hist_clip"], color=PINK, width=1)
    axs[1].axvline(v, color="#ff4d6d", ls=":")
    axs[1].set_title("② sesudah dipotong + kelebihan dibagi rata")
    _show(fig)
    _step(2, "CDF → LUT: nilai lama v menjadi nilai baru")
    fig, axs = _fig(2, 9, 2.8)
    axs[0].plot(np.cumsum(m["hist"]), color="#9aa5c8", label="CDF tanpa clip (HE biasa)")
    axs[0].plot(m["cdf"], color=PINK, lw=2, label="CDF sesudah clip")
    axs[0].axvline(v, color="#ff4d6d", ls=":")
    axs[0].set_title("③ jumlah kumulatif (CDF)")
    axs[0].set_xlabel("v")
    _leg(axs[0])
    he = np.round(np.cumsum(m["hist"]) * 255 / (T * T))
    axs[1].plot(np.arange(256), np.arange(256), color=ABU, ls="--", label="tanpa perubahan")
    axs[1].plot(he, color="#9aa5c8", label="HE biasa (curam = noise menyala)")
    axs[1].plot(m["lut"], color=PINK, lw=2, label="LUT CLAHE")
    axs[1].scatter([v], [m["lut"][v]], color="#ffffff", zorder=3)
    axs[1].set_title(f"④ LUT: v = {v} → {m['lut'][v]}")
    axs[1].set_xlabel("nilai lama")
    axs[1].set_ylabel("nilai baru")
    _leg(axs[1])
    _show(fig)
    st.code(f"LUT[v] = round(CDF[v] × 255 / {T * T})\nLUT[{v}] = round({int(m['cdf'][v])} × 255 / {T * T}) = round({f(m['cdf'][v] * 255 / (T * T), 2)}) = {m['lut'][v]}", language=None)
    _why("Kemiringan LUT = penguatan kontras. Histogram ekualisasi biasa (abu-abu) bisa sangat curam di daerah rata sehingga noise ikut diperkuat. "
         "Batas clip membatasi kemiringan maksimum, jadi kontras naik tetapi noise tidak menyala.")
    a1, a2, a3 = st.columns(3)
    grid = _besar(_rgb(c.rs), 2)
    for i in range(1, 8):
        grid[i * T * 2, :] = (90, 100, 160)
        grid[:, i * T * 2] = (90, 100, 160)
    cv2.rectangle(grid, (tx * T * 2, ty * T * 2), ((tx + 1) * T * 2 - 1, (ty + 1) * T * 2 - 1), (232, 64, 127), 2)
    a1.image(grid, caption="64 petak; pink = petak titik ini", width="stretch")
    a2.image(_besar(_rgb(tile), 8), caption="petak sebelum (resize)", width="stretch")
    a3.image(_besar(_rgb(m["lut"][tile]), 8), caption="petak sesudah LUT petak itu sendiri", width="stretch")
    _step(3, "Interpolasi bilinear 4 petak (supaya tidak kotak-kotak)")
    cc = c.H.clahe_titik(c.rs, X, Y)
    wts = [(1 - cc["xa"]) * (1 - cc["ya"]), cc["xa"] * (1 - cc["ya"]), (1 - cc["xa"]) * cc["ya"], cc["xa"] * cc["ya"]]
    im = _besar(_rgb(c.rs), 2)
    for i in range(1, 8):
        im[i * T * 2, :] = (90, 100, 160)
        im[:, i * T * 2] = (90, 100, 160)
    for (py, px), wgt in zip(cc["petak"], wts):
        ctr = (int((px * T + T / 2) * 2), int((py * T + T / 2) * 2))
        cv2.circle(im, ctr, 4 + int(10 * wgt), (63, 211, 163), -1)
        cv2.line(im, ctr, (X * 2, Y * 2), (63, 211, 163), 1)
    cv2.circle(im, (X * 2, Y * 2), 4, (255, 77, 109), -1)
    b1, b2 = st.columns([1, 1.3])
    b1.image(im, caption="hijau = pusat 4 petak terdekat (besar = bobot besar), merah = titik", width="stretch")
    b2.dataframe(pd.DataFrame({"petak (baris, kolom)": [f"({a + 1}, {b + 1})" for a, b in cc["petak"]], "LUT petak itu [v]": cc["l"],
                               "bobot": [round(w_, 4) for w_ in wts], "bobot × LUT": [round(w_ * l_, 3) for w_, l_ in zip(wts, cc["l"])]}), hide_index=True, width="stretch")
    b2.code(f"a = {f(cc['xa'])} (posisi mendatar di antara pusat petak), b = {f(cc['ya'])} (tegak)\n"
            f"hasil = Σ bobot × LUT = {f(cc['val'], 3)} → {round(cc['val'])}     OpenCV: {c.cl[Y, X]}", language=None)
    _step(4, "Gaussian 2D di titik ini: 13×13 bobot × 13×13 piksel")
    kk = kernel_gauss()
    r = (len(kk) - 1) // 2
    K2 = np.outer(kk, kk)
    pad = np.pad(c.cl.astype(np.float64), r, mode="reflect")
    W = pad[Y:Y + 2 * r + 1, X:X + 2 * r + 1]
    fig, axs = _fig(3, 11, 3.9)
    _heat(axs[0], K2 * 1000, "viridis", ".1f", 4.2)
    axs[0].set_title("bobot G(dx)·G(dy) × 1000")
    _heat(axs[1], W, "gray", ".0f", 4.2, 0, 255)
    axs[1].set_title(f"piksel CLAHE di sekitar ({X}, {Y})")
    _heat(axs[2], K2 * W, "magma", ".1f", 4.2)
    axs[2].set_title(f"bobot × piksel, jumlah = {f(float((K2 * W).sum()), 2)}")
    _show(fig)
    st.markdown(f"Hasil = **{f(float((K2 * W).sum()), 3)} → {round(float((K2 * W).sum()))}** (OpenCV: {c.hl[Y, X]}; beda ≤ 1 karena OpenCV memakai aritmetika fixed-point). "
                f"Bobot tengah {f(K2[r, r] * 100, 2)}%, pojok {f(K2[0, 0] * 100, 5)}%: piksel jauh hampir tidak berpengaruh.")
    _step(5, "Bukti: tanpa Gaussian, Otsu memecah paru menjadi banyak bintik")
    kotak = seg["kotak"]
    t_tanpa = otsu(c.cl[kotak])["t"]
    g_tanpa = (c.cl <= t_tanpa) & kotak
    n_tanpa = _label(g_tanpa)[1]
    d1, d2 = st.columns(2)
    d1.image(c.H.kotak(_rgb(g_tanpa, True), seg, False), caption=f"Otsu 2 pada CLAHE (tanpa Gaussian): t = {t_tanpa}, {n_tanpa} potongan", width="stretch")
    d2.image(c.H.kotak(_rgb(seg["gelap"], True), seg, False), caption=f"Otsu 2 pada citra halus (dipakai): t = {seg['otsu']['t']}, {seg['n_komponen']['gelap']} potongan", width="stretch")
    _kode([clahe_satu_petak, kernel_gauss])


# ================================================================ BAB 4 · OTSU
def bab_otsu(c) -> None:
    f, pc, seg = c.f, c.pc, c.seg
    X, Y = c.X, c.Y
    st.subheader("Otsu dari nol: apa yang dihitung, bagaimana, dan keputusan apa yang diambil")
    mode = st.radio("Otsu yang dibedah", ["Otsu 2 · di dalam kotak toraks (memisahkan paru)", "Otsu 1 · seluruh citra (memisahkan tubuh dari latar)"],
                    horizontal=True, key="bl_otsu_mode")
    dua = mode.startswith("Otsu 2")
    area = seg["kotak"] if dua else np.ones((N, N), bool)
    vals = c.hl[area]
    o = otsu(vals)
    o_pipa = seg["otsu"] if dua else seg["toraks"]["otsu"]
    q = _otsu_lengkap(o)
    t = o["t"]
    n = int(q["n"])
    _kartu(f"{'Hanya piksel di dalam kotak toraks' if dua else 'Semua piksel'} citra halus: <b>{f(n, 0)}</b> angka bulat 0–255. "
           "Posisi piksel <b>tidak</b> dipakai, hanya nilainya (histogram).",
           "Untuk setiap batas t = 0…255: proporsi (w₀, w₁) dan rata-rata (μ₀, μ₁) kelompok gelap (≤ t) dan terang (> t), lalu σ²_B(t) = w₀·w₁·(μ₀ − μ₁)².",
           f"t* = argmax σ²_B(t) = <b>{t}</b>. Lalu setiap piksel: nilai ≤ {t} → {'1 (gelap, kandidat paru)' if dua else '0 (latar)'}; "
           f"nilai > {t} → {'0' if dua else '1 (tubuh)'}.",
           f"Satu angka t* dan masker biner 256×256. {'Masker gelap → kupas tepi (bab 6).' if dua else 'Masker tubuh → kotak toraks (bab 5).'}")
    _cek(t == o_pipa["t"], f"t* hitungan ulang = {t}, t* yang dipakai pipeline = {o_pipa['t']}")
    st.markdown(f"""
**Ringkasan 30 detik**
- **Pertanyaan yang dijawab Otsu:** "angka batas t berapa yang paling bagus membelah piksel menjadi kelompok gelap dan terang?"
- **Yang dicoba:** semua t = 0, 1, 2, …, 255 (256 kemungkinan). Tidak ada tebakan, tidak ada latihan.
- **Nilai untuk setiap t:** σ²_B(t) = w₀·w₁·(μ₀ − μ₁)². Isinya: berapa banyak piksel di tiap kelompok (w) dikali kuadrat jarak rata-rata kedua kelompok (μ).
- **Hasil terbaik:** t dengan σ²_B terbesar. Di rontgen ini **t* = {t}**: kelompok gelap {pc(q['w0'][t])} piksel, rata-rata {f(q['mu0'][t], 1)};
  kelompok terang rata-rata {f(q['mu1'][t], 1)}.
- **Parameter Otsu yang disetel manusia: TIDAK ADA.** Kriterianya tetap (σ²_B maksimum). Yang ditentukan programmer hanya:
  (1) **piksel mana yang masuk** histogram (seluruh citra untuk Otsu 1, kotak toraks untuk Otsu 2), dan
  (2) **pra-proses sebelumnya** (CLAHE clip {C.CLAHE_CLIP}, Gaussian σ = {C.SMOOTH_SIGMA}), yang mengubah bentuk histogram.
""")
    with st.expander("📖 Kamus simbol: σ², B, W, w, μ — apa artinya dan dari mana angkanya", expanded=True):
        st.markdown(f"""
| Simbol | Dibaca | Arti | Dari mana angkanya (rontgen ini, t = {t}) |
|---|---|---|---|
| n(i) | jumlah piksel bernilai i | tinggi batang histogram di nilai i | dihitung langsung: hitung berapa piksel bernilai 0, 1, …, 255 |
| N | jumlah semua piksel | | {f(n, 0)} |
| **w₀** | bobot kelas 0 | **proporsi** piksel gelap (≤ t) dari semua piksel, 0–1 | n₀ / N = {f(int(q['hist'][:t + 1].sum()), 0)} / {f(n, 0)} = {f(q['w0'][t], 4)} |
| **w₁** | bobot kelas 1 | proporsi piksel terang (> t) | 1 − w₀ = {f(q['w1'][t], 4)} |
| **μ₀** | "mu nol" | **rata-rata nilai** piksel gelap | jumlahkan nilai semua piksel gelap, bagi banyaknya: Σ i·n(i) / n₀ = {f(q['mu0'][t], 2)} |
| **μ₁** | "mu satu" | rata-rata nilai piksel terang | Σ i·n(i) / n₁ untuk i > t = {f(q['mu1'][t], 2)} |
| μ_T | rata-rata total | rata-rata semua piksel | {f(q['muT'], 2)} = w₀·μ₀ + w₁·μ₁ |
| σ | sigma | **simpangan baku** (standar deviasi): rata-rata jarak piksel dari rata-ratanya, satuan sama dengan piksel | |
| **σ²** | sigma kuadrat | **varians** = simpangan baku DIKUADRATKAN. Jadi σ²_B **bukan** standar deviasi, tetapi varians | |
| **B** | *between* | **antar** kelas: seberapa jauh kedua kelompok satu sama lain | σ²_B = {f(q['sb2'][t], 1)} (σ_B = √ = {f(np.sqrt(q['sb2'][t]), 2)}) |
| **W** | *within* | **di dalam** kelas: seberapa beragam piksel di dalam masing-masing kelompok | σ²_W = {f(q['sw2'][t], 1)} |
| T | *total* | varians semua piksel, tidak bergantung t | σ²_T = {f(q['sT2'], 1)} = σ²_B + σ²_W |

Satuan: w tanpa satuan (proporsi), μ dalam "level kecerahan 0–255", σ² dalam "level²".
""")


    _step(1, "Data masuk: piksel mana yang dihitung")
    a1, a2 = st.columns([1, 1.25])
    im = _rgb(c.hl).astype(np.float64)
    im[~area] *= .25
    c.H.klik(a1, c.H.titik(c.H.kotak(im.astype(np.uint8), c.seg, False) if dua else im.astype(np.uint8), X, Y),
             caption=f"terang = ikut dihitung ({f(n, 0)} piksel); redup = diabaikan", width="stretch")
    with a2:
        st.markdown(f"- jumlah piksel N = **{f(n, 0)}**\n- min / maks = {int(vals.min())} / {int(vals.max())}\n"
                    f"- rata-rata total μ_T = Σ i·p(i) = **{f(q['muT'], 2)}**\n- varians total σ²_T = Σ (i − μ_T)²·p(i) = **{f(q['sT2'], 2)}**")
        _why("Otsu 1 di seluruh citra: latar hitam di luar tubuh sangat banyak, jadi t₁ memisahkan tubuh vs latar. "
             "Otsu 2 hanya di kotak toraks: latar sudah sebagian besar terbuang, jadi t₂ memisahkan paru (berisi udara, gelap) vs jaringan/tulang (terang).")
    _step(2, "Hitung histogram n(i) dan peluang p(i) = n(i) / N")
    fig, (ax,) = _fig(1, 9, 2.5)
    ax.bar(range(256), q["hist"], color=[NBLUE if i <= t else ABU for i in range(256)], width=1)
    ax.axvline(t, color=PINK, lw=1.5, label=f"t* = {t}")
    ax.axvline(q["mu0"][t], color=NBLUE, ls=":", lw=1.3, label=f"μ₀ = {f(q['mu0'][t], 1)}")
    ax.axvline(q["mu1"][t], color="#c9cff0", ls=":", lw=1.3, label=f"μ₁ = {f(q['mu1'][t], 1)}")
    ax.set_xlabel("nilai piksel i")
    ax.set_ylabel("n(i) = jumlah piksel")
    _leg(ax)
    _show(fig)
    lo, hi = max(0, t - 5), min(255, t + 5)
    cum = np.cumsum(q["hist"])
    st.markdown(f"Potongan tabel histogram di sekitar t* (tabel lengkap 256 baris ada di expander di bawah):")
    st.dataframe(pd.DataFrame({"i": np.arange(lo, hi + 1), "n(i)": q["hist"][lo:hi + 1].astype(int), "p(i) = n(i)/N": q["p"][lo:hi + 1].round(5),
                               "Σ n(≤ i)": cum[lo:hi + 1].astype(int), "kelas bila t = t*": ["0 (gelap)" if i <= t else "1 (terang)" for i in range(lo, hi + 1)]}),
                 hide_index=True, width="stretch")
    _step(3, "Untuk SETIAP t: bobot w dan rata-rata μ kedua kelompok")
    st.code("w₀(t) = Σ_{i=0..t} p(i)            w₁(t) = 1 − w₀(t)\n"
            "μ₀(t) = Σ_{i=0..t} i·p(i) / w₀(t)    μ₁(t) = Σ_{i=t+1..255} i·p(i) / w₁(t)", language=None)
    v = q["valid"]
    tt = np.arange(256)
    fig, axs = _fig(2, 9, 2.6)
    axs[0].plot(tt[v], q["w0"][v], color=NBLUE, lw=2, label="w₀ (proporsi gelap)")
    axs[0].plot(tt[v], q["w1"][v], color="#c9cff0", lw=2, label="w₁ (proporsi terang)")
    axs[0].axvline(t, color=PINK, lw=1)
    axs[0].set_xlabel("t")
    _leg(axs[0])
    axs[1].plot(tt[v], q["mu0"][v], color=NBLUE, lw=2, label="μ₀ (rata-rata gelap)")
    axs[1].plot(tt[v], q["mu1"][v], color="#c9cff0", lw=2, label="μ₁ (rata-rata terang)")
    axs[1].axhline(q["muT"], color=ABU, ls="--", lw=1, label="μ_T")
    axs[1].axvline(t, color=PINK, lw=1)
    axs[1].set_xlabel("t")
    _leg(axs[1])
    _show(fig)
    _step(4, "Ukur seberapa terpisah: σ²_B(t) (antar kelas) dan σ²_W(t) (di dalam kelas)")
    st.code("σ²_B(t) = w₀·w₁·(μ₀ − μ₁)²        → besar bila kedua kelompok BANYAK dan rata-ratanya JAUH\n"
            "σ²_W(t) = w₀·σ₀² + w₁·σ₁²         → kecil bila setiap kelompok SERAGAM\n"
            "σ²_B(t) + σ²_W(t) = σ²_T (konstan) → memaksimalkan σ²_B = meminimalkan σ²_W", language=None)
    fig, (ax,) = _fig(1, 9, 2.8)
    ax.plot(tt[v], q["sb2"][v], color=UNGU, lw=2, label="σ²_B(t) antar kelas")
    ax.plot(tt[v], q["sw2"][v], color=WARN, lw=2, label="σ²_W(t) di dalam kelas")
    ax.plot(tt[v], (q["sb2"] + q["sw2"])[v], color=ABU, ls="--", lw=1, label="jumlah = σ²_T")
    ax.axvline(t, color=PINK, lw=1.3)
    ax.scatter([t], [q["sb2"][t]], color=PINK, zorder=3)
    ax.annotate(f"maks di t* = {t}", (t, q["sb2"][t]), xytext=(8, 8), textcoords="offset points", color=FG, fontsize=8)
    ax.set_xlabel("t")
    _leg(ax)
    _show(fig)
    _step("4b", "Arti σ²_B dengan gambar: ganti setiap piksel dengan rata-rata kelompoknya")
    dua_nilai = np.where(c.hl <= t, q["mu0"][t], q["mu1"][t])
    sisa = c.hl.astype(np.float64) - dua_nilai
    vb = float(((dua_nilai[area] - q["muT"]) ** 2).mean())
    vw = float((sisa[area] ** 2).mean())
    g1, g2, g3 = st.columns(3)
    im0 = _rgb(c.hl).astype(np.float64)
    im0[~area] *= .25
    g1.image(im0.astype(np.uint8), caption=f"ASLI: {len(np.unique(vals))} nilai berbeda, varians σ²_T = {f(q['sT2'], 0)}", width="stretch")
    im1 = _rgb(np.clip(dua_nilai, 0, 255)).astype(np.float64)
    im1[~area] *= .25
    g2.image(im1.astype(np.uint8), caption=f"Setiap piksel → μ₀ = {f(q['mu0'][t], 1)} atau μ₁ = {f(q['mu1'][t], 1)}: varians = σ²_B = {f(vb, 0)}", width="stretch")
    im2 = _rgb(np.clip(128 + 2 * sisa, 0, 255)).astype(np.float64)
    im2[~area] *= .25
    g3.image(im2.astype(np.uint8), caption=f"Sisa (asli − rata-rata kelompok): varians = σ²_W = {f(vw, 0)}", width="stretch")
    st.markdown(f"""
- **Gambar tengah** adalah citra yang hanya punya 2 nilai: setiap piksel gelap diganti μ₀, setiap piksel terang diganti μ₁.
  Varians gambar ini = **σ²_B** (varians *antar* kelas). Cara hitungnya:
  σ²_B = w₀·(μ₀ − μ_T)² + w₁·(μ₁ − μ_T)² = {f(q['w0'][t], 3)}·({f(q['mu0'][t], 1)} − {f(q['muT'], 1)})² + {f(q['w1'][t], 3)}·({f(q['mu1'][t], 1)} − {f(q['muT'], 1)})² = **{f(vb, 1)}**.
  Rumus pendek w₀·w₁·(μ₀ − μ₁)² memberi angka yang sama ({f(q['sb2'][t], 1)}); itu hasil penyederhanaan aljabar.
- **Gambar kanan** adalah yang **hilang** saat citra diringkas menjadi 2 nilai: keragaman di dalam masing-masing kelompok = **σ²_W**.
- Keduanya selalu berjumlah varians total: {f(vb, 1)} + {f(vw, 1)} = {f(vb + vw, 1)} = σ²_T.

**Kenapa dipilih σ²_B yang TERBESAR?** σ²_T tetap (tidak bergantung t). Jadi σ²_B terbesar = σ²_W **terkecil**, artinya:
1. kedua kelompok **sejauh mungkin** satu sama lain (μ₀ jauh dari μ₁), dan
2. setiap kelompok **seseragam mungkin** di dalamnya (piksel gelap mirip-mirip, piksel terang mirip-mirip).

Itu definisi "pemisahan paling bersih". Ringkasan 2 nilai (gambar tengah) menyimpan sebanyak mungkin informasi citra asli. η = σ²_B / σ²_T = {pc(q['sb2'][t] / q['sT2'])}
artinya {pc(q['sb2'][t] / q['sT2'])} keragaman kecerahan tertangkap hanya oleh "gelap vs terang".
""")
    _step(5, "Tabel keputusan: bandingkan beberapa calon t")
    calon = sorted({int(np.clip(t + d, 0, 254)) for d in (-60, -30, -15, -5, -1, 0, 1, 5, 15, 30, 60)})
    calon = [k for k in calon if v[k]]
    tb = pd.DataFrame({"t": calon, "w₀": [q["w0"][k] for k in calon], "w₁": [q["w1"][k] for k in calon],
                       "μ₀": [q["mu0"][k] for k in calon], "μ₁": [q["mu1"][k] for k in calon],
                       "(μ₀−μ₁)²": [(q["mu0"][k] - q["mu1"][k]) ** 2 for k in calon], "σ²_B": [q["sb2"][k] for k in calon],
                       "σ²_W": [q["sw2"][k] for k in calon]})
    tb["keputusan"] = np.where(tb["t"] == t, "★ TERBESAR → dipilih", "")
    st.dataframe(tb.style.format({k: "{:.4f}" for k in ("w₀", "w₁")} | {k: "{:.2f}" for k in ("μ₀", "μ₁", "(μ₀−μ₁)²", "σ²_B", "σ²_W")})
                 .apply(lambda r_: ["background-color: rgba(232,64,127,.30)" if r_["t"] == t else "" for _ in r_], axis=1), hide_index=True, width="stretch")
    st.markdown("Perhatikan trade-off: t kecil → μ₀ dan μ₁ berjauhan tetapi w₀ kecil sekali; t besar → w seimbang tetapi rata-rata berdekatan. "
                "σ²_B mencari titik seimbang terbaik.")
    _step(6, f"Hitung tangan di t* = {t}")
    h = q["hist"]
    lvl = np.arange(256)
    n0, n1 = int(h[:t + 1].sum()), int(h[t + 1:].sum())
    s0, s1 = float((lvl[:t + 1] * h[:t + 1]).sum()), float((lvl[t + 1:] * h[t + 1:]).sum())
    w0, w1, m0, m1 = n0 / n, n1 / n, s0 / max(n0, 1), s1 / max(n1, 1)
    sb = w0 * w1 * (m0 - m1) ** 2
    st.code(f"n₀ = Σ n(i), i ≤ {t}        = {f(n0, 0)} piksel        n₁ = Σ n(i), i > {t} = {f(n1, 0)} piksel\n"
            f"w₀ = n₀ / N = {f(n0, 0)} / {f(n, 0)} = {f(w0, 4)}       w₁ = {f(n1, 0)} / {f(n, 0)} = {f(w1, 4)}\n"
            f"μ₀ = Σ i·n(i) / n₀ = {f(s0, 0)} / {f(n0, 0)} = {f(m0, 3)}\n"
            f"μ₁ = Σ i·n(i) / n₁ = {f(s1, 0)} / {f(n1, 0)} = {f(m1, 3)}\n"
            f"σ²_B = w₀·w₁·(μ₀ − μ₁)² = {f(w0, 4)} × {f(w1, 4)} × ({f(m0, 2)} − {f(m1, 2)})² = {f(sb, 3)}\n"
            f"σ²_T = {f(q['sT2'], 3)}   →   η = σ²_B / σ²_T = {f(sb / q['sT2'], 4)}  ({pc(sb / q['sT2'])} variasi dijelaskan oleh pemisahan 2 kelompok)", language=None)
    st.caption("η (eta) dekat 1 = histogram jelas berpunuk dua, pemisahan bersih. η rendah = gelap dan terang bercampur, Otsu kurang yakin.")
    _step(7, "Keputusan per piksel")
    vxy = int(c.hl[Y, X])
    di = bool(area[Y, X])
    if dua:
        hasil = int(di and vxy <= t)
        st.markdown(f"Piksel ({X}, {Y}) = **{vxy}**, {'di dalam' if di else 'di luar'} kotak → "
                    + (f"{vxy} {'≤' if vxy <= t else '>'} {t} → **{hasil}** ({'gelap: kandidat paru' if hasil else 'terang: bukan paru'})" if di else "**0** (di luar kotak, tidak dinilai)"))
        mask = (c.hl <= t) & area
    else:
        hasil = int(vxy > t)
        st.markdown(f"Piksel ({X}, {Y}) = **{vxy}** → {vxy} {'>' if hasil else '≤'} {t} → **{hasil}** ({'tubuh' if hasil else 'latar'})")
        mask = c.hl > t
    b1, b2, b3 = st.columns(3)
    c.H.klik(b1, c.H.titik(_rgb(c.hl), X, Y), caption="masuk: 256 kemungkinan nilai", width="stretch")
    c.H.klik(b2, c.H.titik(_rgb(mask, True), X, Y), caption="keluar: hanya 0 dan 1", width="stretch")
    b3.image(_zoom(_warnai(c.hl, [(mask, (40, 120, 255))], .5), X, Y, 24, 10), caption="zoom 24×24 di titik (biru = 1)", width="stretch")
    _step(8, "Seberapa sensitif terhadap t? (kenapa harus t* dan bukan angka tebakan)")
    cols = st.columns(5)
    for col, d in zip(cols, (-30, -15, 0, 15, 30)):
        tk = int(np.clip(t + d, 0, 255))
        mk = ((c.hl <= tk) & area) if dua else (c.hl > tk)
        lab_n = _label(mk)[1]
        col.image(c.H.kotak(_rgb(mk, True), seg, False) if dua else _rgb(mk, True),
                  caption=f"t = {tk}{' (t*)' if d == 0 else ''}: {pc(mk[area].mean())} piksel = 1, {lab_n} potongan", width="stretch")
    st.markdown("t terlalu kecil → paru terpotong-potong (bagian paru yang agak terang hilang). t terlalu besar → paru menyatu dengan jantung/jaringan. "
                "Otsu memilih t **otomatis untuk setiap rontgen**, jadi foto yang lebih terang/gelap tetap mendapat batas yang pas.")
    _step(9, "Latihan hitung tangan: ubah matriks 4×4 di bawah (nilai 0–7)")
    awal = pd.DataFrame([[1, 2, 1, 6], [2, 1, 7, 6], [1, 1, 6, 7], [0, 2, 6, 5]], columns=["x0", "x1", "x2", "x3"])
    ed = st.data_editor(awal, key="bl_otsu_toy", hide_index=True, num_rows="fixed")
    mat = np.clip(ed.to_numpy(dtype=float).round(), 0, 7).astype(int)
    flat = mat.ravel()
    rows = []
    for tk in range(0, int(flat.max())):
        k0, k1 = flat[flat <= tk], flat[flat > tk]
        if len(k0) == 0 or len(k1) == 0:
            continue
        w0_, w1_ = len(k0) / 16, len(k1) / 16
        rows.append({"t": tk, "kelas 0 (≤ t)": " ".join(map(str, sorted(k0))), "kelas 1 (> t)": " ".join(map(str, sorted(k1))),
                     "w₀": f"{len(k0)}/16 = {w0_:.4f}", "w₁": f"{len(k1)}/16 = {w1_:.4f}",
                     "μ₀": f"{k0.sum()}/{len(k0)} = {k0.mean():.3f}", "μ₁": f"{k1.sum()}/{len(k1)} = {k1.mean():.3f}",
                     "σ²_B": round(w0_ * w1_ * (k0.mean() - k1.mean()) ** 2, 4)})
    if rows:
        df_t = pd.DataFrame(rows)
        best = float(df_t["σ²_B"].max())
        t_tangan = int(df_t.loc[df_t["σ²_B"].idxmax(), "t"])
        df_t["keputusan"] = np.where(df_t["σ²_B"] == best, "★ terbesar", "")
        st.dataframe(df_t, hide_index=True, width="stretch")
        t_fungsi = otsu(mat.astype(np.uint8))["t"]
        _cek(t_fungsi == t_tangan, f"fungsi otsu() pipeline memberi t = {t_fungsi}; tabel tangan memberi t = {t_tangan}")
        if (df_t["σ²_B"] == best).sum() > 1:
            st.caption("Beberapa t punya σ²_B sama karena tidak ada piksel di antaranya (kelompoknya identik). np.argmax mengambil t terkecil.")
        st.markdown("Hasil masker 0/1 (1 = gelap, ≤ t):")
        st.dataframe(pd.DataFrame((mat <= t_tangan).astype(int), columns=awal.columns), hide_index=True)
    _step(10, "Otsu 1 vs Otsu 2: rumus sama, data masuk beda, tujuan beda")
    o1, o2 = seg["toraks"]["otsu"], seg["otsu"]
    x0, x1, y0, y1 = seg["toraks"]["kotak"]
    q1, q2 = _otsu_lengkap(o1), _otsu_lengkap(o2)
    st.dataframe(pd.DataFrame({
        "": ["data masuk", "jumlah piksel N", "kelompok gelap (≤ t) berarti", "kelompok terang (> t) berarti", "t* rontgen ini",
             "w₀ / w₁", "μ₀ / μ₁", "η = σ²_B / σ²_T", "keluaran", "dipakai untuk"],
        "Otsu 1": ["SEMUA piksel citra halus 256×256", f(int(q1["n"]), 0), "latar hitam di luar tubuh + paru", "tubuh (jaringan, tulang)", str(o1["t"]),
                   f"{f(o1['w0'], 3)} / {f(o1['w1'], 3)}", f"{f(o1['mu0'], 1)} / {f(o1['mu1'], 1)}", f(o1["eta"], 3),
                   "masker TUBUH (1 = piksel > t₁)", f"profil kolom/baris → kotak toraks x {x0}…{x1}, y {y0}…{y1}; tidak langsung jadi paru"],
        "Otsu 2": [f"hanya piksel DI DALAM kotak toraks", f(int(q2["n"]), 0), "paru (berisi udara)", "jantung, tulang, diafragma, otot", str(o2["t"]),
                   f"{f(o2['w0'], 3)} / {f(o2['w1'], 3)}", f"{f(o2['mu0'], 1)} / {f(o2['mu1'], 1)}", f(o2["eta"], 3),
                   "masker GELAP (1 = piksel ≤ t₂ dan di kotak)", "bahan mentah masker paru (dibersihkan di bab 6–8)"],
    }), hide_index=True, width="stretch")
    fig, axs = _fig(2, 10, 2.6)
    for ax, o_, q_, nm in ((axs[0], o1, q1, "Otsu 1 · seluruh citra"), (axs[1], o2, q2, "Otsu 2 · dalam kotak")):
        ax.bar(range(256), q_["hist"], color=[NBLUE if i <= o_["t"] else ABU for i in range(256)], width=1)
        ax.axvline(o_["t"], color=PINK, lw=1.5)
        ax.set_title(f"{nm}: t* = {o_['t']}")
        ax.set_xlabel("nilai piksel")
    _show(fig)
    st.markdown(f"""
**Kenapa harus 2 kali?** Histogram seluruh citra berisi banyak latar hitam (di luar tubuh) dan label huruf. Otsu 1 membelah "latar vs tubuh", dan hasilnya
dipakai hanya untuk menentukan **di mana dada berada** (kotak). Di dalam kotak, latar hitam sebagian besar sudah terbuang, jadi histogramnya
didominasi paru vs jaringan. Otsu 2 menghitung ulang t di data yang lebih "bersih" ini, sehingga batasnya pas untuk paru.
{'**Di rontgen ini kotak = hampir seluruh citra (foto terpotong rapat), jadi Otsu 2 melihat data yang sama dengan Otsu 1 dan t₂ = t₁.**' if (x1 - x0 + 1) * (y1 - y0 + 1) >= .97 * N * N else f'Di rontgen ini t berubah dari {o1["t"]} ke {o2["t"]}.'}
""")
    _step(11, "Dari Otsu ke fitur: apa yang dibawa, apa yang tidak")
    st.markdown(f"""
Tabel-tabel di bab ini (histogram, w, μ, σ²_B untuk 256 nilai t) **hanya alat untuk memilih satu angka t**. Tabel itu **tidak** masuk ke fitur atau model.
Yang mengalir ke tahap berikutnya:

1. **t₂ = {o2['t']}** (1 angka) → membuat **masker gelap** 256×256 berisi 0/1.
2. Masker gelap dibersihkan (kupas tepi, udara luar, closing, 2 terbesar, isi lubang) → **masker paru kanan** dan **masker paru kiri**.
3. Masker itu dipakai sebagai **cetakan**: Arya mengambil piksel citra **resize** (kecerahan asli, bukan citra halus, bukan nilai 0/1) yang posisinya = 1 di cetakan.
   Dari piksel itu dihitung 12 fitur (median z, std, GLCM, kekasaran, luas, asimetri).
4. 12 fitur itu menjadi **1 baris data tabular** (1 baris = 1 rontgen, 12 kolom = 12 fitur) di `hasil/3_fitur/fitur.csv`. Semua baris data latih = tabel
   yang dipelajari logistic regression.
""")
    F = c.r.get("fitur", {})
    if seg["kanan"].any() and seg["kiri"].any():
        pv = c.rs[seg["kanan"]].astype(np.float64)
        h1, h2 = st.columns([1, 1.4])
        h1.image(_warnai(c.rs, [(seg["kanan"], KANAN), (seg["kiri"], KIRI)], .45), caption="cetakan (masker) di atas citra resize", width="stretch")
        h2.code(f"contoh: paru kanan\n"
                f"  piksel resize di dalam cetakan: {f(pv.size, 0)} angka, mis. {', '.join(str(int(v_)) for v_ in pv[:8])}, …\n"
                f"  std = √(Σ (x − rata2)² / n) = {f(pv.std(), 3)}         → kolom kanan_std = {f(F.get('kanan_std', float('nan')), 3)}\n"
                f"  luas = {f(pv.size, 0)} / {f(int(seg['kotak'].sum()), 0)} piksel kotak = {f(pv.size / seg['kotak'].sum(), 4)}  → kolom kanan_luas\n"
                f"angka t₂ = {o2['t']} sendiri TIDAK menjadi fitur; ia hanya menentukan cetakan.", language=None)
        st.markdown("**Satu baris data tabular rontgen ini** (masuk ke model):")
        st.dataframe(pd.DataFrame([{k: round(F[k], 4) for k in FEATURE_NAMES}]), hide_index=True, width="stretch")
        st.caption("Kolom otsu1_t dan otsu2_t memang dicatat di hasil/semua_citra.csv, tetapi hanya untuk pemeriksaan (QC), bukan masukan model.")
    with st.expander("Tabel lengkap 256 baris: semua besaran Otsu untuk rontgen ini"):
        full = pd.DataFrame({"t": tt, "n(t)": q["hist"].astype(int), "p(t)": q["p"], "w₀": q["w0"], "w₁": q["w1"], "μ₀": q["mu0"], "μ₁": q["mu1"],
                             "σ²_B": q["sb2"], "σ²_W": q["sw2"]})
        st.dataframe(full.round(5), hide_index=True, width="stretch", height=380)
    _kode([otsu])


# ================================================================ BAB 5 · KOTAK TORAKS
def _tabel_komponen(baris: list[tuple[str, str, str, str]]) -> None:
    """Tabel 'komponen rumus': simbol | arti | nilai di rontgen ini | alasan & dari mana."""
    st.markdown("| Komponen | Arti | Nilai di rontgen ini | Alasan / dari mana |\n|---|---|---|---|\n"
                + "\n".join(f"| {a} | {b} | {v} | {r} |" for a, b, v, r in baris))


def bab_masking(c, dengan_materi: bool = True) -> None:
    f, pc, seg = c.f, c.pc, c.seg
    if dengan_materi:
        materi_masking(c, "bab")
    bt = seg["toraks"]
    o1, o2 = bt["otsu"], seg["otsu"]
    t1, t2 = o1["t"], o2["t"]
    x0, x1, y0, y1 = bt["kotak"]
    lebar, tinggi = x1 - x0 + 1, y1 - y0 + 1
    mid = bt["garis_tengah"]
    NN = N * N
    st.subheader("Masking lengkap: setiap masker, rumusnya, komponennya, dan alasannya")
    st.markdown("**Masker** = matriks 256×256 berisi 0/1, sama besar dengan citra. 1 = piksel ikut, 0 = tidak. "
                "Semua langkah masking hanyalah operasi pada matriks 0/1 ini. Rumus dasarnya cuma 4 jenis:")
    st.markdown("""
| Jenis operasi | Simbol | Arti pada setiap piksel | Dasar |
|---|---|---|---|
| Ambang (*threshold*) | [ I ≤ t ] | 1 bila nilai piksel ≤ t, selain itu 0 | Otsu (1979): t dipilih otomatis |
| Logika himpunan | ∧ (DAN), ∨ (ATAU), ¬ (BUKAN) | ∧: 1 bila dua-duanya 1. ¬: 0 ↔ 1 dibalik | aljabar Boole / teori himpunan |
| Morfologi | ⊖ erosi, ⊕ dilasi, • closing | erosi: 1 bila SEMUA tetangga dalam cakram 1. Dilasi: 1 bila ADA tetangga 1 | Serra (1982), Gonzalez & Woods bab 9 |
| Komponen terhubung | C₁, C₂, … | piksel 1 yang saling bersentuhan (8 arah) diberi nomor yang sama | Rosenfeld & Pfaltz (1966) |
""")
    _why("Kenapa tidak cukup Otsu saja? Otsu hanya tahu NILAI piksel, bukan POSISI. Udara di luar tubuh, ketiak, dan trakea sama gelapnya "
         "dengan paru. Jadi sesudah Otsu dipakai aturan posisi/bentuk (kotak, kupas tepi, udara luar, closing, pilih per sisi, isi lubang) "
         "yang memakai pengetahuan anatomi: paru ada 2, di kiri-kanan tulang belakang, dikelilingi dinding dada yang terang.")

    # ---- hitung ulang semua masker
    tubuh = c.hl > t1
    K = seg["kotak"]
    G = (c.hl <= t2) & K
    kr = _kupas_rinci(G, bt["kotak"])
    luar = kupas_tepi(G, bt["kotak"])
    ku = _komponen_udara(seg, luar)
    D = ku["gelap_dalam"]
    labc, nc = _label(seg["tersambung"])
    kp = _komponen_paru(seg)
    langkah = [("M1 tubuh", tubuh), ("M2 kotak K", K), ("M3 gelap G", G), ("M4 sesudah kupas D", D),
               ("M5 tanpa udara A", seg["tanpa_udara"]), ("M6 closing S", seg["tersambung"]),
               ("M7 2 terpilih", seg["dua_terbesar"]), ("M8 paru akhir", seg["paru"])]
    fig, axs = _fig(8, 12, 2.1)
    for ax, (judul, m) in zip(axs, langkah):
        ax.imshow(m, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"{judul}\n{f(int(m.sum()), 0)} px", fontsize=7.5)
        ax.axis("off")
    _show(fig)
    _cek(np.array_equal(G, seg["gelap"]) and np.array_equal(ku["tanpa_udara"], seg["tanpa_udara"]),
         "M3 dan M5 hitungan ulang = masker pipeline")

    # ---- M1
    _step("M1", "Masker tubuh dari Otsu 1")
    st.latex(r"m_1(x,y) = \big[\,I_{\text{halus}}(x,y) > t_1\,\big]")
    _tabel_komponen([
        ("I_halus(x, y)", "nilai piksel citra sesudah CLAHE + Gaussian", "0–255", "Otsu butuh histogram dua punuk yang rapi; CLAHE menajamkan kontras, Gaussian membuang bintik (bab 3)"),
        ("t₁", "ambang Otsu 1", f"<b>{t1}</b>", f"argmax σ²_B di histogram SELURUH citra ({f(NN, 0)} px). w₀ = {f(o1['w0'], 3)}, μ₀ = {f(o1['mu0'], 1)}, μ₁ = {f(o1['mu1'], 1)}"),
        ("> (lebih besar)", "terang = 1", f"{f(int(tubuh.sum()), 0)} px = 1", "di rontgen, tubuh (tulang, otot, jantung) menyerap sinar-X → putih; latar tanpa tubuh → hitam"),
    ])
    # ---- M2
    _step("M2", "Kotak toraks K dan garis tengah")
    st.latex(r"P_x(x)=\frac{1}{256}\sum_{y} m_1(x,y),\quad x_0=\min\{x: P_x(x)>\tau\},\quad x_1=\max\{x: P_x(x)>\tau\}")
    st.latex(r"K(x,y) = [\,x_0\le x\le x_1\,]\wedge[\,y_0\le y\le y_1\,],\qquad x_{\text{tengah}}=\arg\max_{x}\ \bar{I}(x)")
    _tabel_komponen([
        ("P_x(x)", "proporsi piksel tubuh di kolom x (0–1)", f"maks {f(float(bt['profil_kolom'].max()), 2)}", "proyeksi integral: kolom yang banyak tubuhnya = daerah dada"),
        ("P_y(y)", "proporsi piksel tubuh di baris y", "", "sama, per baris"),
        ("τ", "batas proporsi", f"{C.PROFILE_THRESHOLD}", "kolom dengan < 25% tubuh dianggap latar/lengan tipis; dipilih tetap, bukan dilatih"),
        ("x₀, x₁, y₀, y₁", "kolom/baris pertama & terakhir yang P > τ", f"x {x0}–{x1}, y {y0}–{y1} ({lebar}×{tinggi})", "semua yang di luar kotak pasti bukan paru"),
        ("Ī(x)", "rata-rata kecerahan kolom di dalam kotak (dihaluskan 9 kolom)", "", "tulang belakang + mediastinum = pita paling terang di tengah"),
        ("x_tengah", "garis tengah, dicari di 35–65% lebar kotak", f"<b>{mid}</b>", "pemisah paru kanan (kiri gambar) dan paru kiri (kanan gambar), konvensi foto PA"),
    ])
    # ---- M3
    _step("M3", "Masker gelap G dari Otsu 2 (hanya di dalam kotak)")
    st.latex(r"G(x,y) = \big[\,I_{\text{halus}}(x,y) \le t_2\,\big] \wedge K(x,y)")
    _tabel_komponen([
        ("t₂", "ambang Otsu 2", f"<b>{t2}</b>", f"argmax σ²_B di histogram piksel DALAM kotak saja ({f(int(K.sum()), 0)} px); latar hitam sudah dibuang, jadi t₂ membelah paru vs jaringan"),
        ("≤ (kurang dari sama dengan)", "gelap = 1", f"{f(int(G.sum()), 0)} px", "paru berisi udara → sinar-X tembus → gelap"),
        ("∧ K", "hanya di dalam kotak", "", "piksel di luar kotak dipaksa 0"),
    ])
    st.caption(f"Masalah G: isinya bukan hanya paru, tetapi juga udara di samping tubuh, ketiak, leher, trakea ({f(int(_label(G)[1]), 0)} potongan terpisah). Langkah M4–M7 membersihkannya.")
    # ---- M4
    _step("M4", "Kupas tepi: buang gelap yang tersambung lurus ke tepi kotak")
    st.latex(r"\text{run}_{\leftarrow}(x,y)=\prod_{x'=x_0}^{x} G'(x',y),\qquad L(y)=\sum_x \text{run}_{\leftarrow}(x,y)")
    st.latex(r"\text{luar} = G \wedge \bigvee_{\text{4 arah}} \big[\text{run}=1 \,\wedge\, L \le L_{\max}\big],\qquad D = G \wedge \neg\,\text{luar}")
    _tabel_komponen([
        ("G′", "G dengan bingkai 6 px paling luar kotak dipaksa 1 (gelap)", f"bingkai {C.KUPAS_BINGKAI} px", "garis/label putih tipis di pinggir foto tidak boleh menghentikan kupas"),
        ("run (∏ hasil kali berjalan)", "1 selama semua piksel dari tepi sampai titik itu gelap; jadi 0 setelah bertemu piksel terang pertama", "", "perkalian 1·1·1·0 = 0: sekali bertemu terang, sisanya terlindung"),
        ("L", "panjang lintasan gelap dari tepi di baris/kolom itu", "", "dipakai untuk pengaman atas/bawah"),
        ("L_max kiri/kanan", "batas panjang dari kiri & kanan", f"tanpa batas ({lebar} px)", "di kiri/kanan paru selalu dilindungi dinding dada + lengan yang terang"),
        ("L_max atas/bawah", "batas panjang dari atas & bawah", f"{C.KUPAS_MAKS_ATAS_BAWAH:.0%} × {tinggi} = {f(C.KUPAS_MAKS_ATAS_BAWAH * tinggi, 1)} px",
         "puncak paru bisa menyentuh tepi atas foto; lintasan lebih panjang dianggap paru, tidak dikupas"),
        ("∨ 4 arah", "piksel luar bila terkupas dari salah satu arah", " · ".join(f"{k} {f(int(m.sum()), 0)}" for k, m in kr["arah"].items()), "udara bisa datang dari sisi mana saja"),
        ("D", "gelap yang tersisa", f"{f(int(G.sum()), 0)} − {f(int(luar.sum()), 0)} = <b>{f(int(D.sum()), 0)}</b> px", ""),
    ])
    _cek(np.array_equal(luar, kr["arah"]["kiri"] | kr["arah"]["kanan"] | kr["arah"]["atas"] | kr["arah"]["bawah"]), "gabungan 4 arah = kupas_tepi() pipeline")
    # ---- M5
    _step("M5", "Buang udara luar yang masih tersisa (aturan kontak tepi)")
    st.latex(r"E = D \ominus B_3,\qquad E = C_1 \cup C_2 \cup \dots,\qquad T = K \wedge \neg\,(K \ominus \square_{5\times5})")
    st.latex(r"C_k \text{ udara luar} \iff \underbrace{|C_k \wedge T|}_{\text{kontak}} > 1{,}0\cdot\sqrt{|C_k|},\qquad A = \Big(\bigcup_{k\,\text{kandidat}} C_k \oplus B_3\Big)\wedge D")
    tb = ku["tabel"]
    _tabel_komponen([
        ("B₃", "cakram radius 3 px (7×7)", f"r = {C.ERODE_RADIUS}", "erosi memutus jembatan tipis (≤ 6 px) antara paru dan udara luar supaya jadi potongan terpisah"),
        ("E", "D sesudah erosi", f"{f(int(ku['erosi'].sum()), 0)} px", ""),
        ("C_k", "komponen terhubung 8-tetangga di E", f"{len(tb)} potongan", "keputusan dibuat per potongan, bukan per piksel"),
        ("T", "cincin tepi kotak selebar 2 px", f"{f(int(ku['tepi'].sum()), 0)} px", "tempat udara luar menempel"),
        ("|C_k ∧ T| (kontak)", "berapa piksel potongan menempel di cincin tepi", "lihat tabel di bawah", "udara luar menempel PANJANG di tepi; paru paling-paling menyentuh sedikit"),
        ("√|C_k|", "akar luas potongan = sisi persegi yang luasnya sama", "", "kontak adalah PANJANG (px), luas adalah px², jadi dibandingkan dengan √luas supaya satuannya sama (px)"),
        ("1,0", "rasio batas", f"{C.AIR_CONTACT_RATIO}", "kontak lebih panjang dari satu sisi 'persegi setara' = pita yang menempel di tepi"),
        ("|C_k| < 20", "potongan sangat kecil", "diabaikan", "bintik noise, tidak cukup besar untuk dinilai"),
        ("⊕ B₃ lalu ∧ D", "potongan kandidat dikembalikan ke bentuk semula", f"A = {f(int(seg['tanpa_udara'].sum()), 0)} px", "erosi tadi hanya alat memisah; bentuk asli paru dikembalikan (dilasi dengan cakram yang sama, dibatasi D)"),
    ])
    if len(tb):
        st.dataframe(tb, hide_index=True, width="stretch")
    if int(ku["tepi"].sum()) == 0:
        st.info("Cincin tepi T di rontgen ini **kosong** (0 px): kotak = seluruh citra, dan erosi OpenCV menganggap luar citra = 1, "
                "jadi tepi kotak tidak terkikis. Aturan kontak tidak bisa bekerja; hanya kupas tepi (M4) yang membuang udara. "
                "Ini batasan foto terpotong rapat (lihat PANDUAN.md bagian Batasan).")
    # ---- M6
    _step("M6", "Closing: sambung paru yang terpotong bayangan iga")
    st.latex(r"S = (A \bullet B_6)\wedge K = \big((A \oplus B_6)\ominus B_6\big)\wedge K")
    _tabel_komponen([
        ("B₆", "cakram radius 6 px (13×13)", f"r = {C.CLOSE_RADIUS}", f"celah ≤ ~12 px ditutup. 6 px di citra 256 ≈ 6/256 × ~43 cm ≈ 1 cm, kira-kira tebal bayangan iga"),
        ("⊕ lalu ⊖", "dilasi melebarkan (celah tertutup), erosi mengembalikan tepi luar", f"{f(int(seg['tanpa_udara'].sum()), 0)} → {f(int(seg['tersambung'].sum()), 0)} px",
         "closing tidak memperbesar bentuk luar, hanya mengisi celah & lekukan sempit"),
        ("∧ K", "tetap di dalam kotak", "", ""),
    ])
    # ---- M7
    _step("M7", "Pilih 1 potongan terbesar di setiap sisi garis tengah")
    st.latex(r"\text{paru}_{\text{sisi}} = \arg\max_{k}\ |C_k| \quad\text{dengan}\quad |C_k|\ge 0{,}03\cdot 256^2,\ \ 0{,}15\le \tfrac{\bar{y}_k}{256}\le 0{,}85,\ \ \text{sisi}=\begin{cases}\text{kanan} & \bar{x}_k < x_{\text{tengah}}\\ \text{kiri} & \text{selainnya}\end{cases}")
    _tabel_komponen([
        ("C_k", "potongan sesudah closing", f"{nc} potongan", ""),
        ("|C_k| ≥ 3%", "luas minimal satu paru", f"≥ {f(C.MIN_LUNG_FRACTION * NN, 0)} px", "paru dewasa jauh lebih besar; potongan kecil = trakea, bayangan, sisa udara"),
        ("ȳ_k / 256", "letak pusat vertikal", f"{f(C.LUNG_Y_RANGE[0] * N, 1)} ≤ ȳ ≤ {f(C.LUNG_Y_RANGE[1] * N, 1)}", "pusat paru tidak di leher (atas) atau perut (bawah)"),
        ("x̄_k < x_tengah", "di kiri gambar = paru KANAN pasien", f"x_tengah = {mid}", "konvensi foto PA: pasien menghadap kita"),
        ("argmax", "ambil yang TERBESAR per sisi", "", "paru = ruang gelap terbesar di setiap sisi dada; sisanya dibuang"),
    ])
    st.dataframe(kp["tabel"], hide_index=True, width="stretch")
    # ---- M8
    _step("M8", "Isi lubang dan QC")
    st.latex(r"\text{paru} = \text{isi}(\text{kanan}) \vee \text{isi}(\text{kiri}),\qquad \text{QC} = [\text{2 paru}] \wedge \Big[0{,}08 \le \tfrac{|\text{paru}|}{256^2} \le 0{,}55\Big]")
    _tabel_komponen([
        ("isi(·)", "latar yang terkurung (tidak tersambung ke tepi) dijadikan 1", f"+{f(int(seg['paru'].sum() - seg['dua_terbesar'].sum()), 0)} px",
         "bercak TB terang DI DALAM paru lolos Otsu sebagai 'terang' → jadi lubang. Harus ikut dihitung, justru itu tanda penyakitnya"),
        ("|paru| / 256²", "luas paru dibanding citra", pc(seg["luas_paru"]), "< 8% = segmentasi pecah; > 55% = udara luar ikut"),
        ("QC", "lolos / gagal", "✔ lolos" if seg["ok"] else f"✘ {seg['alasan']}", "citra gagal QC tidak dipakai latih/uji (dilaporkan per kelas)"),
    ])
    _step("Σ", "Aliran jumlah piksel dari M3 sampai paru akhir")
    st.dataframe(pd.DataFrame({"masker": [n for n, _ in langkah[2:]], "piksel = 1": [int(m.sum()) for _, m in langkah[2:]]}),
                 hide_index=True, width="stretch")


def bab_kotak(c) -> None:
    f, seg = c.f, c.seg
    X, Y = c.X, c.Y
    bt = seg["toraks"]
    x0, x1, y0, y1 = bt["kotak"]
    mid = bt["garis_tengah"]
    tubuh = bt["tubuh"]
    st.subheader("Kotak toraks dan garis tengah: dari masker tubuh ke daerah kerja")
    _kartu(f"Masker tubuh dari Otsu 1 (1 = piksel halus > t₁ = {bt['otsu']['t']}).",
           "Profil kolom = proporsi piksel tubuh di setiap kolom; profil baris sama per baris. "
           "Intensitas rata-rata per kolom (dihaluskan jendela 9) untuk garis tengah.",
           f"Kolom/baris termasuk toraks bila profil > {C.PROFILE_THRESHOLD:.0%}. Garis tengah = kolom paling terang di {C.MIDLINE_SEARCH[0]:.0%}–{C.MIDLINE_SEARCH[1]:.0%} lebar kotak.",
           f"Kotak x = {x0}…{x1}, y = {y0}…{y1} ({x1 - x0 + 1}×{y1 - y0 + 1} px) dan garis tengah x = {mid}.")
    bt2 = batas_toraks(c.hl)
    _cek(bt2["kotak"] == bt["kotak"] and bt2["garis_tengah"] == mid, "hitungan ulang batas_toraks() sama dengan pipeline")
    _peringatan_foto_rapat(c, _kupas_rinci(seg["gelap"], bt["kotak"]))
    _step(1, "Profil kolom dan baris")
    a1, a2 = st.columns([1, 1.6])
    im = c.H.kotak(_rgb(tubuh, True), seg)
    im[Y, :] = (232, 64, 127)
    im[:, X] = (61, 90, 254)
    a1.image(im, caption="masker tubuh + kotak (kuning) + garis tengah (hijau)", width="stretch")
    with a2:
        fig, axs = _fig(1, 6, 4.2, rows=2)
        axs[0].plot(bt["profil_kolom"], color="#ffffff", lw=1.5, label="proporsi tubuh per kolom")
        axs[0].axhline(C.PROFILE_THRESHOLD, color=PINK, ls="--", label=f"batas {C.PROFILE_THRESHOLD}")
        axs[0].axvline(x0, color="#ffd23c")
        axs[0].axvline(x1, color="#ffd23c")
        axs[0].axvline(X, color=BLUE, ls=":")
        axs[0].set_xlabel(f"x   (x₀ = {x0} = kolom PERTAMA > batas, x₁ = {x1} = TERAKHIR)")
        _leg(axs[0])
        axs[1].plot(bt["profil_baris"], color="#ffffff", lw=1.5, label="proporsi tubuh per baris")
        axs[1].axhline(C.PROFILE_THRESHOLD, color=PINK, ls="--")
        axs[1].axvline(y0, color="#ffd23c")
        axs[1].axvline(y1, color="#ffd23c")
        axs[1].axvline(Y, color=PINK, ls=":")
        axs[1].set_xlabel(f"y   (y₀ = {y0}, y₁ = {y1})")
        _leg(axs[1])
        _show(fig)
    nk = int(tubuh[:, X].sum())
    st.code(f"profil_kolom[x = {X}] = jumlah piksel tubuh di kolom {X} / {N} = {nk} / {N} = {f(nk / N, 4)}  → "
            f"{'>' if nk / N > C.PROFILE_THRESHOLD else '≤'} {C.PROFILE_THRESHOLD} → {'kolom toraks' if nk / N > C.PROFILE_THRESHOLD else 'bukan kolom toraks'}", language=None)
    _why("Kolom yang hanya sedikit tubuhnya (misalnya pinggir foto dengan label huruf putih kecil atau ujung bahu) tidak ikut kotak. "
         "Batas 25% cukup longgar supaya kedua paru selalu masuk, tetapi latar dan label tepi terbuang.")
    _step(2, "Garis tengah = tulang belakang (kolom paling terang di tengah)")
    raw = c.hl[y0:y1 + 1, x0:x1 + 1].astype(np.float64).mean(axis=0)
    lo, hi = bt["cari"]
    fig, (ax,) = _fig(1, 9, 2.6)
    xs = np.arange(x0, x1 + 1)
    ax.axvspan(lo, hi, color=GOOD, alpha=.12, label="daerah pencarian 35–65%")
    ax.plot(xs, raw, color=ABU, lw=1, label="rata-rata kolom (mentah)")
    ax.plot(xs, bt["intensitas_kolom"], color="#ffffff", lw=2, label="dihaluskan (rata-rata 9 kolom)")
    ax.axvline(mid, color="#5ae68c", lw=1.5, label=f"argmax = garis tengah x = {mid}")
    ax.set_xlabel("x")
    ax.set_ylabel("kecerahan rata-rata kolom")
    _leg(ax)
    _show(fig)
    st.code(f"lebar kotak = x₁ − x₀ = {x1 - x0}\n"
            f"cari dari x₀ + int({C.MIDLINE_SEARCH[0]} × {x1 - x0}) = {lo} sampai x₀ + int({C.MIDLINE_SEARCH[1]} × {x1 - x0}) = {hi}\n"
            f"kolom paling terang di daerah itu: x = {mid}, kecerahan rata-rata (halus) = {f(float(bt['intensitas_kolom'][mid - x0]), 2)}", language=None)
    _why("Paru berisi udara (gelap) di kiri dan kanan; di antaranya ada tulang belakang, sternum, dan jantung (terang). "
         "Kolom paling terang di tengah memisahkan paru kanan dan kiri. Pencarian dibatasi 35–65% supaya lengan/bahu yang terang di pinggir tidak terpilih.")
    _kode([batas_toraks])


# ================================================================ BAB 6 · KUPAS TEPI & UDARA LUAR
def bab_kupas(c) -> None:
    f, seg = c.f, c.seg
    X, Y = c.X, c.Y
    x0, x1, y0, y1 = seg["toraks"]["kotak"]
    st.subheader("Kupas tepi dan buang udara luar: membersihkan masker gelap")
    kr = _kupas_rinci(seg["gelap"], seg["toraks"]["kotak"])
    luar = kupas_tepi(seg["gelap"], seg["toraks"]["kotak"])
    gab = kr["arah"]["kiri"] | kr["arah"]["kanan"] | kr["arah"]["atas"] | kr["arah"]["bawah"]
    ku = _komponen_udara(seg, luar)
    _kartu(f"Masker gelap Otsu 2 ({f(int(seg['gelap'].sum()), 0)} piksel = 1). Isinya paru, <b>tetapi juga</b> udara di samping tubuh, ketiak, leher.",
           "(a) Dari 4 sisi kotak berjalan ke dalam: panjang lintasan gelap sebelum piksel terang pertama. (b) Erosi r = 3, beri nomor potongan, hitung panjang kontaknya dengan tepi kotak.",
           f"(a) Piksel di lintasan gelap dari tepi → <b>luar</b>, dibuang (atas/bawah hanya bila lintasan ≤ {C.KUPAS_MAKS_ATAS_BAWAH:.0%} tinggi kotak). "
           f"(b) Potongan dengan kontak tepi > {C.AIR_CONTACT_RATIO} × √luas → udara luar, dibuang.",
           f"Masker kandidat paru ({f(int(seg['tanpa_udara'].sum()), 0)} piksel), {seg['n_komponen']['kandidat']} potongan.")
    _cek(bool(np.array_equal(gab, luar)), "gabungan 4 arah = kupas_tepi() pipeline")
    _cek(bool(np.array_equal(ku["tanpa_udara"], seg["tanpa_udara"])), "kandidat paru hitungan ulang = pipeline")
    _step("6a", "Kupas tepi: berjalan dari 4 sisi ke dalam")
    warna = {"kiri": (232, 64, 127), "kanan": (242, 166, 90), "atas": (255, 210, 60), "bawah": (63, 211, 200)}
    im = _warnai(c.hl, [(seg["gelap"], (40, 120, 255))] + [(kr["arah"][k], w_) for k, w_ in warna.items()], .7)
    a1, a2 = st.columns([1, 1.4])
    c.H.klik(a1, c.H.titik(c.H.kotak(im, seg, False), X, Y), caption="biru = gelap yang tersisa; warna lain = dikupas", width="stretch")
    with a2:
        st.markdown("".join(f'<span style="display:inline-block;width:11px;height:11px;background:rgb{w_};border-radius:2px;margin:0 4px 0 10px"></span>dari {k}'
                            for k, w_ in warna.items()), unsafe_allow_html=True)
        st.markdown(f"- dikupas dari kiri: **{f(int(kr['arah']['kiri'].sum()), 0)}** px, kanan **{f(int(kr['arah']['kanan'].sum()), 0)}**, "
                    f"atas **{f(int(kr['arah']['atas'].sum()), 0)}**, bawah **{f(int(kr['arah']['bawah'].sum()), 0)}** (bisa tumpang tindih)\n"
                    f"- total dikupas: **{f(int(luar.sum()), 0)}** piksel\n"
                    f"- bingkai {C.KUPAS_BINGKAI} px paling luar kotak dianggap gelap saat berjalan, supaya garis/label putih tipis di pinggir foto tidak menghentikan langkah\n"
                    f"- atas/bawah dibatasi {C.KUPAS_MAKS_ATAS_BAWAH:.0%} × tinggi kotak = {f(kr['mh'], 1)} px: lintasan lebih panjang = puncak paru menyentuh tepi foto, jadi tidak dikupas")
        _why("Paru selalu dikelilingi dinding dada yang terang (iga, otot). Jadi piksel gelap yang bisa dicapai dari luar tanpa menabrak piksel terang "
             "pasti berada di luar dinding dada: udara di samping tubuh atau jaringan lunak tipis. Paru sendiri tidak akan pernah tercapai.")
    if y0 <= Y <= y1:
        ry = Y - y0
        row = kr["gj"][ry]
        pk, pka = int(kr["p"]["kiri"][ry]), int(kr["p"]["kanan"][ry])
        st.markdown(f"**Contoh baris y = {Y}** (geser slider y untuk baris lain). 1 = gelap, 0 = terang, di dalam kotak x = {x0}…{x1}:")
        fig, (ax,) = _fig(1, 10, 2.0)
        ax.imshow(row[None, :], cmap="Blues", aspect="auto", vmin=-.3, vmax=1.2, extent=(x0 - .5, x1 + .5, 0, 1))
        if pk:
            ax.axvspan(x0 - .5, x0 + pk - .5, color=PINK, alpha=.45, label=f"dari kiri: {pk} piksel gelap berturut-turut")
        if pka:
            ax.axvspan(x1 - pka + .5, x1 + .5, color=WARN, alpha=.45, label=f"dari kanan: {pka} piksel")
        ax.axvspan(x0 - .5, x0 + C.KUPAS_BINGKAI - .5, ymin=0, ymax=.18, color="#ffffff", alpha=.6)
        ax.axvspan(x1 - C.KUPAS_BINGKAI + .5, x1 + .5, ymin=0, ymax=.18, color="#ffffff", alpha=.6, label=f"bingkai {C.KUPAS_BINGKAI} px")
        ax.set_yticks([])
        ax.set_xlabel("x")
        ax.legend(facecolor=BG, labelcolor=FG, fontsize=7, edgecolor=GRID, loc="lower center", bbox_to_anchor=(.5, 1.02), ncol=3)
        _show(fig)
        cum = np.cumprod(row)
        st.code(f"baris (dari x = {x0}): {''.join(map(str, row[:40]))}{'…' if len(row) > 40 else ''}\n"
                f"cumprod dari kiri   : {''.join(map(str, cum[:40]))}{'…' if len(row) > 40 else ''}\n"
                f"→ cumprod tetap 1 sampai piksel terang (0) pertama, lalu 0 selamanya. Panjang lintasan = Σ cumprod = {pk}\n"
                f"→ {pk} ≤ lebar kotak {kr['ww']} → {pk} piksel pertama ditandai 'luar' (hanya yang benar-benar gelap yang dibuang)", language=None)
    _step("6b", "Erosi, beri nomor potongan, ukur kontak dengan tepi kotak")
    st.markdown(f"Sisa gelap sesudah kupas dikikis (erosi lingkaran r = {C.ERODE_RADIUS}) supaya jembatan tipis antara paru dan udara luar putus. "
                f"Lalu setiap potongan terhubung (8 tetangga) diberi nomor. Untuk setiap potongan dihitung **luas** dan **kontak** = jumlah pikselnya yang ada di pita tepi kotak (2 px).")
    warna_k = {}
    for k in ku["udara_ids"]:
        warna_k[k] = (232, 64, 127)
    for k in ku["paru_ids"]:
        warna_k[k] = (63, 211, 163)
    lab_im = _pilih_label(ku["lab"], warna_k, c.hl, ku["pusat"])
    tepi_b = _besar(ku["tepi"].astype(np.uint8), 2).astype(bool)
    lab_im[tepi_b] = (255, 210, 60)
    b1, b2 = st.columns([1, 1.4])
    b1.image(lab_im, caption="hijau = kandidat paru, pink = udara luar, kuning = pita tepi kotak", width="stretch")
    with b2:
        st.dataframe(ku["tabel"], hide_index=True, width="stretch", height=330)
        st.caption(f"Potongan disimpan lalu dikembalikan ke ukuran semula (dilasi r = {C.ERODE_RADIUS}, dipotong dengan masker sebelum erosi).")
    _why("Paru tidak menempel panjang di tepi kotak; udara di samping tubuh justru menempel panjang. Kontak dibandingkan dengan √luas (ukuran sisi potongan), "
         "jadi potongan besar boleh menyentuh tepi sedikit tanpa dibuang.")
    cc1, cc2, cc3 = st.columns(3)
    cc1.image(c.H.kotak(_rgb(seg["gelap"], True), seg, False), caption="sebelum: gelap Otsu 2", width="stretch")
    cc2.image(c.H.kotak(_rgb(ku["erosi"], True), seg, False), caption=f"sesudah kupas + erosi r = {C.ERODE_RADIUS}", width="stretch")
    cc3.image(c.H.kotak(_rgb(seg["tanpa_udara"], True), seg, False), caption="sesudah: kandidat paru", width="stretch")
    _kode([kupas_tepi])


# ================================================================ BAB 7 · MORFOLOGI & PILIH 2
def bab_morfologi(c) -> None:
    f, seg = c.f, c.seg
    X, Y = c.X, c.Y
    st.subheader("Morfologi (closing) dan memilih 2 paru")
    se = _lingkaran(C.CLOSE_RADIUS)
    tu = seg["tanpa_udara"].astype(np.uint8)
    dil = cv2.dilate(tu, se) > 0
    clo = (cv2.erode(dil.astype(np.uint8), se) > 0) & seg["kotak"]
    kp = _komponen_paru(seg)
    _kartu("Masker kandidat paru: potongan-potongan, kadang paru terbelah oleh bayangan iga.",
           f"Closing = dilasi (perlebar) lalu erosi (kikis) dengan lingkaran r = {C.CLOSE_RADIUS}. Lalu tiap potongan: luas, pusat massa (x, y).",
           f"Buang potongan < {C.MIN_LUNG_FRACTION:.0%} citra atau pusat y di luar {C.LUNG_Y_RANGE[0]:.0%}–{C.LUNG_Y_RANGE[1]:.0%}. "
           "Dari sisanya: <b>terbesar</b> di kiri garis tengah = paru kanan, terbesar di kanan = paru kiri.",
           f"Masker 2 potongan ({f(int(seg['dua_terbesar'].sum()), 0)} piksel).")
    _cek(bool(np.array_equal(clo, seg["tersambung"])), "dilasi lalu erosi manual = cv2.MORPH_CLOSE di pipeline")
    _step(1, "Elemen penstruktur (structuring element) = 'kuas' lingkaran")
    e1, e2 = st.columns([1, 1.3])
    with e1:
        fig, axs = _fig(2, 5, 2.6)
        _heat(axs[0], _lingkaran(C.ERODE_RADIUS), "Blues", "d", 6, 0, 1)
        axs[0].set_title(f"r = {C.ERODE_RADIUS} ({2 * C.ERODE_RADIUS + 1}×{2 * C.ERODE_RADIUS + 1}), erosi bab 6")
        _heat(axs[1], se, "Blues", "d", 4.5, 0, 1)
        axs[1].set_title(f"r = {C.CLOSE_RADIUS} ({2 * C.CLOSE_RADIUS + 1}×{2 * C.CLOSE_RADIUS + 1}), closing")
        _show(fig)
    e2.code("dilasi(x, y) = MAKS masker di bawah kuas yang berpusat di (x, y)  → 1 bila ADA satu saja 1\n"
            "erosi(x, y)  = MIN  masker di bawah kuas                         → 1 bila SEMUA 1\n"
            "closing      = erosi(dilasi(masker))\n"
            "               celah < 2r ditutup oleh dilasi, lalu erosi mengembalikan tepi luar", language=None)
    ys, xs_ = np.nonzero(se)
    r = C.CLOSE_RADIUS
    yy, xx = np.clip(Y + ys - r, 0, N - 1), np.clip(X + xs_ - r, 0, N - 1)
    e2.code(f"di titik ({X}, {Y}): kuas berisi {len(ys)} piksel\n"
            f"dilasi = maks dari {len(ys)} nilai kandidat = {int(tu[yy, xx].max())}   (input di titik = {int(tu[Y, X])})\n"
            f"erosi  = min dari {len(ys)} nilai hasil dilasi = {int(dil[yy, xx].min())}   → closing = {int(clo[Y, X])}", language=None)
    _step(2, "Dilasi → erosi, langkah demi langkah")
    d1, d2, d3, d4 = st.columns(4)
    c.H.klik(d1, c.H.titik(_rgb(seg["tanpa_udara"], True), X, Y), caption="kandidat paru", width="stretch")
    c.H.klik(d2, c.H.titik(_rgb(dil, True), X, Y), caption=f"sesudah dilasi r = {r} (lebih gemuk)", width="stretch")
    c.H.klik(d3, c.H.titik(_rgb(clo, True), X, Y), caption="sesudah erosi = closing", width="stretch")
    tambah = clo & ~seg["tanpa_udara"].astype(bool)
    im = _warnai(np.zeros((N, N), np.uint8), [(seg["tanpa_udara"], (200, 205, 225)), (tambah, (61, 90, 254))], 1.0)
    c.H.klik(d4, c.H.titik(im, X, Y), caption=f"biru = celah yang ditutup ({f(int(tambah.sum()), 0)} px)", width="stretch")
    z1, z2 = st.columns(2)
    z1.image(_zoom(seg["tanpa_udara"], X, Y, 40, 6, True), caption="zoom 40×40 sebelum closing", width="stretch")
    z2.image(_zoom(clo, X, Y, 40, 6, True), caption="zoom 40×40 sesudah closing", width="stretch")
    _step(3, "Beri nomor potongan, nilai setiap potongan, pilih 2")
    warna_k = {}
    for k in kp["tabel"]["no"]:
        warna_k[int(k)] = (110, 110, 120)
    for s, k in kp["pilih"].items():
        warna_k[k] = KANAN if s == "kanan" else KIRI
    lab_im = _pilih_label(kp["labc"], warna_k, c.hl, kp["pusat"])
    mid2 = seg["toraks"]["garis_tengah"] * 2
    lab_im[:, max(0, mid2 - 1):mid2 + 1] = (90, 230, 140)
    b1, b2 = st.columns([1, 1.5])
    b1.image(lab_im, caption="biru = paru kanan, jingga = paru kiri, abu = dibuang, hijau = garis tengah", width="stretch")
    b2.dataframe(kp["tabel"], hide_index=True, width="stretch", height=330)
    _why("Konvensi foto PA: pasien menghadap kamera, jadi paru KANAN pasien tampil di KIRI gambar. "
         "Potongan kecil (sisa usus, trakea, bayangan) dan potongan di leher/perut (pusat y di luar 15–85%) bukan paru.")


# ================================================================ BAB 8 · ISI LUBANG & QC
def bab_qc(c) -> None:
    f, pc, seg = c.f, c.pc, c.seg
    X, Y = c.X, c.Y
    st.subheader("Isi lubang dan kontrol kualitas (QC)")
    kp = _komponen_paru(seg)
    lubang = {}
    for s in ("kanan", "kiri"):
        k = kp["pilih"].get(s)
        lubang[s] = (seg[s] & ~(kp["labc"] == k)) if k else np.zeros((N, N), bool)
    nl = int(lubang["kanan"].sum() + lubang["kiri"].sum())
    luas = seg["luas_paru"]
    _kartu("2 potongan terpilih (paru kanan dan kiri), kadang berlubang.",
           "Lubang = daerah 0 yang dikelilingi 1 dan tidak tersambung ke tepi citra. Lalu jumlah paru dan luas total / luas citra.",
           f"Lubang diisi menjadi 1. QC lolos bila ada 2 paru DAN luas {C.LUNG_AREA_RANGE[0]:.0%}–{C.LUNG_AREA_RANGE[1]:.0%} citra; gagal → citra tidak dipakai melatih/menilai.",
           f"Masker paru akhir: kanan {f(int(seg['kanan'].sum()), 0)} px, kiri {f(int(seg['kiri'].sum()), 0)} px. QC: <b>{'lolos' if seg['ok'] else 'gagal'}</b>.")
    _step(1, "Isi lubang")
    a1, a2, a3 = st.columns(3)
    im = _warnai(np.zeros((N, N), np.uint8), [(seg["dua_terbesar"], (200, 205, 225)), (lubang["kanan"] | lubang["kiri"], (232, 64, 127))], 1.0)
    c.H.klik(a1, c.H.titik(im, X, Y), caption=f"pink = lubang yang diisi ({f(nl, 0)} px)", width="stretch")
    a2.image(_warnai(c.rs, [(lubang["kanan"] | lubang["kiri"], (232, 64, 127))], .6), caption="lubang di atas citra resize: biasanya bercak terang", width="stretch")
    a3.image(_warnai(c.rs, [(seg["kanan"], KANAN), (seg["kiri"], KIRI)], .55), caption="masker akhir", width="stretch")
    _why("Bercak TB (infiltrat, konsolidasi) lebih terang dari paru sehat, jadi Otsu menganggapnya 'bukan gelap' dan muncul sebagai lubang. "
         "Kalau lubang tidak diisi, justru bagian yang sakit tidak ikut dihitung fiturnya. Dengan diisi, median dan std paru naik → model melihat penyakitnya.")
    _step(2, "QC: dua aturan sederhana")
    rows = [{"aturan": "jumlah paru = 2", "nilai rontgen ini": str(seg["n_komponen"]["paru"]), "lolos?": "ya" if seg["n_komponen"]["paru"] == 2 else "TIDAK"},
            {"aturan": f"luas paru {C.LUNG_AREA_RANGE[0]:.0%}–{C.LUNG_AREA_RANGE[1]:.0%} citra",
             "nilai rontgen ini": f"{f(int(seg['paru'].sum()), 0)} / {f(N * N, 0)} = {pc(luas)}",
             "lolos?": "ya" if C.LUNG_AREA_RANGE[0] <= luas <= C.LUNG_AREA_RANGE[1] else "TIDAK"}]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    (st.success if seg["ok"] else st.error)(f"Keputusan QC: {'LOLOS' if seg['ok'] else 'GAGAL (' + seg['alasan'] + ')'}")
    st.markdown("**QC di seluruh dataset** (apakah kegagalan berat sebelah ke satu kelas?)")
    st.dataframe(pd.DataFrame(c.R["tahap2"]), hide_index=True, width="stretch")
    _why("Kalau segmentasi lebih sering gagal di TB daripada Normal, membuang citra gagal bisa membuat model terlihat lebih baik dari sebenarnya. "
         "Karena itu persentase berhasil dilaporkan per kelas.")
    _step(3, "Ringkasan seluruh segmentasi untuk rontgen ini")
    nk = seg["n_komponen"]
    fig, (ax,) = _fig(1, 9, 2.4)
    nm = ["gelap\n(Otsu 2)", "dikupas +\nudara luar", "kandidat", "closing", "2 terbesar", "paru akhir"]
    vv = [seg["gelap"].sum(), seg["udara"].sum(), seg["tanpa_udara"].sum(), seg["tersambung"].sum(), seg["dua_terbesar"].sum(), seg["paru"].sum()]
    ax.bar(nm, vv, color=[NBLUE, PINK, GOOD, "#40c8c8", WARN, UNGU])
    for i, v_ in enumerate(vv):
        ax.text(i, v_, f(int(v_), 0), ha="center", va="bottom", color=FG, fontsize=8)
    ax.set_ylabel("jumlah piksel = 1")
    _show(fig)
    st.caption(f"Jumlah potongan: tanpa Gaussian {nk['tanpa_halus']} → gelap {nk['gelap']} → udara luar dibuang {nk['udara']} → kandidat {nk['kandidat']} → paru {nk['paru']}.")


# ================================================================ BAB 9 · FITUR
def bab_fitur(c) -> None:
    f, seg, ex = c.f, c.seg, c.ex
    X, Y = c.X, c.Y
    st.subheader("12 fitur, dihitung satu per satu")
    if not ex:
        st.warning("Fitur tidak bisa dihitung: paru kanan atau kiri tidak ditemukan.")
        return
    F = c.r["fitur"]
    mu, sd = ex["mu_toraks"], ex["sd_toraks"]
    kotak = seg["kotak"]
    _kartu("Citra <b>resize</b> (kecerahan asli, bukan CLAHE) + masker paru kanan & kiri + kotak toraks.",
           "z-score relatif toraks, median, simpangan baku, homogenitas GLCM, kekasaran lokal persentil 90, luas, asimetri.",
           "Tidak ada keputusan di sini: fitur hanya <b>mengukur</b>. Keputusan diambil model (bab 10) dari 12 angka ini.",
           "Vektor 12 angka → model.")
    _step(1, "Patokan: rata-rata dan simpangan baku kotak toraks rontgen ini sendiri")
    vk = c.rs[kotak].astype(np.float64)
    z2, mu2, sd2 = zscore_toraks(c.rs, kotak)
    st.code(f"piksel kotak toraks: n = {f(vk.size, 0)}\n"
            f"rata2_toraks = Σ piksel / n = {f(vk.sum(), 0)} / {f(vk.size, 0)} = {f(mu, 3)}\n"
            f"sd_toraks    = √(Σ (piksel − rata2)² / n) = {f(sd, 3)}\n"
            f"z(x, y) = (piksel − {f(mu, 2)}) / {f(sd, 2)}     di titik ({X}, {Y}): ({c.rs[Y, X]} − {f(mu, 2)}) / {f(sd, 2)} = {f((c.rs[Y, X] - mu) / sd, 3)}", language=None)
    _cek(abs(mu2 - mu) < 1e-9 and abs(sd2 - sd) < 1e-9, "zscore_toraks() dihitung ulang = nilai pipeline")
    _why("Foto dari rumah sakit berbeda bisa lebih terang atau gelap seluruhnya. Dengan membandingkan paru dengan tubuhnya sendiri, "
         "pengaruh itu hilang; yang tersisa: apakah paru lebih putih <i>daripada tubuhnya</i> (tanda bercak/opasitas).")
    side = st.radio("Paru yang dibedah", ["kanan", "kiri"], horizontal=True, key="bl_fitur_sisi",
                    format_func=lambda s: f"paru {s} ({'kiri' if s == 'kanan' else 'kanan'} gambar)")
    reg = seg[side]
    zv = ex["z"][reg]
    n = int(reg.sum())
    _step(2, f"median_{side} = nilai tengah z di paru {side}")
    srt = np.sort(zv)
    a1, a2 = st.columns([1.4, 1])
    with a1:
        fig, (ax,) = _fig(1, 6, 2.6)
        ax.hist(zv, bins=60, color=NBLUE)
        ax.axvline(F[f"{side}_median"], color=PINK, lw=2, label=f"median = {f(F[side + '_median'], 3)}")
        ax.axvline(0, color=ABU, ls="--", lw=1, label="0 = rata-rata toraks")
        ax.set_xlabel("z")
        ax.set_title(f"sebaran z di {f(n, 0)} piksel paru {side}")
        _leg(ax)
        _show(fig)
    a2.code(f"n = {f(n, 0)} piksel, diurutkan kecil → besar\n"
            + (f"n ganjil → median = nilai ke-{(n + 1) // 2} = {f(srt[n // 2], 4)}" if n % 2 else
               f"n genap → median = (nilai ke-{n // 2} + ke-{n // 2 + 1}) / 2\n       = ({f(srt[n // 2 - 1], 4)} + {f(srt[n // 2], 4)}) / 2 = {f((srt[n // 2 - 1] + srt[n // 2]) / 2, 4)}")
            + f"\npipeline: {f(F[side + '_median'], 4)}", language=None)
    a2.caption("Median dipakai (bukan rata-rata) supaya beberapa piksel ekstrem (tulang iga, tepi) tidak menggeser nilainya.")
    _step(3, f"std_{side} = simpangan baku kecerahan (0–255)")
    pv = c.rs[reg].astype(np.float64)
    st.code(f"rata-rata = {f(pv.mean(), 3)}\nstd = √(Σ (piksel − rata-rata)² / n) = √({f(((pv - pv.mean()) ** 2).sum(), 0)} / {f(n, 0)}) = {f(pv.std(), 4)}"
            f"     pipeline: {f(F[side + '_std'], 4)}", language=None)
    _step(4, f"glcm_homogen_{side}: seberapa mirip piksel dengan tetangganya")
    st.markdown(f"GLCM (Gray-Level Co-occurrence Matrix) menghitung **berapa kali level i bertetangga dengan level j**. Kecerahan dikuantisasi dulu: "
                f"level = piksel // 8 → {C.GLCM_LEVELS} level. Tetangga jarak 1 px di 4 arah (0°, 45°, 90°, 135°), hanya pasangan yang **keduanya** di dalam paru.")
    p6 = c.rs[max(0, Y - 3):Y + 3, max(0, X - 3):X + 3]
    g1, g2 = st.columns(2)
    g1.caption(f"piksel resize 6×6 di sekitar ({X}, {Y})")
    g1.dataframe(pd.DataFrame(p6), width="stretch")
    g2.caption("→ level = piksel // 8")
    g2.dataframe(pd.DataFrame(p6 // 8), width="stretch")
    _, Pm = glcm_region(c.rs, reg)
    L = Pm.shape[0]
    ii, jj = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    Wt = 1 / (1 + (ii - jj) ** 2)
    fig, axs = _fig(3, 11, 3.6)
    nz = np.where(Pm.sum(0) + Pm.sum(1) > 0)[0]
    s0, s1 = (nz.min(), nz.max() + 1) if len(nz) else (0, L)
    _heat(axs[0], np.log10(Pm[s0:s1, s0:s1] + 1e-6), "magma")
    axs[0].set_title(f"P(i, j) (log), level {s0}–{s1 - 1}\ndiagonal = tetangga sama")
    _heat(axs[1], Wt[s0:s1, s0:s1], "viridis")
    axs[1].set_title("bobot 1 / (1 + (i − j)²)\n1 di diagonal, cepat turun")
    _heat(axs[2], (Pm * Wt)[s0:s1, s0:s1], "magma")
    axs[2].set_title(f"P × bobot, jumlah = {f(float((Pm * Wt).sum()), 4)}")
    _show(fig)
    diag = float(np.trace(Pm))
    st.code(f"homogenitas = Σᵢ Σⱼ P(i, j) / (1 + (i − j)²) = {f(float((Pm * Wt).sum()), 4)}    pipeline: {f(F[side + '_glcm_homogen'], 4)}\n"
            f"{f(100 * diag, 1)}% pasangan bertetangga punya level SAMA (diagonal, bobot 1); "
            f"pasangan beda 1 level berbobot 0,5; beda 2 → 0,2; beda 3 → 0,1", language=None)
    with st.expander("Contoh GLCM kecil yang bisa dihitung tangan (4×4, 4 level, arah 0°)"):
        mat = (c.rs[Y:Y + 4, X:X + 4] // 64).astype(int)
        if mat.shape == (4, 4):
            gm = glcm_manual(mat, 4)
            k1, k2, k3 = st.columns(3)
            k1.caption("level = piksel // 64")
            k1.dataframe(pd.DataFrame(mat), width="stretch")
            k2.caption("G: hitung pasangan (kiri, kanan), simetris")
            k2.dataframe(pd.DataFrame(gm["G"]), width="stretch")
            k3.caption("P = G / jumlah")
            k3.dataframe(pd.DataFrame(gm["P"]).round(3), width="stretch")
            st.code("pasangan mendatar: " + ", ".join(f"({mat[y_, x_]},{mat[y_, x_ + 1]})" for y_ in range(4) for x_ in range(3))
                    + f"\nhomogenitas = {f(gm['glcm_homogen'], 4)}, kontras = Σ (i−j)²·P = {f(gm['glcm_kontras'], 4)}", language=None)
    _step(5, f"kasar_lokal_{side}: bercak kecil membuat jendela 7×7 belang")
    kas = peta_kasar(c.rs, sd)
    kv = kas[reg]
    b1, b2 = st.columns([1, 1.3])
    kk = np.clip(kas / 2.5, 0, 1)
    km = (np.dstack([kk, kk ** 2, .2 * (1 - kk)]) * 255).astype(np.uint8)
    km[~reg] = (c.rs[~reg] * .3).astype(np.uint8)[:, None]
    c.H.klik(b1, c.H.titik(km, X, Y), caption=f"peta std 7×7 / sd_toraks di paru {side}", width="stretch")
    with b2:
        fig, (ax,) = _fig(1, 5.5, 2.5)
        ax.hist(kv, bins=60, color=WARN)
        ax.axvline(F[f"{side}_kasar_lokal"], color=PINK, lw=2, label=f"persentil 90 = {f(F[side + '_kasar_lokal'], 3)}")
        _leg(ax)
        ax.set_title("90% piksel paru di kiri garis pink")
        _show(fig)
        w7 = c.rs[max(0, Y - 3):Y + 4, max(0, X - 3):X + 4].astype(np.float64)
        st.code(f"di ({X}, {Y}): std 7×7 = √(E[x²] − E[x]²) = {f(w7.std(), 3)}  / sd_toraks {f(sd, 2)} = {f(w7.std() / sd, 4)}\n"
                f"kasar_lokal = persentil 90 dari {f(n, 0)} nilai = {f(float(np.percentile(kv, 90)), 4)}", language=None)
    _step(6, f"luas_{side} dan asimetri")
    st.code(f"luas_kanan = piksel paru kanan / piksel kotak = {f(int(seg['kanan'].sum()), 0)} / {f(int(kotak.sum()), 0)} = {f(F['kanan_luas'], 4)}\n"
            f"luas_kiri  = {f(int(seg['kiri'].sum()), 0)} / {f(int(kotak.sum()), 0)} = {f(F['kiri_luas'], 4)}\n"
            f"asim_luas   = |{f(F['kanan_luas'], 4)} − {f(F['kiri_luas'], 4)}| = {f(F['asim_luas'], 4)}\n"
            f"asim_median = |{f(F['kanan_median'], 4)} − ({f(F['kiri_median'], 4)})| = {f(F['asim_median'], 4)}", language=None)
    _step(7, "Di mana rontgen ini dibanding TB dan Normal data latih?")
    STT = c.STAT.set_index("fitur")
    fig, axs = _fig(4, 12, 6.6, rows=3)
    for ax, k in zip(axs, FEATURE_NAMES):
        stats = [{"label": nm, "whislo": STT.loc[k, f"{nm}_p5"], "q1": STT.loc[k, f"{nm}_q1"], "med": STT.loc[k, f"{nm}_median"],
                  "q3": STT.loc[k, f"{nm}_q3"], "whishi": STT.loc[k, f"{nm}_p95"], "fliers": []} for nm in ("Normal", "TB")]
        bp = ax.bxp(stats, orientation="horizontal", showfliers=False, patch_artist=True, widths=.55)
        for patch, col in zip(bp["boxes"], (NBLUE, PINK)):
            patch.set_facecolor(col)
            patch.set_alpha(.7)
        for part in ("whiskers", "caps", "medians"):
            for ln in bp[part]:
                ln.set_color(FG)
        ax.axvline(F[k], color="#ffffff", lw=2)
        ax.set_title(f"{k}  (AUC 1 fitur {f(STT.loc[k, 'auc_satu_fitur'], 2)})", fontsize=8)
    _show(fig)
    st.caption("Kotak = kuartil 1–3, garis = persentil 5–95 data latih; garis putih = rontgen ini. AUC 1 fitur jauh dari 0,5 = fitur itu sendiri sudah memisahkan.")
    _kode([zscore_toraks, glcm_region, peta_kasar])


# ================================================================ BAB 10 · LOGISTIC REGRESSION
def bab_lr(c) -> None:
    f, pc = c.f, c.pc
    P = c.P
    st.subheader("Logistic regression: dari 12 angka ke satu peluang, dan bagaimana bobotnya dipelajari")
    if P is None:
        st.warning("Tidak ada prediksi: segmentasi gagal.")
        return
    tab = pd.DataFrame(P["tabel"])
    _kartu("Vektor 12 fitur rontgen ini + rata-rata & sd tiap fitur dari data latih + 12 bobot w dan intercept b (hasil latihan).",
           "x′ = (x − rata2) / sd → s = b + Σ w·x′ → p = 1 / (1 + e^(−s)).",
           f"p ≥ threshold {f(c.THR)} → <b>TB</b> (ŷ = 1), selain itu Normal (ŷ = 0). Rontgen ini: p = {f(P['p'], 4)} → <b>{P['keputusan']}</b>.",
           "Satu peluang dan satu keputusan.")
    _step(1, "Standardisasi: semua fitur dibuat berskala sama")
    st.dataframe(tab[["fitur", "x", "rata2_latih", "sd_latih", "x_std"]].rename(columns={"x_std": "x′ = (x − rata2)/sd"}).round(4), hide_index=True, width="stretch")
    _why("Fitur punya satuan berbeda (std ±20, luas ±0,1). Tanpa standardisasi, bobot tidak bisa dibandingkan dan regularisasi menghukum fitur secara tidak adil. "
         "Rata-rata dan sd diambil HANYA dari data latih supaya informasi data uji tidak bocor.")
    _step(2, "Skor linear s = b + Σ wⱼ·x′ⱼ (air terjun kontribusi)")
    t2 = tab.reindex(tab["kontribusi"].abs().sort_values(ascending=False).index)
    fig, (ax,) = _fig(1, 10, 3.4)
    run = P["intercept"]
    xs_lab = ["b"]
    ax.bar(0, run, color=ABU)
    for i, rw in enumerate(t2.itertuples(), start=1):
        ax.bar(i, rw.kontribusi, bottom=run, color=PINK if rw.kontribusi > 0 else NBLUE)
        run += rw.kontribusi
        xs_lab.append(rw.fitur.replace("_", "\n", 1))
    ax.bar(len(xs_lab), run, color=WARN)
    xs_lab.append("s")
    ax.axhline(0, color=ABU, lw=.8)
    ax.margins(y=.12)
    ax.set_xticks(range(len(xs_lab)), xs_lab, fontsize=6.5)
    ax.set_ylabel("skor kumulatif")
    ax.set_title(f"mulai dari b = {f(P['intercept'], 3)}, tiap fitur menambah w·x′ (pink = ke TB, biru = ke Normal), akhir s = {f(P['s'], 3)}")
    _show(fig)
    st.dataframe(t2[["fitur", "x_std", "bobot", "kontribusi"]].rename(columns={"x_std": "x′", "kontribusi": "w·x′"}).round(4), hide_index=True, width="stretch")
    _step(3, "Sigmoid: skor → peluang 0–1")
    a1, a2 = st.columns([1.3, 1])
    with a1:
        fig, (ax,) = _fig(1, 6, 2.8)
        ss = np.linspace(-8, 8, 300)
        ax.plot(ss, 1 / (1 + np.exp(-ss)), color="#7d8fff", lw=2)
        ax.axhline(c.THR, color=WARN, ls="--", label=f"threshold {f(c.THR)}")
        ax.axvline(np.log(c.THR / (1 - c.THR)), color=WARN, ls=":", lw=1, label=f"s batas = ln(t/(1−t)) = {f(np.log(c.THR / (1 - c.THR)), 3)}")
        ax.scatter([np.clip(P["s"], -8, 8)], [P["p"]], color=PINK if P["keputusan"] == "TB" else NBLUE, s=60, zorder=3, label="rontgen ini")
        ax.set_xlabel("s")
        ax.set_ylabel("p")
        _leg(ax)
        _show(fig)
    a2.code(f"p = 1 / (1 + e^(−s))\n  = 1 / (1 + e^(−({f(P['s'], 4)})))\n  = 1 / (1 + {f(float(np.exp(-P['s'])), 4)})\n  = {f(P['p'], 4)}\n"
            f"scikit-learn predict_proba: {f(P['p_sklearn'], 4)}\n\n"
            f"keputusan: {f(P['p'], 4)} {'≥' if P['p'] >= c.THR else '<'} {f(c.THR, 4)} → {P['keputusan']}\n"
            f"(setara: s {'≥' if P['p'] >= c.THR else '<'} {f(np.log(c.THR / (1 - c.THR)), 3)})", language=None)
    path = c.HASIL / "semua_citra.csv"
    if not path.exists():
        return
    gd = _latih_gd(str(path))
    lr = c.model["lr"]
    _step(4, "Latihan: mencari w dan b yang membuat log-loss sekecil mungkin")
    st.code(f"data latih: n = {f(gd['n'], 0)} ({f(gd['n1'], 0)} TB, {f(gd['n0'], 0)} Normal)\n"
            f"bobot kelas (balanced): TB = n / (2·n_TB) = {f(gd['cw1'], 3)}, Normal = n / (2·n_Normal) = {f(gd['cw0'], 3)}\n"
            f"rugi  L(w, b) = Σᵢ bobot_kelasᵢ · −[yᵢ ln pᵢ + (1 − yᵢ) ln(1 − pᵢ)]  +  ‖w‖² / (2C),   C = {C.LR_C}\n"
            f"gradien ∂L/∂wⱼ = Σᵢ bobot_kelasᵢ·(pᵢ − yᵢ)·x′ᵢⱼ + wⱼ/C      ∂L/∂b = Σᵢ bobot_kelasᵢ·(pᵢ − yᵢ)\n"
            f"langkah  w ← w − η·∂L/∂w / n,  η = {gd['eta']}, diulang {gd['iters']} kali (scikit-learn memakai lbfgs: lebih cepat, tujuan sama)", language=None)
    st.markdown(f"**Iterasi 0:** w = 0, b = 0 → semua p = 0,5. Rugi rata-rata = ln 2 = {f(np.log(2), 4)}. "
                f"Gradien b = {f(gd['g0b'], 4)} (nol karena bobot kelas membuat TB dan Normal seimbang). Gradien awal tiap fitur menunjukkan arah pertama:")
    g0 = pd.DataFrame({"fitur": FEATURE_NAMES, "gradien awal ∂L/∂w / n": gd["g0w"].round(4),
                       "arah langkah pertama": ["w naik (ke TB)" if g < 0 else "w turun (ke Normal)" for g in gd["g0w"]]})
    st.dataframe(g0, hide_index=True, width="stretch")
    b1, b2 = st.columns(2)
    with b1:
        it, ls = zip(*gd["loss"])
        fig, (ax,) = _fig(1, 5, 2.8)
        ax.plot(it, ls, color=PINK, lw=2)
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xlim(0, it[-1])
        ax.set_xlabel("iterasi")
        ax.set_ylabel("rugi rata-rata")
        ax.set_title("rugi turun lalu mendatar = konvergen")
        _show(fig)
    with b2:
        it2 = [a for a, _ in gd["hw"]]
        Wh = np.array([w for _, w in gd["hw"]])
        fig, (ax,) = _fig(1, 5, 2.8)
        top = np.argsort(-np.abs(lr.coef_[0]))[:5]
        cmap = plt.get_cmap("tab10")
        for j_, j in enumerate(top):
            ax.plot(it2, Wh[:, j], color=cmap(j_), lw=1.5, label=FEATURE_NAMES[j])
            ax.axhline(lr.coef_[0][j], color=cmap(j_), ls=":", lw=.8)
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xlim(0, it2[-1])
        ax.set_xlabel("iterasi")
        ax.set_title("5 bobot terbesar (titik-titik = hasil scikit-learn)")
        _leg(ax)
        _show(fig)
    cmp = pd.DataFrame({"fitur": FEATURE_NAMES + ["intercept b"], "gradient descent (tangan)": list(gd["w"].round(4)) + [round(gd["b"], 4)],
                        "scikit-learn (model.pkl)": list(lr.coef_[0].round(4)) + [round(float(lr.intercept_[0]), 4)]})
    cmp["beda"] = (cmp["gradient descent (tangan)"] - cmp["scikit-learn (model.pkl)"]).abs().round(4)
    st.dataframe(cmp, hide_index=True, width="stretch")
    _cek(float(cmp["beda"].max()) < 0.01, f"bobot hasil gradient descent ≈ bobot model (beda maks {f(float(cmp['beda'].max()), 4)})")
    _step(5, "Memilih threshold di data LATIH (target sensitivitas 90%)")
    pl = skor(c.model, gd["X"])
    y = gd["y"]
    tbs = np.sort(pl[y == 1])
    k = int(np.floor((1 - C.TARGET_SENSITIVITY) * len(tbs)))
    thr2 = threshold_sensitivitas(y, pl)
    d1, d2 = st.columns(2)
    with d1:
        fig, (ax,) = _fig(1, 5, 2.8)
        ax.plot(np.arange(len(tbs)), tbs, color=PINK, lw=2, label="skor TB latih, diurutkan")
        ax.axvline(k, color=WARN, ls="--", label=f"k = floor(0,10 × {len(tbs)}) = {k}")
        ax.axhline(thr2, color=WARN, ls=":", label=f"threshold = skor ke-{k} = {f(thr2, 4)}")
        ax.set_xlabel("urutan TB")
        ax.set_ylabel("skor")
        _leg(ax)
        _show(fig)
    with d2:
        fig, (ax,) = _fig(1, 5, 2.8)
        bins = np.linspace(0, 1, 41)
        ax.hist(pl[y == 0], bins, color=NBLUE, alpha=.7, label="Normal latih")
        ax.hist(pl[y == 1], bins, color=PINK, alpha=.7, label="TB latih")
        ax.axvline(thr2, color=WARN, ls="--", label="threshold")
        ax.axvline(P["p"], color="#ffffff", lw=1.5, label="rontgen ini")
        ax.set_xlabel("skor")
        _leg(ax)
        _show(fig)
    st.markdown(f"Dari {len(tbs)} TB latih, {k} skor terendah boleh terlewat ({f(100 * k / len(tbs), 1)}%). Skor TB ke-{k} (mulai 0) menjadi threshold: "
                f"semua TB dengan skor ≥ itu tertangkap → sensitivitas latih {pc((pl[y == 1] >= thr2).mean())}, spesifisitas latih {pc((pl[y == 0] < thr2).mean())}.")
    _cek(abs(thr2 - c.THR) < 1e-12, f"threshold hitungan ulang {f(thr2, 6)} = threshold model {f(c.THR, 6)}")
    _why("Untuk skrining TB, melewatkan pasien TB (FN) lebih berbahaya daripada salah curiga (FP), karena FP masih dicek ulang dengan tes dahak. "
         "Karena itu threshold dipilih untuk menangkap ≥ 90% TB, bukan 0,5. Dipilih di data latih supaya data uji tetap jujur.")


# ================================================================ BAB 11 · EVALUASI
def bab_eval(c) -> None:
    f, pc = c.f, c.pc
    sk = c.SKOR
    y = (sk["kelas"] == "TB").astype(int).to_numpy()
    s = sk["skor"].to_numpy()
    st.subheader("Evaluasi: seberapa bagus model pada data yang belum pernah dilihat")
    cm = confusion(y, s, c.THR)
    _kartu(f"Skor {len(sk)} citra uji (hasil/5_evaluasi/skor_uji.csv) + label aslinya.",
           "Confusion matrix pada threshold; AUC dari semua pasangan TB–Normal; selang 95% dengan bootstrap.",
           f"Setiap citra uji: skor ≥ {f(c.THR)} → diprediksi TB. Dibanding label → TP / FN / TN / FP.",
           f"AUC {f(auc_rank(y, s))}, sensitivitas {pc(cm['sensitivitas'])}, spesifisitas {pc(cm['spesifisitas'])}.")
    me = sk[sk["file"] == c.nama]
    if len(me):
        rw = me.iloc[0]
        stt = rw.get("status", "")
        arti = {"TP": "TB dan diprediksi TB (benar)", "FN": "TB tetapi diprediksi Normal (terlewat)", "TN": "Normal dan diprediksi Normal (benar)",
                "FP": "Normal tetapi diprediksi TB (alarm palsu)"}.get(stt, "")
        st.info(f"Rontgen ini termasuk data uji: skor {f(rw['skor'], 4)}, label {rw['kelas']} → **{stt}** ({arti}).")
    _step(1, "Confusion matrix → akurasi, sensitivitas, spesifisitas")
    a1, a2 = st.columns([1, 1.3])
    with a1:
        fig, (ax,) = _fig(1, 3.6, 3.2)
        M = np.array([[cm["TP"], cm["FN"]], [cm["FP"], cm["TN"]]])
        ax.imshow([[1, 0], [0, 1]], cmap="RdYlGn", vmin=-1.5, vmax=2, alpha=.5)
        for (i, j), v_ in np.ndenumerate(M):
            ax.text(j, i, f"{['TP', 'FN', 'FP', 'TN'][i * 2 + j]}\n{v_}", ha="center", va="center", color="white", fontsize=12, fontweight="bold")
        ax.set_xticks([0, 1], ["prediksi TB", "prediksi Normal"])
        ax.set_yticks([0, 1], ["TB asli", "Normal asli"])
        _show(fig)
    n = len(y)
    a2.code(f"akurasi      = (TP + TN) / n   = ({cm['TP']} + {cm['TN']}) / {n} = {pc(cm['akurasi'])}\n"
            f"sensitivitas = TP / (TP + FN)  = {cm['TP']} / {cm['TP'] + cm['FN']} = {pc(cm['sensitivitas'])}   ← TB tertangkap\n"
            f"spesifisitas = TN / (TN + FP)  = {cm['TN']} / {cm['TN'] + cm['FP']} = {pc(cm['spesifisitas'])}   ← Normal benar\n"
            f"pembanding 'selalu Normal': akurasi {pc((y == 0).mean())}, sensitivitas 0%", language=None)
    _step(2, "AUC dengan tangan: bandingkan semua pasangan TB–Normal (contoh 4 × 4)")
    rng = np.random.default_rng(7)
    stb = np.sort(rng.choice(s[y == 1], 4, replace=False))[::-1].round(3)
    snr = np.sort(rng.choice(s[y == 0], 4, replace=False))[::-1].round(3)
    ap = auc_pasangan(stb, snr)
    Mx = np.array([v_ for _, _, v_ in ap["pasangan"]]).reshape(4, 4)
    b1, b2 = st.columns([1.2, 1])
    b1.dataframe(pd.DataFrame(Mx, index=[f"TB {v_:.3f}" for v_ in stb], columns=[f"Normal {v_:.3f}" for v_ in snr])
                 .style.format("{:.1f}").map(lambda v_: "background-color: rgba(63,211,163,.35)" if v_ == 1 else ("background-color: rgba(232,64,127,.35)" if v_ == 0 else "")),
                 width="stretch")
    yy = np.r_[np.ones(4), np.zeros(4)]
    ss_ = np.r_[stb, snr]
    from scipy.stats import rankdata
    rk = rankdata(ss_)
    b2.code(f"sel = 1 bila skor TB > skor Normal, 0,5 bila sama, 0 bila kalah\n"
            f"AUC = jumlah sel / 16 = {f(Mx.sum(), 1)} / 16 = {f(ap['auc'], 4)}\n\n"
            f"rumus peringkat (Mann-Whitney), hasil sama:\n"
            f"peringkat TB = {', '.join(f'{v_:g}' for v_ in rk[:4])}  (Σ = {f(rk[:4].sum(), 1)})\n"
            f"AUC = (Σ − n₁(n₁+1)/2) / (n₁·n₀) = ({f(rk[:4].sum(), 1)} − 10) / 16 = {f(auc_rank(yy, ss_), 4)}", language=None)
    st.markdown(f"Data uji asli: {int(y.sum())} TB × {int((y == 0).sum())} Normal = {f(int(y.sum()) * int((y == 0).sum()), 0)} pasangan → AUC **{f(auc_rank(y, s), 4)}**. "
                "AUC tidak bergantung threshold: hanya urutan skor yang penting.")
    _step(3, "Selang kepercayaan 95% dengan bootstrap")
    bs = _bootstrap_auc(tuple(y.tolist()), tuple(s.tolist()))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    fig, (ax,) = _fig(1, 9, 2.4)
    ax.hist(bs, bins=40, color=NBLUE)
    ax.axvline(lo, color=WARN, ls="--", label=f"persentil 2,5 = {f(lo)}")
    ax.axvline(hi, color=WARN, ls="--", label=f"persentil 97,5 = {f(hi)}")
    ax.axvline(auc_rank(y, s), color=PINK, lw=2, label=f"AUC asli = {f(auc_rank(y, s))}")
    ax.set_xlabel(f"AUC dari {len(bs)} sampel bootstrap (ambil {n} citra uji secara acak DENGAN pengembalian)")
    _leg(ax)
    _show(fig)
    st.caption(f"Pipeline memakai {C.N_BOOTSTRAP} sampel: CI AUC {f(c.R['tahap5']['ci95']['auc'][0])}–{f(c.R['tahap5']['ci95']['auc'][1])}. "
               "Lebar selang = seberapa yakin kita dengan angka itu, mengingat data uji terbatas.")
    _step(4, "Per sumber: apakah model menyontek asal rumah sakit?")
    st.dataframe(pd.DataFrame(c.R["per_sumber"]), hide_index=True, width="stretch")
    _why("Di dataset ini sebagian sumber hanya punya TB atau hanya Normal. Model bisa saja belajar 'gaya foto rumah sakit X = TB'. "
         "NLM punya kedua kelas; kalau AUC di NLM saja tetap tinggi, model memang melihat paru, bukan ciri rumah sakit.")


# ================================================================ dasar & rumus baku (tampil PALING ATAS tiap bab)
# Urutan sama dengan BAB / daftar fungsi di tampilkan(). Isi: (apa yang mendasari, [rumus LaTeX], arti simbol, sumber baku)
from materi import ALUR_DATA, ALUR_INTI, DASAR, SIMBOL  # noqa: E402  (teks dipakai bersama dengan demo HTML)


def _dasar(i: int) -> None:
    dasar, rumus, simbol, sumber = DASAR[i]
    with st.container(border=True):
        st.markdown(f'<b style="color:#9fb0ff;letter-spacing:.08em">📐 DASAR & RUMUS BAKU</b><br>{dasar}', unsafe_allow_html=True)
        for r_ in rumus:
            st.latex(r_)
        st.markdown(f'<div style="font-size:.85rem;color:#c9cff0">{simbol}<br><span style="color:#9aa5c8">📚 {sumber}</span></div>',
                    unsafe_allow_html=True)


def dasar_kotak(ids: list[int], buka: int = 2) -> None:
    """Kotak DASAR & RUMUS BAKU di atas setiap tab aplikasi (isi sama dengan demo HTML). Sisanya dalam expander."""
    for k, j in enumerate(ids):
        if k < buka:
            _dasar(j)
        else:
            with st.expander(f"📐 Dasar & rumus baku · {BAB[j]}"):
                _dasar(j)


# ================================================================ data yang dipakai, kamus simbol, animasi masking
def alur_data() -> None:
    st.markdown("#### 🔎 Data apa yang dipakai Otsu dan masking?")
    st.markdown(ALUR_INTI, unsafe_allow_html=True)
    langkah = ["I (citra halus)", "Otsu 1 → t₁", "M1 = [I > t₁]", "M2 kotak K", "Otsu 2 (di K) → t₂", "M3 G = [I ≤ t₂] ∧ K",
               "M4–M8: hanya 0/1", "masker paru", "Arya: di I_resize"]
    chip = lambda i, t: (f'<span style="border:1px solid {"#3d5afe" if i <= 5 else "#5d6589"};border-radius:999px;padding:2px 10px;'  # noqa: E731
                         f'color:{"#9fb0ff" if i <= 5 else "#9aa5c8"};font-weight:{700 if i <= 5 else 400}">{t}</span>')
    st.markdown('<div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;font-size:.85rem">'
                + " → ".join(chip(i, t) for i, t in enumerate(langkah)) + "</div>", unsafe_allow_html=True)
    st.caption("Biru = langkah yang masih membaca nilai abu-abu piksel I. Abu-abu = hanya bekerja pada masker 0/1.")
    st.dataframe(pd.DataFrame(ALUR_DATA, columns=["langkah", "data yang masuk", "membaca nilai abu-abu?", "keluaran"]),
                 hide_index=True, width="stretch")


def kamus_simbol() -> None:
    with st.expander(f"📖 Kamus simbol: setiap simbol di rumus Otsu dan masking, cara membacanya, dan artinya ({len(SIMBOL)} simbol)"):
        st.dataframe(pd.DataFrame(SIMBOL, columns=["kelompok", "simbol", "cara baca", "arti"]), hide_index=True, width="stretch",
                     height=min(36 * len(SIMBOL) + 40, 900))


def animasi(c, kunci: str) -> None:
    """Pemutar animasi masking M1–M8 (bingkai sama dengan video MP4 dan animasi di demo HTML)."""
    import time
    import animasi_masking as AM
    st.markdown("#### 🎬 Animasi masking: dari Otsu sampai masker paru")
    st.caption("Setiap adegan menunjukkan data yang dipakai, rumus, dan hasilnya pada rontgen ini. Isinya sama dengan animasi di demo HTML "
               "dan video di hasil/video/.")
    J = AM.jejak(c.pre, c.seg)
    A = AM.adegan(J)
    kode = [a["kode"] for a in A]
    i = st.select_slider("Adegan", options=list(range(len(A))), value=0, format_func=lambda k: kode[k], key=f"an_i_{kunci}_{c.nama}")
    p = 100
    if A[i]["jenis"] != "diam":
        p = st.slider("Kemajuan adegan (%)", 0, 100, 100, key=f"an_p_{kunci}_{c.nama}_{i}")
    layar = st.empty()
    layar.image(AM.bingkai(J, A, i, p / 100, Path(c.nama).stem), width="stretch")
    b1, b2 = st.columns(2)
    if b1.button("▶ Putar semua adegan (±1 menit)", key=f"an_play_{kunci}"):
        for k, a in enumerate(A):
            langkah = [1.0] if a["jenis"] == "diam" else [s_ / 10 for s_ in range(11)]
            for q in langkah:
                layar.image(AM.bingkai(J, A, k, q, Path(c.nama).stem), width="stretch")
                time.sleep(0.05)
            time.sleep(2.5)
    if b2.button("🎬 Buat video MP4 rontgen ini", key=f"an_mp4_{kunci}"):
        with st.spinner("Membuat video…"):
            data, jenis = AM.mp4_bytes(AM.bingkai_semua(J, Path(c.nama).stem))
        if data is None:
            st.error("Video tidak bisa dibuat di komputer ini.")
        else:
            if jenis == "h264":
                st.video(data, format="video/mp4")
            else:
                st.info("ffmpeg tidak ditemukan, jadi video memakai codec mp4v: tidak bisa diputar di browser, tetapi bisa di VLC, "
                        "Windows Media Player, dan PowerPoint. Untuk H.264: pip install imageio-ffmpeg.")
            st.download_button("⬇ Unduh MP4", data, file_name=f"masking_{Path(c.nama).stem}.mp4", mime="video/mp4", key=f"an_dl_{kunci}")
    jadi = Path(c.HASIL) / "video" / f"masking_{Path(c.nama).stem}.mp4"
    if jadi.exists():
        with st.expander(f"Video siap pakai: {jadi.name}"):
            st.video(str(jadi))


def galeri_langkah(c, kunci: str) -> None:
    """Ilustrasi semua adegan sekaligus (sama dengan demo HTML dan poster PNG di hasil/video/)."""
    import animasi_masking as AM
    st.markdown("#### 🖼️ Ilustrasi semua langkah sekaligus (rontgen ini)")
    J = AM.jejak(c.pre, c.seg)
    A = AM.adegan(J)
    for mulai in range(0, len(A), 5):
        kol = st.columns(5)
        for k, a in zip(kol, A[mulai:mulai + 5]):
            k.image(AM._citra(J, a, 1.0), width="stretch")
            k.caption(f"**{A.index(a) + 1}. {a['kode']}** · {a['judul'].split(' · ', 1)[-1]} — data: {a['data']}")
    jadi = Path(c.HASIL) / "video" / f"ilustrasi_masking_{Path(c.nama).stem}.png"
    st.download_button("⬇ Unduh poster PNG (semua langkah)", _png_bytes(AM.poster(J, Path(c.nama).stem)),
                       file_name=jadi.name, mime="image/png", key=f"poster_{kunci}_{c.nama}")


def _png_bytes(im) -> bytes:
    import io
    b = io.BytesIO()
    im.save(b, format="PNG")
    return b.getvalue()


def simulasi_mini(kunci: str) -> None:
    """Simulasi hitung tangan 28×28 (isi sama dengan demo HTML)."""
    import simulasi_masking as SM
    R = SM.hitung()
    L = SM.langkah(R)
    st.markdown(f"#### 🧪 Simulasi hitung tangan: rontgen mini {R['M']}×{R['M']}, langkah demi langkah")
    st.caption("Rontgen buatan kecil supaya setiap piksel bisa dihitung tangan. Rumus dan fungsi sama dengan pipeline; beberapa ukuran "
               "diperkecil sebanding (lihat tabel parameter). Pilih langkah, lalu pilih piksel (x, y) untuk melihat hitungannya.")
    from materi import KENAPA_TAHAP
    st.success(f"🎯 **Kenapa tahap ini dilakukan?** {KENAPA_TAHAP['ridlo']['tahap']}")
    kode = [l_["kode"] for l_ in L]
    i = st.select_slider("Langkah simulasi", options=list(range(len(L))), value=0, format_func=lambda k: kode[k], key=f"sim_i_{kunci}")
    a1, a2 = st.columns(2)
    x = a1.number_input("piksel x (kolom)", 0, R["M"] - 1, 19, key=f"sim_x_{kunci}")
    y = a2.number_input("piksel y (baris)", 0, R["M"] - 1, 12, key=f"sim_y_{kunci}")
    l_ = L[i]
    st.markdown(f"**{l_['judul']}**")
    st.success(f"🎯 **Kenapa langkah ini?** {l_['kenapa']}")
    st.info(f"📥 **Data yang dihitung:** {l_['data']}")
    st.code(l_["rumus"], language=None)
    st.markdown(l_["teks"])
    spec = SM.putar(R).get(l_["kode"])
    layar = st.empty()

    def tampil(ks):
        with layar.container():
            if ks:
                st.info("🎞️ " + SM.teks_bingkai(R, l_["kode"], ks))
            else:
                st.info("👉 " + SM.jelaskan_sel(R, l_["kode"], int(x), int(y)))
            kol = st.columns(len(l_["panel"]))
            for k, (key, jenis) in zip(kol, l_["panel"]):
                k.markdown(SM.grid_html(R, key, jenis, l_["kode"], (int(x), int(y)), ks), unsafe_allow_html=True)
            _tabel_sim(R, l_.get("tabel"), ks["o"] if ks else None)

    if spec:
        N = len(spec["frames"])
        st.markdown("**🎞️ Simulasi bergerak piksel demi piksel**: tekan ▶ Putar, atau geser bingkai. "
                    "<span style='color:#e3407c'>Merah muda</span> = piksel yang sedang dihitung, <span style='color:#ff8c1a'>oranye</span> = "
                    "jendela + / ujung lintasan / kolom yang dijumlah, **?** putih = belum dihitung. Angka hitungan ikut berubah setiap bingkai.",
                    unsafe_allow_html=True)
        b1, b2, b3 = st.columns([3, 1, 1])
        pos = b1.slider(f"Bingkai (0–{N - 1}; {N} = hasil akhir)", 0, N, N, key=f"sim_f_{kunci}_{i}")
        laju = b2.selectbox("Laju", ["lambat", "sedang", "cepat"], index=1, key=f"sim_laju_{kunci}")
        main = b3.button("▶ Putar", key=f"sim_play_{kunci}_{i}")
        if main:
            import time
            if N <= 60:
                tunda, lompat = {"lambat": 1.6, "sedang": 0.85, "cepat": 0.4}[laju], 1
            else:
                tunda, lompat = {"lambat": (0.3, 1), "sedang": (0.08, max(1, N // 150)), "cepat": (0.05, max(1, N // 50))}[laju]
            idx = list(range(0, N, lompat))
            if idx[-1] != N - 1:
                idx.append(N - 1)
            for j in idx:
                tampil(SM.keadaan(spec, j))
                time.sleep(tunda)
        else:
            tampil(SM.keadaan(spec, pos) if pos < N else None)
    else:
        tampil(None)
    with st.expander("Parameter versi mini vs pipeline 256×256"):
        st.dataframe(pd.DataFrame(R["param"], columns=["parameter", f"mini {R['M']}×{R['M']}", "pipeline 256×256", "catatan"]).astype(str),
                     hide_index=True, width="stretch")


def _tabel_sim(R: dict, tb, baris=None) -> None:
    """Tabel pendamping simulasi mini. baris = baris Otsu yang sedang dicoba saat animasi (None = semua)."""
    if tb in ("otsu1", "otsu2"):
        o = R[tb]
        st.caption("Histogram: " + " · ".join(f"n({v}) = {c_}" for v, c_ in o["nilai"].items()) + f" · N = {o['N']}")
        df = pd.DataFrame(o["tabel"]).rename(columns={"n0": "n₀ (≤ t)", "n1": "n₁ (> t)", "w0": "w₀", "w1": "w₁", "mu0": "μ₀", "mu1": "μ₁", "sb2": "σ²_B"})
        if baris is not None:
            df = df.iloc[:baris + 1]
            best = df["σ²_B"].idxmax()
            st.dataframe(df.style.apply(lambda r_: ["background-color: rgba(255,140,26,.35)" if r_.name == baris else
                                                    ("background-color: rgba(63,211,163,.3)" if r_.name == best else "")] * len(r_), axis=1),
                         hide_index=True, width="stretch")
            st.caption(f"Sudah dicoba {baris + 1} dari {len(o['tabel'])} nilai t. Oranye = sedang dicoba, hijau = σ²_B terbesar sejauh ini.")
        else:
            st.dataframe(df, hide_index=True, width="stretch")
            st.caption(f"σ²_B terbesar di t = {o['t']}. σ²_T = {o['sT2']}, η = {o['eta']}.")
    elif tb == "profil":
        x0 = R["kotak"][0]
        st.dataframe(pd.DataFrame({"kolom x": range(R["M"]), "P_x": R["Px"],
                                   "Ī(x)": [R["Ibar"][j - x0] if x0 <= j <= R["kotak"][1] else "" for j in range(R["M"])]}).T.astype(str),
                     width="stretch")
    elif tb == "kupas":
        c_ = R["contoh_kupas"]
        st.caption(f"Contoh kupas dari kiri di baris y = {c_['y']}: run = hasil kali G dari tepi kiri kotak sampai titik itu.")
        st.dataframe(pd.DataFrame({"x": [j + c_["x0"] for j in range(len(c_["G"]))], "G": c_["G"], "run": c_["run"]}).T, width="stretch")
    elif tb in ("komp_E", "komp_S"):
        st.dataframe(pd.DataFrame(R[tb]), hide_index=True, width="stretch")


# ================================================================ materi per tahap (Mia, Afif, Arya, Wuli, Bryan): sama dengan demo HTML
NAMA_TAHAP = {"mia": "Mia", "afif": "Afif", "arya": "Arya", "wuli": "Wuli", "bryan": "Bryan"}
TINGGI_PEMUTAR = {"mia": 1250, "afif": 1150, "arya": 1250, "wuli": 1350, "bryan": 1050}


@st.cache_data(show_spinner="Menyiapkan simulasi mini ...")
def _data_tahap(hasil_dir: str) -> dict:
    import json
    import simulasi_tahap as ST
    from paru.tahap4_model import muat_model
    h = Path(hasil_dir)
    df = pd.read_csv(h / "semua_citra.csv")
    stat = pd.read_csv(h / "3_fitur" / "statistik_fitur_latih.csv")
    data = ST.semua(df, muat_model(h / "4_model" / "model.pkl"), stat)
    return {k: json.dumps(v, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/") for k, v in data.items()}


@st.cache_data
def _pemutar_js() -> str:
    return (Path(__file__).resolve().parent / "simulasi_pemutar.js").read_text(encoding="utf-8")


def _html_pemutar(js_data: str, fungsi: str) -> str:
    """Halaman kecil untuk components.html: simulasi_pemutar.js yang SAMA dengan demo HTML, warna tema aplikasi."""
    return ('<!doctype html><html><head><meta charset="utf-8"><style>'
            ':root{--ink:#e6e9ff;--muted:#9aa5c8;--line:#2b3366;--paper:#0f1430;--surface:#1a2150}'
            'body{margin:0;padding:2px 4px;background:#0f1430;color:#e6e9ff;font:15px/1.5 "Source Sans Pro","Segoe UI",sans-serif}'
            'details summary{cursor:pointer}</style></head><body><div id="root"></div>'
            f"<script>{_pemutar_js()}</script><script>const DATA = {js_data};SP.{fungsi}(document.getElementById('root'), DATA);</script>"
            # bingkai mengikuti tinggi isi (langkah berganti -> tinggi berganti), supaya tidak ada ruang kosong / scroll ganda;
            # bila bingkai tidak boleh diakses (beda origin), tinggi tetap dari Python dan isi bisa di-scroll
            "<script>(function(){try{const f=window.frameElement,r=document.getElementById('root');if(!f)return;"
            "const w=f.parentElement&&/stElementContainer/.test(f.parentElement.className)?f.parentElement:null;"
            "const ukur=()=>{const h=Math.ceil(r.getBoundingClientRect().height)+12;if(h<=40)return;"
            "f.style.height=h+'px';if(w){w.style.height=h+'px';w.style.flexBasis=h+'px';}};"
            "new ResizeObserver(ukur).observe(r);ukur();}catch(e){}})();</script>"
            "</body></html>")


def materi_tahap(k: str, hasil_dir: Path) -> None:
    """Untuk tab Mia/Afif/Arya/Wuli/Bryan: data apa yang dipakai, kamus simbol, simulasi mini bergerak, ilustrasi semua langkah."""
    from materi import ALUR_TAHAP, SIMBOL_TAHAP
    nm = NAMA_TAHAP[k]
    A = ALUR_TAHAP[k]
    with st.container(border=True):
        st.markdown(f"#### 🔎 Data apa yang dipakai {nm}?")
        st.markdown(A["inti"], unsafe_allow_html=True)
        st.markdown('<div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;font-size:.85rem">' + " → ".join(
            f'<span style="border:1px solid #3d5afe;border-radius:999px;padding:2px 10px;color:#9fb0ff">{r[0]}</span>' for r in A["alur"]) + "</div>",
            unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(A["alur"], columns=["langkah", "data yang masuk", "yang dihitung", "keluaran"]), hide_index=True, width="stretch")
        with st.expander(f"📖 Kamus simbol {nm}: cara membaca dan artinya ({len(SIMBOL_TAHAP[k])} simbol)"):
            st.dataframe(pd.DataFrame(SIMBOL_TAHAP[k], columns=["simbol", "cara baca", "arti"]), hide_index=True, width="stretch")
    data = _data_tahap(str(hasil_dir))[k]
    st.markdown(f"#### 🧪 Simulasi hitung tangan bergerak ({nm})")
    st.caption("Pilih langkah, tekan ▶ Putar atau geser bingkai; klik kotak di grid untuk melompat ke saat kotak itu dihitung. "
               "Isi, rumus, dan animasinya sama persis dengan demo HTML (menu 1).")
    _bingkai(_html_pemutar(data, "pasang"), TINGGI_PEMUTAR[k])
    with st.expander(f"🖼️ Ilustrasi semua langkah sekaligus ({nm}, hasil akhir tiap langkah)"):
        _bingkai(_html_pemutar(data, "galeri"), 900)
    video_tahap(k, data, hasil_dir)


def video_tahap(k: str, data_json: str, hasil_dir: Path) -> None:
    """Video simulasi tahap ini (isi sama dengan pemutar): siap pakai dari menu 6, atau dibuat di sini."""
    import json
    import video_tahap as VT
    nm = NAMA_TAHAP[k]
    jadi = Path(hasil_dir) / "video" / f"simulasi_{k}.mp4"
    with st.expander(f"🎬 Video simulasi {nm} (kenapa setiap langkah + data yang dihitung + animasi, ±2–3 menit)"):
        if jadi.exists():
            st.video(str(jadi))
            st.caption(f"File: `{jadi}` (dibuat menu 6 / `alat\\buat_video_tahap.py`).")
        else:
            st.caption("Belum ada file video. Buat lewat MULAI.bat menu 6, atau tekan tombol di bawah.")
        if st.button(f"🎬 Buat video MP4 {nm}", key=f"vt_mp4_{k}"):
            with st.spinner("Membuat video… (sekitar 10–20 detik)"):
                import animasi_masking as AM
                isi, jenis = AM.mp4_bytes(VT.bingkai_semua(k, json.loads(data_json)))
            if isi is None:
                st.error("Video tidak bisa dibuat di komputer ini.")
            else:
                if jenis == "h264":
                    st.video(isi, format="video/mp4")
                else:
                    st.info("ffmpeg tidak ditemukan, jadi video memakai codec mp4v: tidak bisa diputar di browser, tetapi bisa di VLC, "
                            "Windows Media Player, dan PowerPoint. Untuk H.264: pip install imageio-ffmpeg.")
                st.download_button("⬇ Unduh MP4", isi, file_name=f"simulasi_{k}.mp4", mime="video/mp4", key=f"vt_dl_{k}")


def _bingkai(html: str, tinggi: int) -> None:
    """st.iframe (Streamlit baru) atau components.html (lama)."""
    if hasattr(st, "iframe"):
        st.iframe(html, height=tinggi)
    else:
        import streamlit.components.v1 as components
        components.html(html, height=tinggi, scrolling=True)


def materi_masking(c, kunci: str) -> None:
    alur_data()
    kamus_simbol()
    animasi(c, kunci)
    galeri_langkah(c, kunci)
    simulasi_mini(kunci)


def konteks(A, r, model, THR, STAT, SKOR, R, P, X, Y, H, nama, bagian, hasil_dir: Path, root: Path):
    """Semua data satu rontgen untuk fungsi bab_*(c). Dipakai tab Belajar dan tab Segmentasi di app_uji.py."""
    c = type("Ctx", (), {})()
    c.A, c.r, c.model, c.THR, c.STAT, c.SKOR, c.R, c.P, c.X, c.Y, c.H = A, r, model, THR, STAT, SKOR, R, P, X, Y, H
    c.f, c.pc = H.f, H.pc
    c.nama, c.bagian, c.HASIL, c.ROOT = nama, bagian, Path(hasil_dir), Path(root)
    c.pre, c.seg, c.ex = r["pre"], r["seg"], r["extra"]
    c.gray, c.sq = A["gray"], A["sq"]
    c.rs, c.cl, c.hl = c.pre["resize"], c.pre["clahe"], c.pre["halus"]
    return c


# ================================================================ pintu masuk
def tampilkan(A, r, model, THR, STAT, SKOR, R, P, X, Y, H, nama, bagian, hasil_dir: Path, root: Path) -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown("Bab-bab di bawah membedah **rontgen yang sedang dibuka** tahap demi tahap: data apa yang masuk, apa yang dihitung, "
                "bagaimana cara menghitungnya (dengan angka asli), keputusan apa yang diambil program, dan apa keluarannya. "
                "Titik (x, y) dari slider di atas dipakai untuk hitungan per piksel. Tanda ✔ = hasil hitung ulang sama dengan pipeline.")
    bab = st.selectbox("Pilih bab", BAB, index=4, key="bl_bab")
    c = konteks(A, r, model, THR, STAT, SKOR, R, P, X, Y, H, nama, bagian, hasil_dir, root)
    fungsi = [bab_peta, bab_data, bab_sinyal, bab_praproses, bab_otsu, bab_masking, bab_kotak, bab_kupas, bab_morfologi, bab_qc, bab_kenapa, bab_fitur, bab_lr, bab_eval]
    _dasar(BAB.index(bab))
    fungsi[BAB.index(bab)](c)
