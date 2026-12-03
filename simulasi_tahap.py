"""Simulasi mini hitung tangan + bingkai animasi untuk tahap Mia, Afif, Arya, Wuli, Bryan.

Setiap tahap memakai fungsi pipeline yang SAMA (paru/tahap0..5) pada data kecil yang bisa dihitung tangan.
Keluaran berupa data saja; tampilannya digambar oleh simulasi_pemutar.js (dipakai demo HTML DAN aplikasi Streamlit),
jadi isi dan animasinya persis sama di kedua tempat. Tidak mengubah pipeline.

Struktur satu tahap: {"judul", "pengantar", "param": [[nama, mini, pipeline, catatan]], "langkah": [...]}
Satu langkah: {"kode", "judul", "rumus", "teks", "panel": [...], "frames": [{"t": teks, "p": {id_panel: keadaan}}]}
Jenis panel dan keadaannya dijelaskan di kepala simulasi_pemutar.js.
"""
from __future__ import annotations

import math
import warnings

import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from paru import config as C
from paru.tahap0_data import UnionFind, bagi_80_20, hamming, pack_bits
from paru.tahap1_praproses import clahe_satu_petak, gauss, grayscale, kernel_gauss, resize_persegi
from paru.tahap3_fitur import FEATURE_NAMES, REGION_FEATURES, fitur, peta_kasar, sifat_glcm, zscore_toraks
from paru.tahap5_evaluasi import auc_pasangan, auc_rank, confusion, per_sumber, titik_roc

TB_W, NO_W = "#e3407c", "#2f6bf0"


# ---------------------------------------------------------------- pembantu
def _f(v, d=3):
    return round(float(v), d)


def _g(a, d=None):
    a = np.asarray(a)
    if d is None:
        return a.astype(int).tolist()
    return np.round(a.astype(float), d).tolist()


def grid(id_, judul, nilai, warna="abu", **kw):
    return {"tipe": "grid", "id": id_, "judul": judul, "nilai": nilai, "warna": warna, **kw}


def tabel(id_, judul, kolom, baris, **kw):
    return {"tipe": "tabel", "id": id_, "judul": judul, "kolom": kolom, "baris": baris, **kw}


def batang(id_, judul, nilai, **kw):
    return {"tipe": "batang", "id": id_, "judul": judul, "nilai": nilai, **kw}


def plot(id_, judul, **kw):
    return {"tipe": "plot", "id": id_, "judul": judul, **kw}


def F(t, **p):
    return {"t": t, "p": p}


def L(kode, judul, rumus, teks, panel, frames):
    return {"kode": kode, "judul": judul, "rumus": rumus, "teks": teks, "panel": panel, "frames": frames}


def sel(c, kode=""):
    return {"t": str(c), "c": kode} if kode else str(c)


# ================================================================ MIA: data, pHash, kembar, 80/20
DCT_MINI, KEEP_MINI, HAM_MINI = 8, 4, 1


def _dada8(rng, tb, cerah=0):
    """Rontgen 8×8: tubuh terang, tulang belakang, 2 paru gelap berukuran acak; TB = bercak terang di paru."""
    f = np.full((8, 8), rng.uniform(150, 185))
    f[:, 3:5] = rng.uniform(195, 215)
    for x0 in (1, 5):
        y0, y1 = rng.integers(0, 3), rng.integers(5, 8)
        f[y0:y1, x0:x0 + 2] = rng.uniform(45, 95)
    if tb:
        yy, xx = rng.integers(1, 5), rng.choice([1, 5])
        f[yy:yy + 2, xx:xx + 2] = rng.uniform(130, 165)
    f += rng.normal(0, 18, (8, 8)) + cerah
    return np.clip(np.round(f), 0, 235).astype(np.uint8)


def _phash_mini(f):
    dct = cv2.dct(f.astype(np.float32))
    low = dct[:KEEP_MINI, :KEEP_MINI]
    med = float(np.median(low))
    bits = (low > med).ravel()
    return {"dct": dct, "rendah": low, "median": med, "bits": bits, "hash": pack_bits(bits)}


def _thumb(f):
    t = f.astype(np.float64).ravel()
    return (t - t.mean()) / t.std()


def _data_mia(seed=11):
    rng = np.random.default_rng(seed)
    rows = []
    sumber_n, sumber_t = ["NLM", "RSNA", "RSNA", "NLM", "RSNA"], ["NLM", "Belarus", "Belarus"]
    for k in range(1, 15):
        rows.append({"file": f"Normal-{k}.png", "label": 0, "img": _dada8(rng, False), "sumber": sumber_n[k % 5]})
    for k in range(1, 7):
        rows.append({"file": f"Tuberculosis-{k}.png", "label": 1, "img": _dada8(rng, True), "sumber": sumber_t[k % 3]})
    by = {r["file"]: r for r in rows}
    by["Normal-2.png"]["img"] = by["Normal-1.png"]["img"].copy()                                    # salinan persis
    by["Normal-5.png"]["img"] = np.clip(by["Normal-4.png"]["img"].astype(int) + rng.integers(-9, 10, (8, 8)), 0, 255).astype(np.uint8)
    by["Tuberculosis-3.png"]["img"] = by["Normal-10.png"]["img"].copy()                             # salinan, label beda
    by["Tuberculosis-5.png"]["img"] = np.clip(by["Tuberculosis-4.png"]["img"].astype(int) + 12, 0, 255).astype(np.uint8)  # lebih terang
    for r in rows:
        r.update(_phash_mini(r["img"]))
        r["kelas"] = "TB" if r["label"] else "Normal"
    return rows


def _cek_mia(rows):
    """Pasangan kembar hanya yang dirancang (supaya contoh mini jelas)."""
    rancang = {("Normal-1.png", "Normal-2.png"), ("Normal-4.png", "Normal-5.png"), ("Normal-10.png", "Tuberculosis-3.png"),
               ("Tuberculosis-4.png", "Tuberculosis-5.png")}
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            d = hamming(rows[i]["hash"], rows[j]["hash"])
            if (d <= HAM_MINI) != ((rows[i]["file"], rows[j]["file"]) in rancang):
                return False
    return True


def mia() -> dict:
    seed = 11
    while not _cek_mia(rows := _data_mia(seed)):
        seed += 1
    n = len(rows)
    img = lambda r: {"img": _g(r["img"])}  # noqa: E731
    # ---- 1. inventaris
    kol = ["no", "citra 8×8", "file", "kelas", "sumber", "ukuran"]
    brs = [[i + 1, img(r), r["file"], sel(r["kelas"], TB_W if r["label"] else NO_W), r["sumber"], "8×8, 1 kanal"] for i, r in enumerate(rows)]
    rekap_v, fr = [], []
    cnt = {}
    for i, r in enumerate(rows):
        cnt[(r["kelas"], r["sumber"])] = cnt.get((r["kelas"], r["sumber"]), 0) + 1
        tb, no = sum(v for (k, _), v in cnt.items() if k == "TB"), sum(v for (k, _), v in cnt.items() if k == "Normal")
        rekap_v.append([["TB", tb] + [cnt.get(("TB", s), 0) for s in ("NLM", "Belarus", "RSNA")],
                        ["Normal", no] + [cnt.get(("Normal", s), 0) for s in ("NLM", "Belarus", "RSNA")]])
        fr.append(F(f"citra ke-{i + 1}: {r['file']} → kelas {r['kelas']} (dari nama folder), sumber {r['sumber']} (dari metadata). "
                    f"Sejauh ini {tb} TB + {no} Normal.", inv={"n": i + 1, "hl": [i]}, rek={"v": i}))
    s1 = L("Inventaris", "Inventaris: catat setiap citra", "kelas = nama folder (Normal / Tuberculosis)\nsumber = URL di metadata.xlsx → NLM / Belarus / RSNA",
           "Langkah pertama Mia: tahu persis data apa yang dipakai. Setiap file dicatat: kelas, sumber rumah sakit, ukuran, jumlah kanal. "
           f"Data mini: {n} citra 8×8 (data asli: 4.200 citra 512×512).",
           [tabel("inv", "daftar citra", kol, brs, urut=True),
            tabel("rek", "rekap kelas × sumber", ["kelas", "jumlah", "NLM", "Belarus", "RSNA"], rekap_v[-1], versi=rekap_v)], fr)
    # ---- 2. DCT satu citra
    A = rows[3]
    f = A["img"].astype(np.float64)
    dct = A["dct"]
    al = lambda k: math.sqrt(1 / DCT_MINI) if k == 0 else math.sqrt(2 / DCT_MINI)  # noqa: E731
    basis_v, fr, urut = [], [], []
    for v in range(DCT_MINI):
        for u in range(DCT_MINI):
            bas = np.outer(np.cos((2 * np.arange(8) + 1) * v * np.pi / 16), np.cos((2 * np.arange(8) + 1) * u * np.pi / 16))
            S = float((f * bas).sum())
            c = al(u) * al(v) * S
            assert abs(c - float(dct[v, u])) < 0.05
            basis_v.append(_g(bas, 2))
            urut.append([u, v])
            dipakai = u < KEEP_MINI and v < KEEP_MINI
            fr.append(F(f"C(u={u}, v={v}) = α({u})·α({v})·Σ_y Σ_x f(x,y)·cos((2x+1)·{u}·π/16)·cos((2y+1)·{v}·π/16) = "
                        f"{al(u):.3f} · {al(v):.3f} · {S:.1f} = {c:.1f}. " + ("Frekuensi rendah → DIPAKAI untuk hash." if dipakai else
                                                                               "Frekuensi tinggi (detail/noise) → dibuang."),
                        dct={"n": len(urut), "sel": [u, v]}, bas={"v": len(basis_v) - 1}))
    mx = float(np.abs(dct).max())
    s2 = L("DCT", "pHash 1: ubah citra jadi frekuensi (DCT)",
           "C(u,v) = α(u)·α(v)·Σ_x Σ_y f(x,y)·cos[(2x+1)uπ/2N]·cos[(2y+1)vπ/2N]\nα(0) = √(1/N), α(k) = √(2/N);  N = 8 (mini), 32 (pipeline)",
           f"Citra {A['file']} diuraikan menjadi 64 pola cosinus. C(0,0) = kecerahan rata-rata ×8; makin ke kanan/bawah makin halus detailnya. "
           f"pHash hanya memakai pojok kiri atas {KEEP_MINI}×{KEEP_MINI} (bentuk kasar), jadi tahan terhadap noise, kompresi, dan perubahan kecil.",
           [grid("f", "f(x, y) citra 8×8", _g(A["img"])),
            grid("bas", "pola cos(u, v) yang sedang dihitung", basis_v[0], "panas", rentang=[-1, 1], divergen=True, teks=False, versi=basis_v),
            grid("dct", "C(u, v) hasil DCT (kotak = dipakai)", _g(dct, 0), "panas", rentang=[-mx, mx], divergen=True, urut=urut,
                 kotak=[0, KEEP_MINI - 1, 0, KEEP_MINI - 1])], fr)
    # ---- 3. median → bit
    low = A["rendah"]
    srt = np.sort(low.ravel())
    fr = [F(f"16 koefisien diurutkan: {', '.join(f'{v:.0f}' for v in srt)}. Median = rata-rata ke-8 dan ke-9 = ({srt[7]:.1f} + {srt[8]:.1f})/2 = {A['median']:.1f}",
            bit={"n": 0})]
    ur = [[x, y] for y in range(KEEP_MINI) for x in range(KEEP_MINI)]
    for k, (x, y) in enumerate(ur):
        c = float(low[y, x])
        fr.append(F(f"C({x},{y}) = {c:.1f} {'>' if c > A['median'] else '≤'} median {A['median']:.1f} → bit {int(c > A['median'])}",
                    low={"sel": [x, y]}, bit={"n": k + 1, "sel": [x, y]}))
    hstr = "".join(str(int(b)) for b in A["bits"])
    fr.append(F(f"hash {A['file']} = {hstr} (16 bit, dibaca baris demi baris) = 0x{int(A['hash']):04x}", bit={"n": 16}))
    s3 = L("Bit", "pHash 2: bandingkan dengan median → 16 bit", "bit(u,v) = [ C(u,v) > median ]",
           "Setiap koefisien frekuensi rendah dibandingkan dengan mediannya: separuh jadi 1, separuh jadi 0. Urutan bit = sidik jari citra "
           "(pipeline: 8×8 = 64 bit).",
           [grid("low", "C(u,v) 4×4 frekuensi rendah", _g(low, 0), "panas", rentang=[-mx, mx], divergen=True),
            grid("bit", "bit pHash", _g(A["bits"].reshape(4, 4)), "biner", urut=ur)], fr)
    # ---- 4. Hamming satu pasangan
    P, Q = rows[3], rows[4]
    xor = P["bits"] ^ Q["bits"]
    fr = []
    for k in range(16):
        fr.append(F(f"bit ke-{k + 1}: {int(P['bits'][k])} XOR {int(Q['bits'][k])} = {int(xor[k])} → jarak sejauh ini {int(xor[:k + 1].sum())}",
                    xr={"n": k + 1, "sel": [k, 2]}))
    d = hamming(P["hash"], Q["hash"])
    fr.append(F(f"jarak Hamming {P['file']} – {Q['file']} = {d} bit ≤ {HAM_MINI} → KEMBAR (foto sama yang sedikit berubah)", xr={"n": 16}))
    xr_nilai = [_g(P["bits"]), _g(Q["bits"]), _g(xor)]
    s4 = L("Hamming", "Jarak Hamming: hitung bit yang berbeda", "d(a, b) = Σ_k [ a_k ≠ b_k ] = jumlah bit 1 di (a XOR b)",
           f"Dua citra yang hampir sama punya hash yang hampir sama. Batas kembar: d ≤ {HAM_MINI} dari 16 bit (pipeline: ≤ {C.HAMMING_MAX} dari 64).",
           [grid("xr", f"baris 1: {P['file']} · baris 2: {Q['file']} · baris 3: XOR", xr_nilai, "biner", baris=["A", "B", "XOR"],
                 urut=[[k, 2] for k in range(16)])], fr)
    # ---- 5. semua pasangan
    H = np.full((n, n), -1)
    fr, ur = [], []
    pas = []
    for i in range(n):
        for j in range(i + 1, n):
            d = hamming(rows[i]["hash"], rows[j]["hash"])
            H[i, j] = d
            ur.append([j, i])
            r = float(_thumb(rows[i]["img"]) @ _thumb(rows[j]["img"]) / 64)
            if d <= HAM_MINI:
                pas.append({"i": i, "j": j, "d": d, "r": r})
            fr.append(F(f"{rows[i]['file']} vs {rows[j]['file']}: d = {d}" + (f" ≤ {HAM_MINI} → KEMBAR (korelasi thumbnail r = {r:.4f})" if d <= HAM_MINI else
                                                                              f" > {HAM_MINI} → beda"), ham={"n": len(ur), "sel": [j, i]}))
    fr.append(F(f"{n * (n - 1) // 2} pasangan dibandingkan, {len(pas)} pasangan kembar (merah muda). Pipeline: 4.200 citra → 8,8 juta pasangan, "
                "cepat karena XOR + hitung bit.", ham={"n": len(ur)}))
    Hn = [[("" if H[y, x] < 0 else int(H[y, x])) for x in range(n)] for y in range(n)]
    lbl = [str(i + 1) for i in range(n)]
    s5 = L("Semua pasangan", "Bandingkan SEMUA pasangan", "kembar ⇔ d ≤ " + str(HAM_MINI),
           f"Setiap citra dibandingkan dengan setiap citra lain: {n}·{n - 1}/2 = {n * (n - 1) // 2} pasangan. Nomor baris/kolom = nomor citra di inventaris.",
           [grid("ham", "jarak Hamming (baris i, kolom j)", Hn, "ambang", ambang=HAM_MINI, urut=ur, tunggu="kosong", baris=lbl, kolom=lbl, ukuran=20)], fr)
    # ---- 6. identik → buang
    dipakai = [True] * n
    alasan = [""] * n
    fr = []
    kol6 = ["citra i", "citra j", "d", "r thumbnail", "identik?", "keputusan"]
    b6 = []
    for p in pas:
        i, j = p["i"], p["j"]
        idn = p["d"] == 0 and p["r"] >= C.CORR_DUP
        if not idn:
            kep = "bukan identik (gambar mirip) → tetap dipakai, jadi satu grup"
        elif rows[i]["label"] != rows[j]["label"]:
            dipakai[i] = dipakai[j] = False
            alasan[i] = alasan[j] = "identik tapi labelnya beda"
            kep = "identik tapi label beda → KEDUANYA dibuang (labelnya meragukan)"
        else:
            dipakai[j] = False
            alasan[j] = f"salinan identik {rows[i]['file']}"
            kep = f"identik → {rows[j]['file']} dibuang, {rows[i]['file']} disimpan"
        b6.append([sel(rows[i]["file"], TB_W if rows[i]["label"] else NO_W), sel(rows[j]["file"], TB_W if rows[j]["label"] else NO_W),
                   p["d"], f"{p['r']:.4f}", "ya" if idn else "tidak", kep])
        fr.append(F(f"{rows[i]['file']} & {rows[j]['file']}: d = {p['d']}, r = {p['r']:.4f} " +
                    (f"(d = 0 dan r ≥ {C.CORR_DUP}) → {kep}" if idn else f"(r < {C.CORR_DUP} atau d > 0) → {kep}"),
                    idn={"n": len(b6), "hl": [len(b6) - 1]}))
    s6 = L("Identik", "Salinan identik dibuang", f"identik ⇔ d = 0 ∧ r ≥ {C.CORR_DUP}\nr = korelasi thumbnail (dinormalkan z)",
           "Gambar yang PERSIS sama (atau hanya beda kecerahan) cukup disimpan satu. Kalau salinan identik punya label beda, keduanya dibuang.",
           [tabel("idn", "pasangan kembar", kol6, b6, urut=True),
            tabel("gbr", "citranya", ["file", "citra", "file", "citra"],
                  [[rows[p["i"]]["file"], img(rows[p["i"]]), rows[p["j"]]["file"], img(rows[p["j"]])] for p in pas])], fr)
    # ---- 7. grup kembar (union-find)
    uf = UnionFind(n, C.GROUP_MAX)
    warna = ["#5b8def", "#e8407f", "#3fd3a3", "#f2a65a", "#c79bff", "#56c6e8", "#d9a400", "#8fd14f"]

    def baris_grup():
        akar = [uf.find(k) for k in range(n)]
        uk = {a: akar.count(a) for a in akar}
        out = []
        for k, r in enumerate(rows):
            g = akar[k]
            out.append([k + 1, img(r), r["file"], "ya" if dipakai[k] else f"tidak ({alasan[k]})",
                        sel(f"grup {g}", warna[g % len(warna)]) if uk[g] > 1 else f"grup {g}"])
        return out
    v7 = [baris_grup()]
    fr = [F("Awalnya setiap citra adalah grupnya sendiri (nomor grup = nomor urut − 1).", grp={"v": 0})]
    for p in pas:
        i, j = p["i"], p["j"]
        if dipakai[i] and dipakai[j]:
            uf.union(i, j)
            v7.append(baris_grup())
            fr.append(F(f"{rows[i]['file']} ~ {rows[j]['file']} (d = {p['d']}) dan keduanya dipakai → gabung: union({i}, {j}) → grup {uf.find(i)}",
                        grp={"v": len(v7) - 1, "hl": [i, j]}))
        else:
            fr.append(F(f"{rows[i]['file']} ~ {rows[j]['file']}: salah satu sudah dibuang → tidak digabung", grp={"v": len(v7) - 1, "hl": [i, j]}))
    grup = [uf.find(k) for k in range(n)]
    s7 = L("Grup", "Kembar yang mirip dijadikan satu GRUP (union-find)",
           f"union(a, b): satukan akar grup a dan b, asal ukuran ≤ {C.GROUP_MAX}\nfind(a): ikuti induk sampai akar",
           "Gambar mirip (bukan identik) tetap dipakai, tetapi harus selalu masuk ke bagian yang sama (latih ATAU uji). "
           "Kalau tidak, model bisa 'hafal' foto di latih lalu mengenalinya lagi di uji (bocor).",
           [tabel("grp", "citra dan grupnya", ["no", "citra", "file", "dipakai?", "grup"], v7[-1], versi=v7)], fr)
    # ---- 8. kelas timpang
    pk = [k for k in range(n) if dipakai[k]]
    ntb = sum(rows[k]["label"] for k in pk)
    nno = len(pk) - ntb
    s8 = L("Kelas timpang", "Kelas timpang: akurasi bisa menipu",
           "akurasi 'selalu Normal' = n_Normal / n = " + f"{nno}/{len(pk)} = {nno / len(pk):.1%}",
           f"Sesudah membuang citra: {len(pk)} dipakai = {ntb} TB + {nno} Normal. Model bodoh yang SELALU menjawab Normal sudah benar "
           f"{nno / len(pk):.0%} (data asli: 83%). Karena itu Bryan memakai sensitivitas, spesifisitas, dan AUC, dan Wuli memakai class_weight='balanced'.",
           [batang("kls", "jumlah citra per kelas", [ntb, nno], label=["TB", "Normal"], warna=[TB_W, NO_W])],
           [F(f"TB = {ntb}", kls={"hl": [0]}), F(f"Normal = {nno}", kls={"hl": [1]}),
            F(f"selalu Normal → benar {nno} dari {len(pk)} = {nno / len(pk):.1%}, padahal tidak satu pun TB tertangkap (sensitivitas 0%)", kls={})])
    # ---- 9. bagi 80/20
    df = pd.DataFrame({"file": [rows[k]["file"] for k in pk], "label": [rows[k]["label"] for k in pk], "grup": [grup[k] for k in pk]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # kelas TB mini < 5 anggota
        df["bagian"] = bagi_80_20(df).to_numpy()
    gr = df.groupby("grup", sort=False)
    v9, fr = [], []
    status = {}

    def baris_bagi():
        out = []
        for _, r in df.iterrows():
            b = status.get(r["grup"], "…")
            out.append([sel(r["file"], TB_W if r["label"] else NO_W), f"grup {r['grup']}",
                        sel(b, "#3fd3a3" if b == "latih" else "#f2a65a" if b == "uji" else "")])
        return out
    v9.append(baris_bagi())
    fr.append(F(f"StratifiedGroupKFold {int(round(1 / C.TEST_FRACTION))} bagian (acak, seed {C.SEED}); SATU bagian = uji. "
                "Unit yang dibagi = GRUP, bukan citra.", bag={"v": 0}))
    for g, d in gr:
        status[g] = d["bagian"].iloc[0]
        v9.append(baris_bagi())
        fr.append(F(f"grup {g} ({len(d)} citra: {', '.join(d['file'])}) → {status[g].upper()}" + (" — semua anggota grup ikut bersama" if len(d) > 1 else ""),
                    bag={"v": len(v9) - 1, "hl": [int(k) for k in d.index]}))
    t = {(b, l): int(((df["bagian"] == b) & (df["label"] == l)).sum()) for b in ("latih", "uji") for l in (0, 1)}
    bocor = int(df.groupby("grup")["bagian"].nunique().max() > 1)
    fr.append(F(f"latih {t[('latih', 1)]} TB + {t[('latih', 0)]} Normal; uji {t[('uji', 1)]} TB + {t[('uji', 0)]} Normal. "
                f"Proporsi TB mirip di kedua sisi (bertingkat). Grup bocor = {bocor}.", bag={"v": len(v9) - 1}))
    s9 = L("80/20", "Bagi latih 80% / uji 20% (sekali, bertingkat, per grup)",
           f"uji ≈ {C.TEST_FRACTION:.0%} tiap kelas;  satu grup → satu sisi;  seed = {C.SEED}",
           "Data uji disisihkan SEKALI dan tidak disentuh sampai Bryan mengevaluasi. Bertingkat = proporsi TB sama di latih dan uji.",
           [tabel("bag", "pembagian", ["file", "grup", "bagian"], v9[-1], versi=v9)], fr)
    return {"judul": "Mia · data: inventaris, gambar kembar (pHash), pembagian 80/20",
            "pengantar": f"Dataset mini {n} citra 8×8 buatan dengan 4 kasus sengaja: salinan persis, foto mirip (noise kecil), "
                         "salinan dengan label beda, dan salinan lebih terang. Rumus dan fungsi sama dengan paru/tahap0_data.py "
                         "(pack_bits, hamming, UnionFind, bagi_80_20); beberapa ukuran diperkecil (tabel parameter).",
            "param": [["ukuran DCT", f"{DCT_MINI}×{DCT_MINI} (citra langsung)", f"{C.PHASH_DCT}×{C.PHASH_DCT} (citra diperkecil dulu)", "citra mini sudah kecil"],
                      ["frekuensi rendah", f"{KEEP_MINI}×{KEEP_MINI} = 16 bit", f"{C.PHASH_KEEP}×{C.PHASH_KEEP} = 64 bit", "diperkecil"],
                      ["batas kembar", f"d ≤ {HAM_MINI} dari 16", f"d ≤ {C.HAMMING_MAX} dari 64", "≈ 8% bit, sebanding"],
                      ["identik", f"d = 0, r ≥ {C.CORR_DUP}", f"d = 0, r ≥ {C.CORR_DUP}", "sama"],
                      ["grup maks", C.GROUP_MAX, C.GROUP_MAX, "sama"], ["uji", f"{C.TEST_FRACTION:.0%}", f"{C.TEST_FRACTION:.0%}", "sama"]],
            "langkah": [s1, s2, s3, s4, s5, s6, s7, s8, s9]}


# ================================================================ AFIF: grayscale, resize, CLAHE, Gaussian
def _rgb_mini(seed=5):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:32, 0:32]
    g = np.full((32, 32), 14.0)
    g[((xx - 15.5) / 14) ** 2 + ((yy - 17) / 16) ** 2 <= 1] = 150
    for cx in (9, 22):
        m = ((xx - cx) / 5) ** 2 + ((yy - 15) / 9) ** 2 <= 1
        g[m] = 75 + 2.5 * (yy[m] - 6)
    g[3:31, 15:17] = 195
    g[2:4, 26:30] = 245                                  # label putih kecil di pojok
    g += rng.normal(0, 7, g.shape)
    g = np.clip(g, 0, 240)
    bgr = np.stack([np.clip(g - 12, 0, 255), g, np.clip(g + 10, 0, 255)], axis=2)   # B, G, R: sedikit hangat
    return np.round(bgr).astype(np.uint8)


def afif() -> dict:
    bgr = _rgb_mini()
    gray = grayscale(bgr)
    h, w = gray.shape
    # ---- 1. grayscale
    fr, ur = [], []
    for y in range(h):
        for x in range(w):
            b, g_, r = (int(v) for v in bgr[y, x])
            yv = 0.299 * r + 0.587 * g_ + 0.114 * b
            ur.append([x, y])
            fr.append(F(f"piksel (x={x}, y={y}): R={r}, G={g_}, B={b} → Y = 0,299·{r} + 0,587·{g_} + 0,114·{b} = {yv:.2f} → dibulatkan {gray[y, x]}",
                        rgb={"sel": [x, y]}, gr={"n": len(ur), "sel": [x, y]}))
    rgb = bgr[:, :, ::-1]
    s1 = L("Grayscale", "Warna → abu-abu (luminans BT.601)", "Y = 0,299·R + 0,587·G + 0,114·B",
           "Mata paling peka pada hijau, lalu merah, lalu biru; karena itu bobotnya beda. Rontgen asli biasanya disimpan RGB dengan R = G = B, "
           "jadi Y = nilai itu sendiri; citra mini ini sengaja diberi warna sedikit supaya rumusnya terlihat bekerja.",
           [grid("rgb", "citra RGB 32×32 (angka = R)", _g(rgb[:, :, 0]), "rgb", rgb=_g(rgb), teks=False, ukuran=14),
            grid("gr", "Y abu-abu 0–255", _g(gray), urut=ur, ukuran=14)], fr)
    # ---- 2. resize 2×2
    r16, info = resize_persegi(gray, 16)
    fr, ur = [], []
    for y in range(16):
        for x in range(16):
            blk = gray[2 * y:2 * y + 2, 2 * x:2 * x + 2].astype(int)
            a, b, c, d = blk[0, 0], blk[0, 1], blk[1, 0], blk[1, 1]
            avg = (a + b + c + d) / 4
            ur.append([x, y])
            fr.append(F(f"piksel baru (x={x}, y={y}) = rata-rata blok 2×2 di (x {2 * x}–{2 * x + 1}, y {2 * y}–{2 * y + 1}) = "
                        f"({a} + {b} + {c} + {d})/4 = {avg:.2f} → OpenCV INTER_AREA = {r16[y, x]}" +
                        (" (pembulatan .5 OpenCV bisa beda 1 dari round biasa)" if abs(avg - round(avg)) == 0.5 else ""),
                        gr={"win": [2 * x, 2 * y, 2 * x + 1, 2 * y + 1]}, rs={"n": len(ur), "sel": [x, y]}))
    s2 = L("Resize", "Resize: setiap piksel baru = rata-rata blok 2×2", "I_resize(x, y) = [ I(2x, 2y) + I(2x+1, 2y) + I(2x, 2y+1) + I(2x+1, 2y+1) ] / 4",
           f"Citra mini 32×32 → 16×16 (pipeline 512×512 → 256×256, faktor sama = 2). Citra yang tidak persegi diberi pinggiran hitam dulu supaya "
           "paru tidak gepeng. Rata-rata (INTER_AREA) meredam noise; mengambil 1 piksel saja (nearest) bisa membuat pola palsu.",
           [grid("gr", "abu-abu 32×32 (oranye = blok 2×2)", _g(gray), ukuran=14), grid("rs", "I_resize 16×16", _g(r16), urut=ur)], fr)
    # ---- 3-6. CLAHE (satu petak 16×16 = 256 piksel)
    C1 = clahe_satu_petak(r16)
    eq = C1["lut"][r16]
    assert np.array_equal(eq, cv2.createCLAHE(clipLimit=C.CLAHE_CLIP, tileGridSize=(1, 1)).apply(r16))
    hist, batas, lebih = C1["hist"], C1["batas"], C1["kelebihan"]
    fr, ak = [], []
    for y in range(16):
        for x in range(16):
            v = int(r16[y, x])
            ak.append([v, 1])
            fr.append(F(f"piksel (x={x}, y={y}) = {v} → n({v}) bertambah 1 → n({v}) = {sum(1 for q, _ in ak if q == v)}",
                        rs={"sel": [x, y]}, hs={"n": len(ak), "hl": [v]}))
    lbl = [str(i) if i % 32 == 0 else "" for i in range(256)]
    s3 = L("Histogram", "CLAHE 1: hitung histogram petak", "n(v) = banyak piksel bernilai v,  v = 0 … 255",
           f"Satu petak 16×16 = {r16.size} piksel (pipeline: 64 petak 32×32 = 1.024 piksel). Setiap piksel menambah 1 ke batang nilainya.",
           [grid("rs", "I_resize 16×16", _g(r16)),
            batang("hs", "histogram n(v)", _g(hist), label=lbl, akum=ak, garis_h={"y": batas, "t": f"batas = {batas}"})], fr)
    sebelum = np.minimum(hist, batas)
    fr = [F(f"batas = clip × (piksel / 256) = {C.CLAHE_CLIP} × {r16.size}/256 = {C.CLAHE_CLIP * r16.size / 256:g} → {batas}. "
            f"Batang di atas garis akan dipotong.", hs={"v": 0}),
          F(f"dipotong: setiap n(v) > {batas} dijadikan {batas}. Kelebihan yang terpotong = Σ max(n(v) − {batas}, 0) = {lebih} piksel.", hs={"v": 1}),
          F(f"kelebihan dibagi rata ke 256 level: {lebih} // 256 = {lebih // 256} ke semua level, sisa {lebih % 256} dibagi berselang "
            f"(setiap {max(1, 256 // (lebih % 256)) if lebih % 256 else '-'} level). Jumlah total tetap {int(C1['hist_clip'].sum())} piksel.", hs={"v": 2})]
    s4 = L("Potong", "CLAHE 2: potong histogram di batas, bagi rata kelebihannya",
           "batas = clip · N/256 = 2,0 · N/256\nh'(v) = min(n(v), batas) + kelebihan/256",
           "Pemotongan inilah beda CLAHE dengan ekualisasi biasa: kontras tidak dibesar-besarkan, noise di daerah rata tidak ikut menguat.",
           [batang("hs", "histogram: asli → dipotong → dibagi rata", _g(hist), label=lbl, versi=[_g(hist), _g(sebelum), _g(C1["hist_clip"])],
                   garis_h={"y": batas, "t": f"batas = {batas}"})], fr)
    cdf, lut = C1["cdf"], C1["lut"]
    fr = []
    for v in range(256):
        fr.append(F(f"CDF({v}) = CDF({v - 1}) + h'({v}) = {int(cdf[v - 1]) if v else 0} + {int(C1['hist_clip'][v])} = {int(cdf[v])};  "
                    f"LUT({v}) = round(CDF·255/{r16.size}) = round({cdf[v] * 255 / r16.size:.2f}) = {int(lut[v])}", lt={"m": v + 1}))
    s5 = L("CDF & LUT", "CLAHE 3: jumlah kumulatif (CDF) → tabel peta (LUT)", "CDF(v) = Σ_{k ≤ v} h'(k)\nLUT(v) = round( CDF(v) · 255 / N )",
           "LUT memetakan nilai lama ke nilai baru. Daerah nilai yang padat piksel diregangkan (kurva curam), yang jarang dirapatkan.",
           [plot("lt", "LUT(v): nilai lama → nilai baru", xr=[0, 255], yr=[0, 255], sumbu=["nilai lama v", "nilai baru"],
                 garis=[{"xy": [[0, 0], [255, 255]], "c": "#9aa0b8", "putus": True, "nama": "tanpa perubahan"},
                        {"xy": [[v, int(lut[v])] for v in range(256)], "c": TB_W, "nama": "LUT", "ungkap": True}])], fr)
    fr, ur = [], []
    for y in range(16):
        for x in range(16):
            v = int(r16[y, x])
            ur.append([x, y])
            fr.append(F(f"piksel (x={x}, y={y}): {v} → LUT({v}) = {int(eq[y, x])}", rs={"sel": [x, y]}, eq={"n": len(ur), "sel": [x, y]}))
    s6 = L("Petakan", "CLAHE 4: ganti setiap piksel lewat LUT", "I_clahe(x, y) = LUT( I_resize(x, y) )",
           "Pipeline memakai 64 petak; setiap piksel memakai LUT 4 petak terdekat yang diinterpolasi bilinear supaya tidak tampak kotak-kotak. "
           "Satu petak di sini sama PERSIS dengan OpenCV createCLAHE(clip 2,0, grid 1×1).",
           [grid("rs", "I_resize", _g(r16)), grid("eq", "I_clahe", _g(eq), urut=ur)], fr)
    # ---- 7-8. Gaussian σ = 2 (13 ketukan), dua lintasan
    k = kernel_gauss()
    r = len(k) // 2
    refl = lambda i, n_: -i if i < 0 else (2 * (n_ - 1) - i if i >= n_ else i)  # noqa: E731  (BORDER_REFLECT_101)
    E = eq.astype(np.float64)
    Hh = np.zeros_like(E)
    fr, ur = [], []
    for y in range(16):
        for x in range(16):
            idx = [refl(x + i, 16) for i in range(-r, r + 1)]
            Hh[y, x] = float(sum(k[j] * E[y, idx[j]] for j in range(len(k))))
            ur.append([x, y])
            fr.append(F(f"H(x={x}, y={y}) = Σ k(i)·I(x+i, y) = " + " + ".join(f"{k[j]:.3f}·{int(E[y, idx[j]])}" for j in range(len(k)))
                        + f" = {Hh[y, x]:.2f}" + ("  (di tepi: dipantulkan, x−1 → x+1)" if x < r or x > 15 - r else ""),
                        eq={"win": [max(0, x - r), y, min(15, x + r), y], "sel": [x, y]}, hz={"n": len(ur), "sel": [x, y]}))
    s7 = L("Gauss →", "Gaussian 1: rata-rata berbobot mendatar", "k(i) = e^(−i²/2σ²) / Σ e^(−j²/2σ²),  σ = 2,  i = −6 … 6\nH(x, y) = Σ_i k(i)·I(x+i, y)",
           "Kernel Gauss 2D bisa dipisah: mendatar dulu, lalu tegak (hasilnya sama, jauh lebih cepat). Bobot tengah terbesar, makin jauh makin kecil. "
           "Bobot: " + ", ".join(f"{v:.3f}" for v in k),
           [grid("eq", "I_clahe (oranye = 13 tetangga mendatar)", _g(eq)), grid("hz", "H sesudah lintasan mendatar", _g(np.round(Hh)), urut=ur)], fr)
    Vv = np.zeros_like(E)
    hasil_cv = gauss(eq)
    fr, ur = [], []
    for y in range(16):
        for x in range(16):
            idx = [refl(y + i, 16) for i in range(-r, r + 1)]
            Vv[y, x] = float(sum(k[j] * Hh[idx[j], x] for j in range(len(k))))
            ur.append([x, y])
            fr.append(F(f"I_halus(x={x}, y={y}) = Σ k(i)·H(x, y+i) = " + " + ".join(f"{k[j]:.3f}·{Hh[idx[j], x]:.1f}" for j in range(len(k)))
                        + f" = {Vv[y, x]:.2f} → {int(round(Vv[y, x]))} (OpenCV: {int(hasil_cv[y, x])})",
                        hz={"win": [x, max(0, y - r), x, min(15, y + r)], "sel": [x, y]}, hl={"n": len(ur), "sel": [x, y]}))
    beda = int(np.abs(np.round(Vv) - hasil_cv.astype(float)).max())
    s8 = L("Gauss ↓", "Gaussian 2: rata-rata berbobot tegak → I_halus", "I_halus(x, y) = Σ_i k(i)·H(x, y+i)",
           f"Hasil hitung tangan vs OpenCV GaussianBlur: beda maks {beda} level (OpenCV memakai aritmetika fixed-point). "
           "I_halus inilah yang dipakai Otsu Ridlo; I_resize (sebelum CLAHE) dipakai fitur Arya.",
           [grid("hz", "H (oranye = 13 tetangga tegak)", _g(np.round(Hh))), grid("hl", "I_halus", _g(np.round(Vv)), urut=ur)], fr)
    s9 = L("Ringkas", "Rantai pra-proses lengkap", "RGB → Y → resize (rata 2×2) → CLAHE → Gauss σ=2",
           "Dari kiri ke kanan: citra asal, abu-abu, resize, CLAHE (kontras diratakan), halus (noise diredam). Bandingkan bintik noise sebelum dan sesudah Gauss.",
           [grid("a", "RGB", _g(rgb[:, :, 0]), "rgb", rgb=_g(rgb), teks=False, ukuran=9), grid("b", "abu-abu", _g(gray), teks=False, ukuran=9),
            grid("c", "I_resize", _g(r16), teks=False, ukuran=18), grid("d", "I_clahe", _g(eq), teks=False, ukuran=18),
            grid("e", "I_halus", _g(hasil_cv), teks=False, ukuran=18)], [])
    return {"judul": "Afif · pra-proses: grayscale, resize, CLAHE, Gaussian",
            "pengantar": "Rontgen mini 32×32 RGB buatan. Rumus dan fungsi sama dengan paru/tahap1_praproses.py (grayscale, resize_persegi, "
                         "clahe_satu_petak, kernel_gauss, gauss). Setiap piksel bisa dihitung tangan.",
            "param": [["ukuran", "32×32 → 16×16", "512×512 → 256×256", "faktor sama: 2"],
                      ["CLAHE petak", "1 petak 16×16 (256 px)", "8×8 petak 32×32 (1.024 px)", "satu petak = tanpa interpolasi"],
                      ["clip", C.CLAHE_CLIP, C.CLAHE_CLIP, "sama → batas = 2,0·N/256"],
                      ["Gauss σ", C.SMOOTH_SIGMA, C.SMOOTH_SIGMA, "sama (13 ketukan)"]],
            "langkah": [s1, s2, s3, s4, s5, s6, s7, s8, s9]}


# ================================================================ ARYA: 12 fitur dari rontgen mini Ridlo
ARAH = {0: (0, 1), 45: (1, 1), 90: (1, 0), 135: (1, -1)}   # (dy, dx); sama dengan skimage untuk GLCM simetris (dicek di bawah)


def arya() -> dict:
    import simulasi_masking as SM
    R = SM.hitung()
    I = np.array(R["I"], np.uint8)
    M = I.shape[0]
    x0, x1, y0, y1 = R["kotak"]
    K = np.zeros_like(I, bool)
    K[y0:y1 + 1, x0:x1 + 1] = True
    kanan, kiri = np.array(R["kanan"], bool), np.array(R["kiri"], bool)
    seg = {"kotak": K, "kanan": kanan, "kiri": kiri}
    feats, extra = fitur(I, seg)
    z, mu, sd = zscore_toraks(I, K)
    paru = kanan | kiri
    redup = _g(paru)
    # ---- 1. μ dan σ toraks
    fr, ur = [], []
    s_, s2_ = 0.0, 0.0
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            v = int(I[y, x])
            s_ += v
            s2_ += v * v
            ur.append([x, y])
            n = len(ur)
            m = s_ / n
            fr.append(F(f"piksel (x={x}, y={y}) = {v}: n = {n}, ΣI = {s_:.0f}, ΣI² = {s2_:.0f} → μ = ΣI/n = {m:.2f}, "
                        f"σ = √(ΣI²/n − μ²) = {math.sqrt(max(s2_ / n - m * m, 0)):.2f}", I={"n": n, "sel": [x, y]}))
    s1 = L("μ, σ toraks", "Rata-rata dan simpangan baku di kotak toraks K", "μ = (1/n)·Σ_{K} I     σ = √( (1/n)·Σ_{K} I² − μ² )",
           f"Diambil dari citra itu SENDIRI, jadi foto yang lebih terang/gelap tidak mengubah fitur. Hasil: μ = {mu:.2f}, σ = {sd:.2f} "
           f"(n = {int(K.sum())} piksel). Citra = rontgen mini Ridlo (anggap I_resize, sebelum CLAHE).",
           [grid("I", "I di kotak K (redup = belum dijumlah)", _g(I), urut=ur, tunggu="redup", kotak=[x0, x1, y0, y1])], fr)
    # ---- 2. z-score
    fr, ur = [], []
    for nama, reg in (("kanan", kanan), ("kiri", kiri)):
        for y, x in zip(*np.where(reg)):
            ur.append([int(x), int(y)])
            fr.append(F(f"paru {nama} (x={x}, y={y}): z = (I − μ)/σ = ({I[y, x]} − {mu:.2f}) / {sd:.2f} = {z[y, x]:.3f}",
                        I={"sel": [int(x), int(y)]}, z={"n": len(ur), "sel": [int(x), int(y)]}))
    zn = [[(_f(z[y, x], 1) if paru[y, x] else "") for x in range(M)] for y in range(M)]
    s2 = L("z-score", "z-score: seberapa terang dibanding toraks", "z(x, y) = ( I(x, y) − μ ) / σ",
           "z = 0 berarti sama dengan rata-rata toraks; negatif = lebih gelap (udara); positif = lebih putih (bercak/opak).",
           [grid("I", "I", _g(I), redup=redup), grid("z", "z di paru (1 desimal)", zn, "panas", rentang=[-2, 2], divergen=True, urut=ur,
                                                        tunggu="kosong", desimal=1)], fr)
    # ---- 3. median z
    fr, v3 = [], []
    for nama, reg in (("kanan", kanan), ("kiri", kiri)):
        vals = np.sort(z[reg])
        n = len(vals)
        uniq, cnt = np.unique(np.round(vals, 6), return_counts=True)
        kum = np.cumsum(cnt)
        rows = [[f"{u:.3f}", int(c), int(kk)] for u, c, kk in zip(uniq, cnt, kum)]
        med = float(np.median(vals))
        tgt = [n // 2 + 1] if n % 2 else [n // 2, n // 2 + 1]
        hi = [int(np.searchsorted(kum, t)) for t in tgt]
        v3.append(rows)
        fr.append(F(f"paru {nama}: n = {n} piksel diurutkan. " + (f"n ganjil → median = nilai ke-{tgt[0]}" if n % 2 else
                                                                  f"n genap → median = rata-rata nilai ke-{tgt[0]} dan ke-{tgt[1]}")
                    + f" = {med:.3f} = fitur {nama}_median", md={"v": len(v3) - 1, "hl": sorted(set(hi))}))
        assert abs(med - feats[f"{nama}_median"]) < 1e-9
    s3 = L("median", "median z per paru", "median = nilai tengah sesudah diurutkan",
           "Median tidak terpengaruh beberapa piksel ekstrem. Tabel: nilai z berbeda, banyaknya, dan jumlah kumulatif (untuk menemukan urutan tengah).",
           [tabel("md", "nilai z terurut", ["z", "banyak", "kumulatif"], v3[0], versi=v3)], fr)
    # ---- 4. std
    fr, ur = [], []
    for nama, reg in (("kanan", kanan), ("kiri", kiri)):
        v = I[reg].astype(np.float64)
        m = v.mean()
        fr.append(F(f"paru {nama}: rata-rata Ī = ΣI/n = {v.sum():.0f}/{len(v)} = {m:.3f}", I={"n": len(ur)}))
        acc = 0.0
        for k, (y, x) in enumerate(zip(*np.where(reg))):
            acc += (I[y, x] - m) ** 2
            ur.append([int(x), int(y)])
            fr.append(F(f"paru {nama} (x={x}, y={y}): (I − Ī)² = ({I[y, x]} − {m:.2f})² = {(I[y, x] - m) ** 2:.2f}; Σ = {acc:.1f}; "
                        f"std = √(Σ/{k + 1}) = {math.sqrt(acc / (k + 1)):.3f}", I={"n": len(ur), "sel": [int(x), int(y)]}))
        assert abs(math.sqrt(acc / len(v)) - feats[f"{nama}_std"]) < 1e-9
        fr.append(F(f"paru {nama}: std = √({acc:.1f}/{len(v)}) = {feats[f'{nama}_std']:.3f} = fitur {nama}_std", I={"n": len(ur)}))
    s4 = L("std", "simpangan baku kecerahan per paru", "std = √( (1/n)·Σ (I − Ī)² )",
           "Paru sehat cenderung rata; bercak, kavitas, atau iga yang tertutup bercak membuat kecerahannya belang → std naik.",
           [grid("I", "I di paru (redup = belum dihitung)", _g(I), urut=ur, tunggu="redup", redup=redup)], fr)
    # ---- 5. GLCM (paru kanan, 4 arah)
    step = 256 // C.GLCM_LEVELS
    q = I // step
    lv = sorted(set(int(v) for v in q[paru]))
    pos = {v: i for i, v in enumerate(lv)}
    qn = [[(int(q[y, x]) if paru[y, x] else "") for x in range(M)] for y in range(M)]
    akum = {a: [] for a in ARAH}
    fr = []
    hit = {a: np.zeros((len(lv), len(lv)), int) for a in ARAH}
    for y, x in zip(*np.where(kanan)):
        for a, (dy, dx) in ARAH.items():
            yy, xx = y + dy, x + dx
            if not (0 <= yy < M and 0 <= xx < M and kanan[yy, xx]):
                continue
            i, j = pos[int(q[y, x])], pos[int(q[yy, xx])]
            akum[a] += [[j, i, 1], [i, j, 1]]
            hit[a][i, j] += 1
            hit[a][j, i] += 1
            st = {f"g{b}": {"n": len(akum[b])} for b in ARAH}
            st[f"g{a}"]["sel"] = [j, i]
            st["q"] = {"sel": [int(x), int(y)], "hl": [[int(xx), int(yy)]]}
            fr.append(F(f"arah {a}°: piksel (x={x}, y={y}) q = {q[y, x]} dan tetangga (x={xx}, y={yy}) q = {q[yy, xx]} → "
                        f"G[{q[y, x]},{q[yy, xx]}] +1 dan G[{q[yy, xx]},{q[y, x]}] +1 (simetris) → G[{q[y, x]},{q[yy, xx]}] = {hit[a][i, j]}", **st))
    _, gm = None, None
    # cek dengan skimage (cara pipeline)
    qq = (I // step).astype(np.uint8) + 1
    qq[~kanan] = 0
    for a in ARAH:
        ref = graycomatrix(qq, [1], [np.deg2rad(a)], levels=C.GLCM_LEVELS + 1, symmetric=True)[1:, 1:, 0, 0]
        assert np.array_equal(ref[np.ix_(lv, lv)], hit[a]) and ref.sum() == hit[a].sum(), a
    lbl = [str(v) for v in lv]
    s5 = L("GLCM", "GLCM paru kanan: hitung pasangan bertetangga di 4 arah",
           f"q = I // {step}  ({C.GLCM_LEVELS} level)\nG_θ[a, b] = banyak pasangan (piksel q=a, tetangga arah θ q=b), keduanya di paru, simetris",
           f"Hanya level yang muncul yang ditampilkan ({', '.join(lbl)}); level lain semuanya 0. Pasangan yang tetangganya di luar paru tidak dihitung. "
           "Hasil sama persis dengan skimage graycomatrix (dicek).",
           [grid("q", "q = I // 8 di paru", qn, "polos", redup=redup)] +
           [grid(f"g{a}", f"G {a}°", _g(hit[a]), "panas", rentang=[0, int(max(h.max() for h in hit.values()))], akum=akum[a], baris=lbl, kolom=lbl, ukuran=34)
            for a in ARAH], fr)
    # ---- 6. homogenitas
    fr, rows = [], []
    Hs = []
    for a in ARAH:
        P = hit[a] / hit[a].sum()
        ii, jj = np.meshgrid(lv, lv, indexing="ij")
        H = float((P / (1 + (ii - jj) ** 2)).sum())
        Hs.append(H)
        suku = [f"{P[i, j]:.4f}/(1+{(lv[i] - lv[j]) ** 2})" for i in range(len(lv)) for j in range(len(lv)) if hit[a][i, j]]
        rows.append([f"{a}°", int(hit[a].sum()), f"{H:.4f}"])
        fr.append(F(f"arah {a}°: P = G/ΣG (ΣG = {hit[a].sum()}); H = Σ P[a,b]/(1+(a−b)²) = " + " + ".join(suku) + f" = {H:.4f}",
                    hm={"n": len(rows), "hl": [len(rows) - 1]}))
    rows.append(["rata-rata 4 arah", "", f"{np.mean(Hs):.4f}"])
    assert abs(np.mean(Hs) - feats["kanan_glcm_homogen"]) < 1e-9
    fr.append(F(f"kanan_glcm_homogen = ({' + '.join(f'{h:.4f}' for h in Hs)})/4 = {np.mean(Hs):.4f}. "
                f"Paru kiri dengan cara sama = {feats['kiri_glcm_homogen']:.4f}.", hm={"n": len(rows), "hl": [len(rows) - 1]}))
    s6 = L("Homogenitas", "Homogenitas GLCM", "P = G / ΣG\nH = Σ_a Σ_b P[a, b] / (1 + (a − b)²)",
           "Pasangan bertetangga dengan nilai sama (a = b) dihitung penuh; makin beda, makin kecil sumbangannya. Tekstur halus → H mendekati 1; "
           "belang → H turun.",
           [tabel("hm", "homogenitas per arah", ["arah", "ΣG", "H"], rows, urut=True)], fr)
    # ---- 7. kasar lokal 7×7
    kas = extra["kasar"]
    w_ = C.LOCAL_WIN // 2
    fr, ur = [], []
    for y, x in zip(*np.where(paru)):
        win = I[y - w_:y + w_ + 1, x - w_:x + w_ + 1].astype(np.float64)
        m, m2 = win.mean(), (win ** 2).mean()
        s = math.sqrt(max(m2 - m * m, 0))
        assert abs(s / sd - kas[y, x]) < 1e-6
        ur.append([int(x), int(y)])
        fr.append(F(f"jendela 7×7 di (x={x}, y={y}): rata = {m:.2f}, rata kuadrat = {m2:.1f} → σ_lokal = √({m2:.1f} − {m:.2f}²) = {s:.2f} "
                    f"→ ÷ σ_toraks {sd:.2f} = {kas[y, x]:.3f}", I={"win": [int(x) - w_, int(y) - w_, int(x) + w_, int(y) + w_], "sel": [int(x), int(y)]},
                    ks={"n": len(ur), "sel": [int(x), int(y)]}))
    for nama, reg in (("kanan", kanan), ("kiri", kiri)):
        v = np.sort(kas[reg])
        p = 0.9 * (len(v) - 1)
        lo = int(math.floor(p))
        val = v[lo] + (p - lo) * (v[min(lo + 1, len(v) - 1)] - v[lo])
        assert abs(val - feats[f"{nama}_kasar_lokal"]) < 1e-9
        fr.append(F(f"paru {nama}: {len(v)} nilai diurutkan; persentil 90 = posisi 0,9·({len(v)}−1) = {p:.1f} → antara ke-{lo} ({v[lo]:.3f}) dan "
                    f"ke-{lo + 1} ({v[min(lo + 1, len(v) - 1)]:.3f}) → {val:.3f} = fitur {nama}_kasar_lokal", ks={"n": len(ur)}))
    kn = [[(_f(kas[y, x], 2) if paru[y, x] else "") for x in range(M)] for y in range(M)]
    s7 = L("kasar lokal", "kekasaran lokal: simpangan baku jendela 7×7", "σ_lokal = √( E[I²] − E[I]² ) di jendela 7×7,  dibagi σ_toraks\nfitur = persentil 90 di paru",
           "Bercak kecil, nodul, atau kavitas membuat jendela di sekitarnya belang. Persentil 90 = 'daerah paling kasar', tidak terpengaruh 1 piksel ekstrem.",
           [grid("I", "I (oranye = jendela 7×7)", _g(I), redup=redup),
            grid("ks", "σ_lokal / σ_toraks", kn, "panas", rentang=[0, float(np.max(kas[paru]))], urut=ur, tunggu="kosong", desimal=2)], fr)
    # ---- 8. 12 fitur
    rumus = {"median": "median z", "std": "std I", "glcm_homogen": "rata 4 arah H", "kasar_lokal": "persentil 90 σ_lokal",
             "luas": "|paru| / |K|"}
    rows, fr = [], []
    for nm in FEATURE_NAMES:
        side, ft = nm.split("_", 1)
        if side == "asim":
            a_, b_ = feats[f"kanan_{ft}"], feats[f"kiri_{ft}"]
            cara = f"|{a_:.4f} − {b_:.4f}|"
        elif ft == "luas":
            reg = kanan if side == "kanan" else kiri
            cara = f"{int(reg.sum())} / {int(K.sum())}"
        else:
            cara = rumus[ft]
        rows.append([nm, cara, f"{feats[nm]:.4f}"])
        fr.append(F(f"{nm} = {cara} = {feats[nm]:.4f}", ft={"n": len(rows), "hl": [len(rows) - 1]}))
    s8 = L("12 fitur", "12 fitur → diserahkan ke Wuli", "5 fitur × 2 paru + |kanan − kiri| luas + |kanan − kiri| median = 12",
           "Semua angka di tabel dihitung fungsi fitur() pipeline pada rontgen mini; setiap langkah sebelumnya mencocokkannya (assert).",
           [tabel("ft", "fitur rontgen mini", ["fitur", "cara", "nilai"], rows, urut=True)], fr)
    return {"judul": "Arya · fitur: z-score, median, std, GLCM, kekasaran lokal, luas",
            "pengantar": "Memakai rontgen mini 28×28 dan masker paru hasil simulasi Ridlo, jadi alurnya bersambung. Semua angka dihitung "
                         "fungsi pipeline paru/tahap3_fitur.py (fitur, zscore_toraks, peta_kasar, GLCM skimage) dan dicek ulang.",
            "param": [["citra", "rontgen mini 28×28 (dianggap I_resize)", "I_resize 256×256", "data mini"],
                      ["level GLCM", f"I // {step} ({C.GLCM_LEVELS} level)", f"I // {step} ({C.GLCM_LEVELS} level)", "sama"],
                      ["jendela kasar", f"{C.LOCAL_WIN}×{C.LOCAL_WIN}", f"{C.LOCAL_WIN}×{C.LOCAL_WIN}", "sama"]],
            "langkah": [s1, s2, s3, s4, s5, s6, s7, s8]}


# ================================================================ WULI: logistic regression
def wuli(df: pd.DataFrame, model: dict, stat: pd.DataFrame | None = None) -> dict:
    lat = df[(df["bagian"] == "latih") & df["seg_ok"]]
    if stat is not None and len(stat):
        dua = list(stat.assign(j=(stat["auc_satu_fitur"] - 0.5).abs()).sort_values("j", ascending=False)["fitur"].head(2))
    else:
        dua = ["kanan_median", "kiri_median"]
    mini = pd.concat([lat[lat["label"] == 1].sample(4, random_state=7), lat[lat["label"] == 0].sample(8, random_state=7)]).reset_index(drop=True)
    X = mini[dua].to_numpy(float)
    y = mini["label"].to_numpy(int)
    n = len(y)
    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)
    lr = LogisticRegression(C=C.LR_C, class_weight="balanced", max_iter=5000, tol=1e-10).fit(Xs, y)
    w_sk, b_sk = lr.coef_[0], float(lr.intercept_[0])
    sw = np.where(y == 1, n / (2 * y.sum()), n / (2 * (n - y.sum())))
    nm = [d.replace("_", " ") for d in dua]
    warna = [TB_W if v else NO_W for v in y]
    kel = lambda i: sel("TB" if y[i] else "Normal", warna[i])  # noqa: E731
    # ---- 1. data
    rows = [[i + 1, mini.at[i, "file"], kel(i), f"{X[i, 0]:.3f}", f"{X[i, 1]:.3f}"] for i in range(n)]
    xr = [float(X[:, 0].min()), float(X[:, 0].max())]
    yr = [float(X[:, 1].min()), float(X[:, 1].max())]
    pad = lambda r: [r[0] - 0.1 * (r[1] - r[0]), r[1] + 0.1 * (r[1] - r[0])]  # noqa: E731
    fr = [F(f"citra {i + 1}: {mini.at[i, 'file']} ({'TB' if y[i] else 'Normal'}): {nm[0]} = {X[i, 0]:.3f}, {nm[1]} = {X[i, 1]:.3f}",
            dt={"n": i + 1, "hl": [i]}, sp={"n": i + 1, "hl": [i]}) for i in range(n)]
    titik = [[_f(X[i, 0], 4), _f(X[i, 1], 4), int(y[i])] for i in range(n)]
    s1 = L("Data", f"Data latih mini: {y.sum()} TB + {n - y.sum()} Normal, 2 fitur",
           "x = (x₁, x₂) fitur;  y = 1 (TB) atau 0 (Normal)",
           f"Diambil acak dari data LATIH asli (fitur hasil Arya). Supaya bisa digambar, hanya 2 fitur yang paling memisahkan: {nm[0]} dan {nm[1]} "
           "(model asli memakai 12).",
           [tabel("dt", "data", ["no", "file", "kelas", nm[0], nm[1]], rows, urut=True),
            plot("sp", "sebaran (pink = TB, biru = Normal)", xr=pad(xr), yr=pad(yr), sumbu=nm, titik=titik, urut_titik=True)], fr)
    # ---- 2. standardisasi
    mu, sd = sc.mean_, sc.scale_
    rows = [[i + 1, kel(i), f"{Xs[i, 0]:.3f}", f"{Xs[i, 1]:.3f}"] for i in range(n)]
    fr = [F(f"rata-rata latih: μ₁ = {mu[0]:.4f}, μ₂ = {mu[1]:.4f}; simpangan baku: σ₁ = {sd[0]:.4f}, σ₂ = {sd[1]:.4f} (dari data LATIH saja)", st={"n": 0})]
    for i in range(n):
        fr.append(F(f"citra {i + 1}: x'₁ = ({X[i, 0]:.3f} − {mu[0]:.3f})/{sd[0]:.3f} = {Xs[i, 0]:.3f};  x'₂ = ({X[i, 1]:.3f} − {mu[1]:.3f})/{sd[1]:.3f} = {Xs[i, 1]:.3f}",
                    st={"n": i + 1, "hl": [i]}, ss={"n": i + 1, "hl": [i]}))
    tit2 = [[_f(Xs[i, 0], 4), _f(Xs[i, 1], 4), int(y[i])] for i in range(n)]
    R2 = [-2.6, 2.6]
    s2 = L("Standardisasi", "Standardisasi: semua fitur ke skala yang sama", "x' = (x − μ_latih) / σ_latih",
           "Tanpa ini fitur yang angkanya besar (mis. std 0–60) akan mendominasi fitur yang kecil (mis. luas 0–0,5). μ dan σ dari data latih "
           "dipakai lagi untuk data uji (tidak dihitung ulang → tidak bocor).",
           [tabel("st", "x' (terstandar)", ["no", "kelas", "x'₁", "x'₂"], rows, urut=True),
            plot("ss", "sesudah standardisasi", xr=R2, yr=R2, sumbu=["x'₁", "x'₂"], titik=tit2, urut_titik=True)], fr)
    # ---- 3. belajar: penurunan gradien pada fungsi yang SAMA dengan scikit-learn
    w, b = np.zeros(2), 0.0
    eta = 0.08
    snap = sorted(set([0, 1, 2, 3, 4, 5, 7, 10, 14, 20, 28, 40, 55, 75, 100, 140, 200, 280, 400, 600, 900, 1400, 2000, 3000]))
    J_list, ver, rows, fr = [], [], [], []

    def J(w, b):
        p = 1 / (1 + np.exp(-(Xs @ w + b)))
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return 0.5 * w @ w + C.LR_C * float((sw * -(y * np.log(p) + (1 - y) * np.log(1 - p))).sum()), p

    def garis(w, b):
        if abs(w[1]) < 1e-9:
            return [] if abs(w[0]) < 1e-9 else [{"xy": [[_f(-b / w[0], 4), R2[0]], [_f(-b / w[0], 4), R2[1]]], "c": "#d9a400", "nama": "batas p = 0,5"}]
        return [{"xy": [[R2[0], _f(-(b + w[0] * R2[0]) / w[1], 4)], [R2[1], _f(-(b + w[0] * R2[1]) / w[1], 4)]], "c": "#d9a400", "nama": "batas p = 0,5"}]
    for it in range(max(snap) + 1):
        j, p = J(w, b)
        g = C.LR_C * sw * (p - y)
        gw, gb = w + Xs.T @ g, float(g.sum())
        if it in snap:
            J_list.append([it, _f(j, 4)])
            ver.append({"garis": garis(w, b)})
            rows.append([it, f"{w[0]:.4f}", f"{w[1]:.4f}", f"{b:.4f}", f"{j:.4f}"])
            fr.append(F(f"iterasi {it}: w = ({w[0]:.4f}, {w[1]:.4f}), b = {b:.4f}, J = {j:.4f}. Gradien: ∂J/∂w = w + C·Σ s_i(p_i − y_i)x'_i = "
                        f"({gw[0]:.4f}, {gw[1]:.4f}), ∂J/∂b = {gb:.4f} → langkah: w ← w − {eta}·∂J/∂w",
                        gd={"v": len(ver) - 1}, ls={"m": len(J_list)}, it={"n": len(rows), "hl": [len(rows) - 1]}))
        w, b = w - eta * gw, b - eta * gb
    j, _ = J(w_sk, b_sk)
    fr.append(F(f"scikit-learn (lbfgs) dengan fungsi yang sama: w = ({w_sk[0]:.4f}, {w_sk[1]:.4f}), b = {b_sk:.4f}, J = {j:.4f} → "
                f"sama dengan hasil penurunan gradien di atas (beda maks {max(np.abs(w - w_sk).max(), abs(b - b_sk)):.1e}).",
                gd={"v": len(ver) - 1}, ls={"m": len(J_list)}, it={"n": len(rows)}))
    s3 = L("Belajar", "Belajar w dan b: turunkan log-loss sedikit demi sedikit",
           "J(w, b) = ½·‖w‖² + C·Σ_i s_i·[ −y_i·ln p_i − (1−y_i)·ln(1−p_i) ]\ns_i = n / (2·n_kelas)  (class_weight balanced):  TB "
           f"{sw[y == 1][0]:.2f}, Normal {sw[y == 0][0]:.2f}\nw ← w − η·∂J/∂w,  b ← b − η·∂J/∂b",
           "Garis kuning = batas keputusan (p = 0,5). Setiap iterasi garis bergeser ke arah yang mengurangi kesalahan. ½‖w‖² = penalti L2 (C = 1) "
           "supaya bobot tidak meledak. scikit-learn memakai algoritme lbfgs yang lebih cepat, tetapi meminimalkan fungsi yang SAMA.",
           [plot("gd", "batas keputusan", xr=R2, yr=R2, sumbu=["x'₁", "x'₂"], titik=tit2, garis=ver[-1]["garis"], versi=ver),
            plot("ls", "J turun per iterasi", xr=[0, max(snap)], yr=[0, max(v for _, v in J_list) * 1.05], sumbu=["iterasi", "J"], logx=True,
                 garis=[{"xy": J_list, "c": TB_W, "nama": "J", "ungkap": True}]),
            tabel("it", "riwayat", ["iterasi", "w₁", "w₂", "b", "J"], rows, urut=True)], fr)
    # ---- 4. prediksi satu citra
    k = int(np.argmax(y))
    s = b_sk + w_sk @ Xs[k]
    p = 1 / (1 + math.exp(-s))
    ss = np.linspace(-6, 6, 61)
    fr = [F(f"citra {k + 1}: x' = ({Xs[k, 0]:.3f}, {Xs[k, 1]:.3f})", sg={}),
          F(f"s = b + w₁·x'₁ + w₂·x'₂ = {b_sk:.4f} + {w_sk[0]:.4f}·{Xs[k, 0]:.3f} + {w_sk[1]:.4f}·{Xs[k, 1]:.3f} = {s:.4f}", sg={}),
          F(f"p = 1/(1 + e^(−s)) = 1/(1 + e^({-s:.4f})) = {p:.4f} → peluang TB {p:.1%}", sg={"v": 0})]
    s4 = L("Prediksi", "Skor satu citra: jumlahkan, lalu sigmoid", "s = b + Σ w_j·x'_j\np = σ(s) = 1 / (1 + e^(−s))",
           "Sigmoid mengubah angka berapa pun menjadi 0–1. s = 0 → p = 0,5; s besar positif → p mendekati 1.",
           [plot("sg", "sigmoid", xr=[-6, 6], yr=[0, 1], sumbu=["s", "p"],
                 garis=[{"xy": [[_f(v, 2), _f(1 / (1 + math.exp(-v)), 4)] for v in ss], "c": "#9fb0ff", "nama": "σ(s)"}], titik=[[_f(s, 3), _f(p, 4), 1]],
                 versi=[{"titik": [[_f(s, 3), _f(p, 4), 1]]}])], fr)
    # ---- 5. threshold
    P = lr.predict_proba(Xs)[:, 1]
    tb = np.sort(P[y == 1])
    kk = int(np.floor((1 - C.TARGET_SENSITIVITY) * len(tb)))
    thr = float(tb[kk])
    fr = [F(f"skor TB diurutkan naik: {', '.join(f'{v:.3f}' for v in tb)}", th={})]
    fr.append(F(f"k = ⌊(1 − {C.TARGET_SENSITIVITY})·{len(tb)}⌋ = {kk} TB boleh terlewat → threshold = skor TB ke-{kk + 1} terendah = {thr:.3f}",
                th={"v": 0}))
    pr = P >= thr
    fr.append(F(f"di data latih mini: sensitivitas = {int((pr & (y == 1)).sum())}/{int(y.sum())}, spesifisitas = {int((~pr & (y == 0)).sum())}/{int((y == 0).sum())}. "
                f"Model asli: threshold {model['threshold']:.3f} dipilih dengan cara sama di 3.000+ data latih.", th={"v": 0}))
    s5 = L("Threshold", "Pilih threshold supaya ≥ 90% TB tertangkap", f"k = ⌊(1 − {C.TARGET_SENSITIVITY})·n_TB⌋;  threshold = skor TB urutan ke-(k+1) terendah",
           "Untuk skrining TB lebih baik salah curiga daripada melewatkan pasien. Threshold dipilih di data LATIH; data uji tidak disentuh.",
           [plot("th", "skor p per citra (pink = TB)", xr=[0, 1], yr=[-0.5, 1.5], sumbu=["p", "kelas"],
                 titik=[[_f(P[i], 4), int(y[i]), int(y[i])] for i in range(n)], vline=[{"x": _f(thr, 4), "t": f"threshold {thr:.3f}"}], versi=[{"vline": [{"x": _f(thr, 4), "t": f"threshold {thr:.3f}"}]}])], fr)
    # ---- 6. model asli
    sc_, lr_ = model["scaler"], model["lr"]
    rows = [[f, f"{sc_.mean_[i]:.4f}", f"{sc_.scale_[i]:.4f}", f"{lr_.coef_[0][i]:+.4f}"] for i, f in enumerate(FEATURE_NAMES)]
    order = np.argsort(-np.abs(lr_.coef_[0]))
    fr = [F(f"{FEATURE_NAMES[i]}: bobot {lr_.coef_[0][i]:+.4f} → " + ("naik = lebih curiga TB" if lr_.coef_[0][i] > 0 else "naik = lebih Normal"),
            bb={"hl": [int(i)]}) for i in order]
    fr.append(F(f"intercept b = {float(lr_.intercept_[0]):+.4f}; threshold = {model['threshold']:.4f}", bb={}))
    s6 = L("Model asli", "Model asli: 12 bobot", "s = b + Σ_{j=1..12} w_j·(x_j − μ_j)/σ_j",
           "Cara hitungnya sama dengan model mini, hanya dengan 12 fitur. Urutan bingkai = bobot terbesar (paling berpengaruh) dulu.",
           [tabel("bb", "bobot model asli", ["fitur", "μ latih", "σ latih", "bobot w"], rows)], fr)
    return {"judul": "Wuli · logistic regression: standardisasi, belajar bobot, sigmoid, threshold",
            "pengantar": f"Data latih mini 12 citra ASLI (4 TB + 8 Normal) dengan 2 fitur ({nm[0]}, {nm[1]}). Fungsi tujuan, class_weight, dan C "
                         "sama dengan paru/tahap4_model.py; hasil penurunan gradien dicocokkan dengan scikit-learn.",
            "param": [["fitur", f"2 ({nm[0]}, {nm[1]})", "12", "supaya bisa digambar 2D"], ["data latih", "12 citra", f"{model.get('n_latih', '3.000+')} citra", "diambil acak"],
                      ["C (L2)", C.LR_C, C.LR_C, "sama"], ["class_weight", "balanced", "balanced", "sama"],
                      ["target sensitivitas", C.TARGET_SENSITIVITY, C.TARGET_SENSITIVITY, "sama"]],
            "langkah": [s1, s2, s3, s4, s5, s6]}


# ================================================================ BRYAN: evaluasi
def bryan(df: pd.DataFrame, model: dict) -> dict:
    thr = float(model["threshold"])
    uji = df[(df["bagian"] == "uji") & df["seg_ok"]].copy()
    uji["pred"] = uji["skor"] >= thr
    ambil = {(1, True): 3, (1, False): 1, (0, False): 6, (0, True): 2}
    parts = []
    for (lab, pr), k in ambil.items():
        g = uji[(uji["label"] == lab) & (uji["pred"] == pr)]
        if (lab, pr) == (0, False) and (g["sumber"] == "NLM").sum() >= 3:      # supaya NLM punya TB dan Normal (AUC per sumber)
            nlm = g[g["sumber"] == "NLM"].sample(3, random_state=3)
            parts += [nlm, g.drop(nlm.index).sample(k - 3, random_state=3)]
            continue
        parts.append(g.sample(min(k, len(g)), random_state=3))
    mini = pd.concat(parts).sample(frac=1, random_state=4).reset_index(drop=True)
    y, p = mini["label"].to_numpy(int), mini["skor"].to_numpy(float)
    n = len(y)
    kel = lambda i: sel("TB" if y[i] else "Normal", TB_W if y[i] else NO_W)  # noqa: E731
    # ---- 1. data uji
    rows = [[i + 1, mini.at[i, "file"], kel(i), mini.at[i, "sumber"], f"{p[i]:.3f}"] for i in range(n)]
    titik = [[_f(p[i], 4), int(y[i]), int(y[i])] for i in range(n)]
    fr = [F(f"citra {i + 1}: {mini.at[i, 'file']}, kelas sebenarnya {'TB' if y[i] else 'Normal'}, skor model p = {p[i]:.3f}",
            du={"n": i + 1, "hl": [i]}, sk={"n": i + 1, "hl": [i]}) for i in range(n)]
    s1 = L("Data uji", "Data uji mini: skor model pada citra yang tidak pernah dilihat", "p = skor model (peluang TB);  threshold = " + f"{thr:.3f}",
           f"12 citra ASLI dari 20% data uji (dipilih supaya ada semua jenis hasil). Skor dari model asli; threshold dari Wuli.",
           [tabel("du", "data uji mini", ["no", "file", "kelas", "sumber", "skor p"], rows, urut=True),
            plot("sk", "skor per kelas (garis = threshold)", xr=[0, 1], yr=[-0.5, 1.5], sumbu=["skor p", "kelas (1 = TB)"], titik=titik, urut_titik=True,
                 vline=[{"x": _f(thr, 4), "t": "threshold"}])], fr)
    # ---- 2. confusion matrix
    cm = confusion(y, p, thr)
    ak, fr = [], []
    posisi = {"TP": (0, 0), "FN": (1, 0), "FP": (0, 1), "TN": (1, 1)}
    for i in range(n):
        pr = p[i] >= thr
        st = "TP" if pr and y[i] else "FN" if y[i] else "FP" if pr else "TN"
        x_, y_ = posisi[st]
        ak.append([x_, y_, 1])
        fr.append(F(f"citra {i + 1}: p = {p[i]:.3f} {'≥' if pr else '<'} {thr:.3f} → prediksi {'TB' if pr else 'Normal'}; sebenarnya "
                    f"{'TB' if y[i] else 'Normal'} → {st}", du={"hl": [i]}, cm={"n": len(ak), "sel": [x_, y_]}))
    s2 = L("Confusion", "Confusion matrix: hitung satu per satu", "TP = TB tertangkap · FN = TB terlewat\nTN = Normal benar · FP = Normal dikira TB",
           "Baris = kelas sebenarnya, kolom = prediksi.",
           [tabel("du", "data uji", ["no", "file", "kelas", "sumber", "skor p"], rows),
            grid("cm", "confusion matrix", [[cm["TP"], cm["FN"]], [cm["FP"], cm["TN"]]], "panas", rentang=[0, n // 2], akum=ak,
                 baris=["sebenarnya TB", "sebenarnya Normal"], kolom=["prediksi TB", "prediksi Normal"], ukuran=60)], fr)
    # ---- 3. metrik
    fr = [F(f"akurasi = (TP + TN)/semua = ({cm['TP']} + {cm['TN']})/{n} = {cm['akurasi']:.3f}", mt={"hl": [0]}),
          F(f"sensitivitas = TP/(TP + FN) = {cm['TP']}/({cm['TP']} + {cm['FN']}) = {cm['sensitivitas']:.3f}: berapa persen TB tertangkap", mt={"hl": [1]}),
          F(f"spesifisitas = TN/(TN + FP) = {cm['TN']}/({cm['TN']} + {cm['FP']}) = {cm['spesifisitas']:.3f}: berapa persen Normal benar", mt={"hl": [2]}),
          F(f"pembanding 'selalu Normal': akurasi {(y == 0).mean():.3f} tetapi sensitivitas 0. Karena itu akurasi saja tidak cukup.", mt={"hl": [3]})]
    s3 = L("Metrik", "Akurasi, sensitivitas, spesifisitas", "akurasi = (TP+TN)/n\nsensitivitas = TP/(TP+FN)\nspesifisitas = TN/(TN+FP)",
           "Fungsi confusion() pipeline.",
           [tabel("mt", "metrik", ["metrik", "rumus", "nilai"],
                  [["akurasi", f"({cm['TP']}+{cm['TN']})/{n}", f"{cm['akurasi']:.3f}"],
                   ["sensitivitas", f"{cm['TP']}/{cm['TP'] + cm['FN']}", f"{cm['sensitivitas']:.3f}"],
                   ["spesifisitas", f"{cm['TN']}/{cm['TN'] + cm['FP']}", f"{cm['spesifisitas']:.3f}"],
                   ["selalu Normal", f"{int((y == 0).sum())}/{n}", f"{(y == 0).mean():.3f}"]])], fr)
    # ---- 4. ROC
    roc = titik_roc(y, p)
    fr = []
    for k, r in enumerate(roc):
        fr.append(F(("mulai: threshold di atas semua skor → tidak ada yang disebut TB → (FPR, TPR) = (0, 0)" if k == 0 else
                     f"threshold = {r['thr']:.3f}: TPR = sensitivitas = {r['tpr']:.3f}, FPR = 1 − spesifisitas = {r['fpr']:.3f}"),
                    rc={"m": k + 1}))
    s4 = L("ROC", "Kurva ROC: geser threshold dari tinggi ke rendah", "TPR = TP/(TP+FN),  FPR = FP/(FP+TN)",
           "Setiap threshold = satu titik. Makin melengkung ke kiri atas makin baik; garis diagonal = menebak acak.",
           [plot("rc", "ROC", xr=[0, 1], yr=[0, 1], sumbu=["FPR (1 − spesifisitas)", "TPR (sensitivitas)"],
                 garis=[{"xy": [[0, 0], [1, 1]], "c": "#9aa0b8", "putus": True, "nama": "acak"},
                        {"xy": [[_f(r["fpr"], 4), _f(r["tpr"], 4)] for r in roc], "c": TB_W, "nama": "ROC", "ungkap": True, "titik": True}])], fr)
    # ---- 5. AUC pasangan
    stb, sno = p[y == 1], p[y == 0]
    ap = auc_pasangan(stb, sno)
    Mx = np.array([v for _, _, v in ap["pasangan"]]).reshape(len(stb), len(sno))
    fr, ur = [], []
    tot = 0.0
    for i in range(len(stb)):
        for j in range(len(sno)):
            tot += Mx[i, j]
            ur.append([j, i])
            fr.append(F(f"TB {stb[i]:.3f} vs Normal {sno[j]:.3f}: " + ("TB lebih tinggi → 1" if Mx[i, j] == 1 else "sama → 0,5" if Mx[i, j] == 0.5 else "TB lebih rendah → 0")
                        + f"; jumlah sejauh ini {tot:g}", au={"n": len(ur), "sel": [j, i]}))
    fr.append(F(f"AUC = {tot:g} / ({len(stb)}·{len(sno)}) = {ap['auc']:.4f}. Rumus peringkat (Mann-Whitney) memberi hasil sama: {auc_rank(y, p):.4f}", au={"n": len(ur)}))
    s5 = L("AUC", "AUC = peluang skor TB acak > skor Normal acak", "AUC = (1/(n₁·n₀))·Σ_i Σ_j [s_TB,i > s_N,j]  (seri = ½)",
           "Bandingkan SETIAP pasangan TB–Normal. AUC tidak bergantung threshold: hanya urutan skor yang penting.",
           [grid("au", "pasangan (baris = TB, kolom = Normal)", [[_f(v, 1) for v in r] for r in Mx], "panas", rentang=[0, 1], urut=ur,
                 tunggu="kosong", baris=[f"{v:.2f}" for v in stb], kolom=[f"{v:.2f}" for v in sno], ukuran=40, desimal=1)], fr)
    # ---- 6. bootstrap
    rng = np.random.default_rng(C.SEED)
    aucs, cnts, ver, hv, fr = [], [], [], [], []
    bins = np.linspace(0, 1, 21)
    for b in range(C.N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            if b < 25:
                fr.append(F(f"sampel {b + 1}: semua yang terambil satu kelas → dilewati (AUC tidak terdefinisi)", bs={"v": len(cnts) - 1 if cnts else 0}))
            continue
        a = auc_rank(y[idx], p[idx])
        aucs.append(a)
        if b < 25:
            c = np.bincount(idx, minlength=n)
            cnts.append([c.tolist()])
            hv.append(np.histogram(aucs, bins)[0].tolist())
            fr.append(F(f"sampel {b + 1}: ambil {n} citra ACAK DENGAN pengembalian (angka = berapa kali terambil; 0 = tidak terambil) → AUC = {a:.3f}",
                        bs={"v": len(cnts) - 1}, hb={"v": len(hv) - 1}))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    hv.append(np.histogram(aucs, bins)[0].tolist())
    fr.append(F(f"{len(aucs)} AUC bootstrap (dari {C.N_BOOTSTRAP} sampel; yang satu kelas dilewati) → persentil 2,5 = {lo:.3f}, persentil 97,5 = {hi:.3f}. "
                f"Selang 95% AUC = {lo:.3f}–{hi:.3f}. Lebar karena data mini hanya 12 citra.", bs={"v": len(cnts) - 1}, hb={"v": len(hv) - 1}))
    s6 = L("Bootstrap", "Selang kepercayaan 95% dengan bootstrap", f"ulangi {C.N_BOOTSTRAP}×: ambil n citra acak dengan pengembalian → hitung AUC\nCI 95% = persentil 2,5 dan 97,5",
           "Seberapa yakin kita dengan angka AUC, mengingat data uji terbatas? Data uji 'dikocok ulang' berkali-kali. Seed sama dengan pipeline.",
           [grid("bs", "berapa kali tiap citra terambil", cnts[-1], "panas", rentang=[0, 4], versi=cnts, kolom=[str(i + 1) for i in range(n)], ukuran=28),
            batang("hb", "sebaran AUC bootstrap", hv[-1], label=[f"{v:.1f}" if k % 4 == 0 else "" for k, v in enumerate(bins[:-1])], versi=hv)], fr)
    # ---- 7. per sumber
    ps = per_sumber(mini.assign(skor=p), thr)
    rows = [[r.sumber, r.n, r.n_tb, r.n_normal, "-" if pd.isna(r.auc) else f"{r.auc:.3f}"] for r in ps.itertuples()]
    fr = [F(f"{r[0]}: {r[1]} citra ({r[2]} TB, {r[3]} Normal) → AUC {r[4]}" + (" (hanya satu kelas → AUC tidak bisa dihitung)" if r[4] == "-" else ""),
            ps={"n": k + 1, "hl": [k]}) for k, r in enumerate(rows)]
    fr.append(F("Di data asli hanya NLM yang punya TB dan Normal sekaligus. Kalau AUC di NLM saja tetap tinggi, model memang melihat paru, "
                "bukan 'gaya foto' rumah sakit.", ps={"n": len(rows)}))
    s7 = L("Per sumber", "Per sumber: apakah model menyontek asal rumah sakit?", "AUC dihitung terpisah per sumber",
           "Fungsi per_sumber() pipeline.", [tabel("ps", "kinerja per sumber", ["sumber", "n", "TB", "Normal", "AUC"], rows, urut=True)], fr)
    return {"judul": "Bryan · evaluasi: confusion matrix, metrik, ROC, AUC, bootstrap, per sumber",
            "pengantar": "12 citra ASLI dari data uji dengan skor model asli dan threshold Wuli. Fungsi sama dengan paru/tahap5_evaluasi.py "
                         "(confusion, titik_roc, auc_pasangan, auc_rank, per_sumber; bootstrap dengan seed yang sama).",
            "param": [["data uji", "12 citra", "20% data (± 840)", "dipilih supaya ada TP, FN, TN, FP"],
                      ["bootstrap", C.N_BOOTSTRAP, C.N_BOOTSTRAP, "sama"], ["threshold", f"{thr:.3f}", f"{thr:.3f}", "sama (dari Wuli)"]],
            "langkah": [s1, s2, s3, s4, s5, s6, s7]}


def tambah_kenapa(k: str, t: dict) -> dict:
    """Tempel 'kenapa' tahap dan ('kenapa', 'data') setiap langkah dari materi.KENAPA_TAHAP (satu sumber teks)."""
    from materi import KENAPA_TAHAP
    K = KENAPA_TAHAP[k]
    t["kenapa"] = K["tahap"]
    for l_ in t["langkah"]:
        l_["kenapa"], l_["data"] = K["langkah"][l_["kode"]]
    return t


def semua(df: pd.DataFrame, model: dict, stat: pd.DataFrame | None = None) -> dict:
    T = {"mia": mia(), "afif": afif(), "arya": arya(), "wuli": wuli(df, model, stat), "bryan": bryan(df, model)}
    return {k: tambah_kenapa(k, t) for k, t in T.items()}
