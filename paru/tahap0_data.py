"""TAHAP 0 - DATA: INVENTARIS, GAMBAR KEMBAR, PEMBAGIAN 80/20      Penanggung jawab: MIA

Tujuan: tahu persis data apa yang dipakai, dan membaginya tanpa bocor.

  1. Inventaris     jumlah citra per kelas, ukuran, kanal, sumber rumah sakit (dari metadata.xlsx)
  2. Gambar kembar  pHash: citra 32x32 -> DCT -> 8x8 frekuensi rendah -> bit = (nilai > median) -> 64 bit
                    jarak Hamming = jumlah bit berbeda; <= 5 dianggap kembar
                    salinan identik dibuang; kembar lain dijadikan satu GRUP
  3. Kelas timpang  700 TB vs 3.500 Normal: model bodoh "selalu Normal" sudah akurat 83%
                    -> akurasi saja menipu, perlu sensitivitas, spesifisitas, AUC
  4. Bagi 80/20     sekali, bertingkat per kelas (proporsi TB sama di latih dan uji),
                    satu grup kembar selalu di sisi yang sama (kalau tidak, model bisa "hafal" foto)
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C
from .tahap1_praproses import baca_abu
from .umum import log, parallel_map

POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


# ---------------------------------------------------------------- 1. inventaris
def label_dari_path(path: Path, root: Path) -> int | None:
    for part in reversed(path.relative_to(root).parts[:-1]):
        name = part.lower()
        if "normal" in name:
            return 0
        if "tuber" in name or name in ("tb", "tbc"):
            return 1
    return None


def temukan_citra(root: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in C.IMAGE_EXTENSIONS:
            lab = label_dari_path(path, root)
            if lab is not None:
                rows.append({"path": str(path), "file": path.name, "label": lab})
    if not rows:
        raise SystemExit(f"Tidak ada citra di {root}. Harus ada folder Normal\\ dan Tuberculosis\\ berisi gambar.")
    df = pd.DataFrame(rows)
    df["kelas"] = df["label"].map({0: "Normal", 1: "TB"})
    return df


def sumber_dari_url(url: str) -> str:
    u = str(url).lower()
    if "rsna" in u:
        return "RSNA"
    if "tuberculosis.by" in u or "belarus" in u:
        return "Belarus"
    if any(k in u for k in ("nlm", "nih.gov", "montgomery", "shenzhen", "lhncbc", "openi", "pmc")):
        return "NLM"
    m = re.search(r"https?://([^/]+)", u)
    return m.group(1) if m else "tidak diketahui"


def baca_metadata(root: Path) -> dict:
    """{nama_file_tanpa_ekstensi: url} dari *metadata*.xlsx / .csv."""
    mapping = {}
    for meta in sorted(root.rglob("*")):
        if "metadata" not in meta.name.lower() or meta.suffix.lower() not in (".xlsx", ".csv"):
            continue
        try:
            t = pd.read_csv(meta) if meta.suffix.lower() == ".csv" else pd.read_excel(meta)
        except Exception as exc:  # noqa: BLE001
            log(f"  metadata {meta.name} tidak terbaca: {exc}")
            continue
        cols = {c.lower(): c for c in t.columns.astype(str)}
        fc = next((cols[c] for c in cols if "file" in c), None)
        uc = next((cols[c] for c in cols if "url" in c), None)
        if fc and uc:
            for name, url in zip(t[fc].astype(str), t[uc].astype(str)):
                mapping[Path(name.strip()).stem.lower()] = url.strip()
    return mapping


# ---------------------------------------------------------------- 2. pHash
def phash_langkah(gray: np.ndarray) -> dict:
    """pHash langkah demi langkah (demo memakai semua keluaran ini)."""
    small = cv2.resize(gray, (C.PHASH_DCT, C.PHASH_DCT), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(small.astype(np.float32))
    low = dct[:C.PHASH_KEEP, :C.PHASH_KEEP]
    med = float(np.median(low))
    bits = (low > med).ravel()
    return {"kecil": small, "dct": dct, "rendah": low, "median": med, "bits": bits}


def pack_bits(bits: np.ndarray) -> np.uint64:
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return np.uint64(v)


def hamming(a: np.uint64, b: np.uint64) -> int:
    return int(bin(int(a) ^ int(b)).count("1"))


def _periksa_satu(path: str) -> dict:
    try:
        gray, info = baca_abu(path)
        t = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        t = (t - t.mean()) / t.std() if t.std() > 0 else t * 0
        return {"ok": True, **info, "hash": pack_bits(phash_langkah(gray)["bits"]), "thumb": t}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def pasangan_hamming(hashes: np.ndarray, maks: int) -> list[tuple[int, int, int]]:
    """Bandingkan semua pasangan (4.200 citra -> 8,8 juta pasangan, cepat karena XOR + hitung bit)."""
    out = []
    for i in range(len(hashes) - 1):
        d = POPCOUNT[np.bitwise_xor(hashes[i], hashes[i + 1:]).view(np.uint8).reshape(-1, 8)].sum(axis=1)
        out += [(i, i + 1 + int(j), int(d[j])) for j in np.where(d <= maks)[0]]
    return out


class UnionFind:
    """Menggabungkan pasangan kembar menjadi grup. Grup tidak digabung bila melebihi GROUP_MAX anggota."""

    def __init__(self, n: int, cap: int):
        self.parent, self.size, self.cap = list(range(n)), [1] * n, cap

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb and self.size[ra] + self.size[rb] <= self.cap:
            if self.size[ra] < self.size[rb]:
                ra, rb = rb, ra
            self.parent[rb] = ra
            self.size[ra] += self.size[rb]


# ---------------------------------------------------------------- 4. bagi 80/20
def bagi_80_20(df: pd.DataFrame) -> pd.Series:
    """StratifiedGroupKFold 5 bagian, ambil SATU bagian (20%) sebagai uji. Hanya dipakai sekali, bukan cross-validation."""
    n_split = int(round(1 / C.TEST_FRACTION))
    sgkf = StratifiedGroupKFold(n_splits=n_split, shuffle=True, random_state=C.SEED)
    _, te = next(sgkf.split(np.zeros(len(df)), df["label"], df["grup"]))
    bagian = pd.Series("latih", index=df.index)
    bagian.iloc[te] = "uji"
    return bagian


def salin_data_uji(df: pd.DataFrame, tujuan: Path) -> int:
    """Salin citra uji ke data_uji_holdout\\TB dan \\Normal untuk dicoba di aplikasi (drag-and-drop)."""
    if tujuan.exists():
        shutil.rmtree(tujuan)
    n = 0
    for _, r in df[df["bagian"] == "uji"].iterrows():
        d = tujuan / r["kelas"]
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy2(r["path"], d / r["file"])
        n += 1
    return n


def run(dataset_dir: Path, out_dir: Path, workers: int, holdout_dir: Path | None) -> tuple[pd.DataFrame, dict]:
    df = temukan_citra(dataset_dir)
    meta = baca_metadata(dataset_dir)
    df["sumber"] = [sumber_dari_url(meta[Path(f).stem.lower()]) if Path(f).stem.lower() in meta
                    else "tidak diketahui" for f in df["file"]]
    log(f"Tahap 0 (Mia): {len(df)} citra ditemukan ({(df.label == 1).sum()} TB, {(df.label == 0).sum()} Normal)")

    res = parallel_map(_periksa_satu, df["path"].tolist(), workers, "baca + pHash", chunksize=16)
    df["terbaca"] = [r["ok"] for r in res]
    for k in ("tinggi", "lebar", "kanal"):
        df[k] = [r.get(k, 0) for r in res]
    ok = np.where(df["terbaca"])[0]
    hashes = np.array([res[i]["hash"] for i in ok], dtype=np.uint64)
    thumbs = np.stack([res[i]["thumb"] for i in ok])
    df["phash"] = ""
    df.loc[df.index[ok], "phash"] = [f"{int(h):016x}" for h in hashes]

    pairs = []
    for a, b, d in pasangan_hamming(hashes, C.HAMMING_MAX):
        i, j = int(ok[a]), int(ok[b])
        pairs.append({"i": i, "j": j, "file_i": df.at[i, "file"], "file_j": df.at[j, "file"],
                      "kelas_i": df.at[i, "kelas"], "kelas_j": df.at[j, "kelas"], "hamming": d,
                      "r_thumbnail": round(float(thumbs[a] @ thumbs[b] / thumbs.shape[1]), 4)})
    pairs = pd.DataFrame(pairs, columns=["i", "j", "file_i", "file_j", "kelas_i", "kelas_j", "hamming", "r_thumbnail"])
    pairs["identik"] = (pairs["hamming"] == 0) & (pairs["r_thumbnail"] >= C.CORR_DUP)

    df["dipakai"] = df["terbaca"]
    df["alasan_dibuang"] = np.where(df["terbaca"], "", "tidak terbaca")
    for r in pairs[pairs["identik"]].itertuples():
        if r.kelas_i != r.kelas_j:
            for k in (r.i, r.j):
                df.at[k, "dipakai"], df.at[k, "alasan_dibuang"] = False, "identik tapi labelnya beda"
        elif df.at[r.i, "dipakai"] and df.at[r.j, "dipakai"]:
            df.at[r.j, "dipakai"], df.at[r.j, "alasan_dibuang"] = False, f"salinan identik {r.file_i}"
    uf = UnionFind(len(df), C.GROUP_MAX)
    for r in pairs.itertuples():
        if df.at[r.i, "dipakai"] and df.at[r.j, "dipakai"]:
            uf.union(r.i, r.j)
    df["grup"] = [uf.find(k) for k in range(len(df))]

    pakai = df[df["dipakai"]].reset_index(drop=True)
    pakai["bagian"] = bagi_80_20(pakai)
    bocor = int(pakai.groupby("grup")["bagian"].nunique().max() > 1)

    pairs.to_csv(out_dir / "pasangan_kembar.csv", index=False)
    df.drop(columns=["path"]).to_csv(out_dir / "inventaris_semua.csv", index=False)
    pakai.to_csv(out_dir / "pembagian.csv", index=False)

    grp_size = pakai.groupby("grup").size()
    ring = {
        "n_file": int(len(df)), "n_tb_file": int((df.label == 1).sum()), "n_normal_file": int((df.label == 0).sum()),
        "n_tidak_terbaca": int((~df["terbaca"]).sum()),
        "n_pasangan_kembar": int(len(pairs)), "n_identik": int(pairs["identik"].sum()),
        "n_kembar_beda_label": int((pairs["kelas_i"] != pairs["kelas_j"]).sum()),
        "n_dibuang": int((~df["dipakai"]).sum()), "n_dipakai": int(len(pakai)),
        "n_grup_kembar": int((grp_size > 1).sum()), "n_citra_dalam_grup": int(grp_size[grp_size > 1].sum()),
        "ukuran": df.groupby(["tinggi", "lebar"]).size().rename("n").reset_index().to_dict("records"),
        "kanal": df["kanal"].value_counts().to_dict(),
        "sumber": pakai.groupby(["sumber", "kelas"]).size().rename("n").reset_index().to_dict("records"),
        "split": pakai.groupby(["bagian", "kelas"]).size().rename("n").reset_index().to_dict("records"),
        "baseline_selalu_normal": float((pakai.label == 0).mean()),
        "grup_bocor": bocor,
    }
    if holdout_dir is not None:
        ring["n_disalin_holdout"] = salin_data_uji(pakai, holdout_dir)
    sp = {(r["bagian"], r["kelas"]): r["n"] for r in ring["split"]}
    log(f"  kembar: {ring['n_pasangan_kembar']} pasangan, {ring['n_identik']} identik, {ring['n_dibuang']} citra dibuang")
    log(f"  latih: {sp.get(('latih', 'TB'), 0)} TB + {sp.get(('latih', 'Normal'), 0)} Normal | "
        f"uji: {sp.get(('uji', 'TB'), 0)} TB + {sp.get(('uji', 'Normal'), 0)} Normal | grup bocor: {bocor}")
    log(f"  baseline 'selalu Normal' = akurasi {ring['baseline_selalu_normal']:.1%}")
    return pakai, ring
