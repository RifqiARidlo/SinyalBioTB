"""Video simulasi mini per tahap (Mia, Afif, Arya, Wuli, Bryan) untuk presentasi.

Isi video = data yang SAMA dengan pemutar di demo HTML dan aplikasi (simulasi_tahap.py): setiap langkah menampilkan
kenapa langkah itu dilakukan, data apa yang dihitung, rumus, lalu panel (grid / tabel / batang / plot) yang bergerak
bingkai demi bingkai seperti tombol ▶ Putar. Panel digambar ulang dengan PIL mengikuti simulasi_pemutar.js.
Video ditulis dengan penulis MP4 yang sama dengan animasi masking Ridlo (animasi_masking.ke_mp4).
Tidak mengubah pipeline.
"""
from __future__ import annotations

import math
import re

import numpy as np
from PIL import Image, ImageDraw

import animasi_masking as AM

W_FRAME, H_FRAME = AM.W_FRAME, AM.H_FRAME
BG = (15, 19, 40)
INK = (230, 233, 255)
MUTED = (154, 165, 200)
LINE = (43, 51, 102)
KOSONG = (17, 23, 58)
SURFACE = (28, 34, 66)
TB, NO, OR, PINK, EMAS = (227, 64, 124), (47, 107, 240), (255, 140, 26), (227, 64, 124), (217, 164, 0)
HIJAU, BIRU_M = (63, 211, 163), (159, 176, 255)
NAMA = {"mia": "Mia", "afif": "Afif", "arya": "Arya", "wuli": "Wuli", "bryan": "Bryan"}

_EMOJI = re.compile("[\U0001F000-\U0001FFFF☀-➿️‍]")


def _bersih(t) -> str:
    """Font video (DejaVu) tidak punya emoji: dibuang."""
    return _EMOJI.sub("", str(t if t is not None else "")).strip()


def _hex(c) -> tuple:
    if isinstance(c, (list, tuple)):
        return tuple(int(v) for v in c[:3])
    c = str(c).lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4)) if len(c) >= 6 else MUTED


def _campur(c, a: float, bawah=BG) -> tuple:
    return tuple(int(round(bawah[i] * (1 - a) + c[i] * a)) for i in range(3))


def _fmt(v, d=None) -> str:
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int, float)):
        if d is not None:
            return f"{v:.{d}f}"
        if float(v).is_integer():
            return str(int(v))
        return repr(round(v * 100) / 100)
    return _bersih(v)


def _lerp(a, b, t):
    return tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))


def _panas(v, lo, hi, div):
    t = (v - lo) / (hi - lo) if hi > lo else 0
    t = max(0.0, min(1.0, t))
    if div:
        return _lerp((47, 107, 240), (240, 242, 250), t * 2) if t < .5 else _lerp((240, 242, 250), (227, 64, 124), (t - .5) * 2)
    st = [(16, 24, 64), (61, 90, 254), (63, 211, 163), (255, 224, 102)]
    k = min(2, int(t * 3))
    return _lerp(st[k], st[k + 1], t * 3 - k)


def _terang(c) -> bool:
    return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2] > 140


def _teks_tengah(d, cx, cy, t, font, fill):
    w = d.textlength(t, font=font)
    d.text((cx - w / 2, cy - font.size * .62), t, font=font, fill=fill)


# ================================================================ panel: ukuran alami (skala s) dan gambar
def _grid_nilai(p, st):
    nilai = p["versi"][st["v"]] if p.get("versi") and st and st.get("v") is not None else p["nilai"]
    H, W = len(nilai), len(nilai[0])
    if p.get("akum"):
        n = st["n"] if st and st.get("n") is not None else len(p["akum"])
        nilai = [[0] * W for _ in range(H)]
        for x, y, dd in p["akum"][:n]:
            nilai[y][x] += dd
    return nilai, H, W


def _grid_ukuran(p, s):
    H, W = len(p["nilai"]), len(p["nilai"][0])
    u = max(3, round((p.get("ukuran") or 18) * s))
    lab = max(9, min(13, round(u * .45)))
    f = AM._f(lab)
    lw = (max(f.getlength(_bersih(b)) for b in p["baris"]) + 6) if p.get("baris") else 0
    hh = lab + 6 if p.get("kolom") else 0
    return int(lw + W * u), int(hh + H * u), (u, lab, int(lw), hh)


def grid(d, ox, oy, p, st, s):
    _, _, (u, lab, lw, hh) = _grid_ukuran(p, s)
    nilai, H, W = _grid_nilai(p, st)
    tunda = None
    if p.get("urut"):
        n = st["n"] if st and st.get("n") is not None else len(p["urut"])
        tunda = {(x, y) for x, y in p["urut"][n:]}
    hl = {tuple(q) for q in (st or {}).get("hl") or []}
    sel = (st or {}).get("sel")
    win = (st or {}).get("win")
    K = p.get("kotak")
    fs = min(16, u * .42)
    teks_on = p.get("teks") is not False and fs >= 7
    fnt = AM._f(max(7, round(fs)), "m")
    fl = AM._f(lab)
    if p.get("kolom"):
        for x, c in enumerate(p["kolom"]):
            _teks_tengah(d, ox + lw + x * u + u / 2, oy + hh / 2 + 1, _bersih(c), fl, MUTED)
    gx, gy = ox + lw, oy + hh
    for y in range(H):
        if p.get("baris"):
            t = _bersih(p["baris"][y])
            d.text((ox + lw - 4 - fl.getlength(t), gy + y * u + u / 2 - lab * .62), t, font=fl, fill=MUTED)
        for x in range(W):
            v = nilai[y][x]
            t = _fmt(v, p.get("desimal") if isinstance(v, (int, float)) else None) if teks_on else ""
            op = 1.0
            fg = (17, 17, 17)
            w_ = p.get("warna")
            if v == "" or v is None:
                bg, t = KOSONG, ""
            elif w_ == "abu":
                bg = (int(v),) * 3
                fg = (17, 17, 17) if v > 120 else (238, 238, 238)
            elif w_ == "rgb":
                bg = _hex(p["rgb"][y][x])
                fg = (17, 17, 17) if _terang(bg) else (238, 238, 238)
            elif w_ == "biner":
                bg, fg = (NO, (255, 255, 255)) if v else (KOSONG, MUTED)
            elif w_ == "panas":
                bg = _panas(v, p["rentang"][0], p["rentang"][1], p.get("divergen"))
                fg = (17, 17, 17) if _terang(bg) else (255, 255, 255)
            elif w_ == "ambang":
                ok = isinstance(v, (int, float)) and v <= p["ambang"]
                bg, fg = ((255, 92, 154), (255, 255, 255)) if ok else (_campur((150, 160, 200), .18), INK)
            else:
                bg, fg = _campur((150, 160, 200), .14), INK
            if tunda and (x, y) in tunda:
                tg = p.get("tunggu")
                if tg == "kosong":
                    bg, t = KOSONG, ""
                elif tg == "redup":
                    op = .3
                else:
                    bg, fg, t = (255, 255, 255), (184, 189, 210), "?" if teks_on else ""
            if p.get("redup") and not p["redup"][y][x]:
                op = min(op, .35)
            if op < 1:
                bg, fg = _campur(bg, op), _campur(fg, op)
            x0, y0 = gx + x * u, gy + y * u
            d.rectangle([x0, y0, x0 + u - 1, y0 + u - 1], fill=bg, outline=_campur((120, 130, 170), .22, bg) if u >= 6 else None)
            if t:
                _teks_tengah(d, x0 + u / 2, y0 + u / 2, t, fnt, fg)
            lw2 = max(2, round(2 * s))
            if K:
                if y == K[2] and K[0] <= x <= K[1]:
                    d.rectangle([x0, y0, x0 + u - 1, y0 + lw2 - 1], fill=EMAS)
                if y == K[3] and K[0] <= x <= K[1]:
                    d.rectangle([x0, y0 + u - lw2, x0 + u - 1, y0 + u - 1], fill=EMAS)
                if x == K[0] and K[2] <= y <= K[3]:
                    d.rectangle([x0, y0, x0 + lw2 - 1, y0 + u - 1], fill=EMAS)
                if x == K[1] and K[2] <= y <= K[3]:
                    d.rectangle([x0 + u - lw2, y0, x0 + u - 1, y0 + u - 1], fill=EMAS)
            if sel and sel[0] == x and sel[1] == y:
                d.rectangle([x0, y0, x0 + u - 1, y0 + u - 1], outline=PINK, width=max(2, round(3 * s)))
            elif (x, y) in hl:
                d.rectangle([x0, y0, x0 + u - 1, y0 + u - 1], outline=OR, width=max(2, round(2 * s)))
    if win:
        a, b, c, e = win
        d.rectangle([gx + a * u, gy + b * u, gx + (c + 1) * u - 1, gy + (e + 1) * u - 1], outline=OR, width=max(2, round(3 * s)))


def _sel_teks(c) -> str:
    if isinstance(c, dict):
        return _bersih(c.get("t", ""))
    return _fmt(c) if isinstance(c, (int, float)) else _bersih(c)


def _tabel_ukuran(p, s):
    fs = max(8, min(19, round(14 * s)))
    f, fb = AM._f(fs), AM._f(fs, "b")
    pad = max(2, round(7 * s))
    semua = [p["baris"]] + list(p.get("versi") or [])
    ncol = len(p["kolom"])
    lebar = [fb.getlength(_bersih(k)) for k in p["kolom"]]
    tinggi_baris = []
    for rows in semua:
        for i, r in enumerate(rows):
            h = fs + 2 * pad
            for j, c in enumerate(r[:ncol]):
                if isinstance(c, dict) and c.get("img"):
                    n = len(c["img"])
                    lebar[j] = max(lebar[j], n * max(2, round(3 * s)))
                    h = max(h, n * max(2, round(3 * s)) + pad)
                else:
                    lebar[j] = max(lebar[j], f.getlength(_sel_teks(c)) + (16 if isinstance(c, dict) and c.get("c") else 0))
            if rows is p["baris"]:
                tinggi_baris.append(h)
    nb = max(len(r) for r in semua)
    while len(tinggi_baris) < nb:
        tinggi_baris.append(fs + 2 * pad)
    lebar = [w + 2 * pad for w in lebar]
    return int(sum(lebar)), int(fs + 2 * pad + sum(tinggi_baris)), (fs, pad, lebar, tinggi_baris)


def tabel(d, ox, oy, p, st, s):
    _, _, (fs, pad, lebar, tb) = _tabel_ukuran(p, s)
    f, fb = AM._f(fs), AM._f(fs, "b")
    rows = p["versi"][st["v"]] if p.get("versi") and st and st.get("v") is not None else p["baris"]
    n = st["n"] if p.get("urut") and st and st.get("n") is not None else len(rows)
    hl = set((st or {}).get("hl") or [])
    W = sum(lebar)
    x = ox
    for j, k in enumerate(p["kolom"]):
        d.text((x + pad, oy + pad - 2), _bersih(k), font=fb, fill=MUTED)
        x += lebar[j]
    y = oy + fs + 2 * pad
    d.line([ox, y - 1, ox + W, y - 1], fill=LINE, width=1)
    for i, r in enumerate(rows):
        h = tb[i] if i < len(tb) else fs + 2 * pad
        if i < n and i in hl:
            d.rectangle([ox, y, ox + W, y + h - 1], fill=_campur(OR, .22))
        x = ox
        for j in range(len(p["kolom"])):
            c = r[j] if j < len(r) else ""
            if i >= n:
                d.text((x + pad, y + pad - 2), "…", font=f, fill=_campur(INK, .25))
            elif isinstance(c, dict) and c.get("img"):
                k = max(2, round(3 * s))
                arr = np.asarray(c["img"], np.uint8)
                im = Image.fromarray(arr).convert("RGB").resize((arr.shape[1] * k, arr.shape[0] * k), Image.NEAREST)
                d._image.paste(im, (int(x + pad), int(y + pad / 2)))
            elif isinstance(c, dict) and c.get("c"):
                t = _bersih(c.get("t", ""))
                w = f.getlength(t) + 14
                d.rounded_rectangle([x + pad - 2, y + pad - 3, x + pad - 2 + w, y + pad + fs + 1], radius=fs, fill=_hex(c["c"]))
                d.text((x + pad + 5, y + pad - 2), t, font=f, fill=(255, 255, 255))
            else:
                d.text((x + pad, y + pad - 2), _sel_teks(c), font=f, fill=INK)
            x += lebar[j]
        y += h
        d.line([ox, y - 1, ox + W, y - 1], fill=LINE, width=1)


def _batang_ukuran(p, s):
    return int(560 * s), int(180 * s), None


def batang(d, ox, oy, p, st, s):
    v = p["versi"][st["v"]] if p.get("versi") and st and st.get("v") is not None else p["nilai"]
    if p.get("akum"):
        n = st["n"] if st and st.get("n") is not None else len(p["akum"])
        v = [0] * len(v)
        for i, dd in p["akum"][:n]:
            v[i] += dd
    flat = [q for r in (p.get("versi") or []) for q in r]
    ym = max([1] + list(p["nilai"]) + flat + ([p["garis_h"]["y"]] if p.get("garis_h") else [])) * 1.08
    W, H, L, B = 560 * s, 180 * s, 30 * s, 22 * s
    n = len(v)
    bw = (W - L - 6 * s) / n
    hl = set((st or {}).get("hl") or [])
    f = AM._f(max(9, round(10 * s)), "m")
    yy = lambda q: oy + H - B - (q / ym) * (H - B - 8 * s)  # noqa: E731
    d.line([ox + L, oy + H - B, ox + W, oy + H - B], fill=_campur(INK, .3), width=1)
    d.text((ox + 2, yy(ym / 1.08) - 6), _fmt(round(ym / 1.08)), font=f, fill=MUTED)
    d.text((ox + 2, oy + H - B - 10), "0", font=f, fill=MUTED)
    for i, q in enumerate(v):
        c = OR if i in hl else (_hex(p["warna"][i]) if p.get("warna") else (125, 143, 255))
        x0 = ox + L + i * bw + (1 if bw > 4 else 0)
        if q > 0:
            d.rectangle([x0, yy(q), x0 + max(1, bw - (2 if bw > 4 else 0)) - 1, oy + H - B], fill=c)
        if p.get("label") and i < len(p["label"]) and p["label"][i] != "":
            _teks_tengah(d, ox + L + i * bw + bw / 2, oy + H - 8 * s, _bersih(p["label"][i]), f, MUTED)
        if bw > 14 * s and q > 0:
            _teks_tengah(d, ox + L + i * bw + bw / 2, yy(q) - 7 * s, _fmt(q), f, MUTED)
    if p.get("garis_h"):
        gy = yy(p["garis_h"]["y"])
        x = ox + L
        while x < ox + W:
            d.line([x, gy, min(x + 5 * s, ox + W), gy], fill=PINK, width=max(1, round(1.5 * s)))
            x += 9 * s
        t = _bersih(p["garis_h"]["t"])
        d.text((ox + W - 4 - f.getlength(t), gy - 14 * s), t, font=f, fill=PINK)


def _plot_ukuran(p, s):
    return int(430 * s), int(300 * s), None


def _putus(d, pts, c, w, on=5, off=4):
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        L = math.hypot(x1 - x0, y1 - y0)
        if L == 0:
            continue
        k, t = 0.0, True
        while k < L:
            k2 = min(L, k + (on if t else off))
            if t:
                d.line([x0 + (x1 - x0) * k / L, y0 + (y1 - y0) * k / L, x0 + (x1 - x0) * k2 / L, y0 + (y1 - y0) * k2 / L], fill=c, width=w)
            k, t = k2, not t


def plot(d, ox, oy, p, st, s):
    st = st or {}
    ov = p["versi"][st["v"]] if p.get("versi") and st.get("v") is not None else {}
    garis = ov.get("garis") or p.get("garis") or []
    titik = ov.get("titik") or p.get("titik") or []
    vline = ov.get("vline") or p.get("vline") or []
    W, H, L, B, T, Rm = 430 * s, 300 * s, 46 * s, 38 * s, 10 * s, 10 * s
    lx = (lambda x: math.log10(1 + max(0, x))) if p.get("logx") else (lambda x: x)
    x0, x1 = lx(p["xr"][0]), lx(p["xr"][1])
    y0, y1 = p["yr"]
    X = lambda x: ox + L + (lx(x) - x0) / ((x1 - x0) or 1) * (W - L - Rm)  # noqa: E731
    Y = lambda y: oy + H - B - (y - y0) / ((y1 - y0) or 1) * (H - B - T)  # noqa: E731
    f = AM._f(max(9, round(10 * s)), "m")
    d.rectangle([ox + L, oy + T, ox + W - Rm, oy + H - B], outline=_campur(INK, .25))
    for k in range(5):
        yv = y0 + (y1 - y0) * k / 4
        t = _fmt(round(yv * 100) / 100)
        d.text((ox + L - 4 - f.getlength(t), Y(yv) - 6 * s), t, font=f, fill=MUTED)
        xv = (10 ** (x0 + (x1 - x0) * k / 4) - 1) if p.get("logx") else p["xr"][0] + (p["xr"][1] - p["xr"][0]) * k / 4
        _teks_tengah(d, X(xv), oy + H - B + 12 * s, _fmt(round(xv) if p.get("logx") else round(xv * 100) / 100), f, MUTED)
    if p.get("sumbu"):
        _teks_tengah(d, ox + (L + W) / 2, oy + H - 8 * s, _bersih(p["sumbu"][0]), f, MUTED)
        t = _bersih(p["sumbu"][1])
        im = Image.new("RGBA", (int(f.getlength(t)) + 4, f.size + 6), (0, 0, 0, 0))
        ImageDraw.Draw(im).text((2, 1), t, font=f, fill=MUTED)
        im = im.rotate(90, expand=True)
        d._image.paste(im, (int(ox + 2), int(oy + (T + H - B) / 2 - im.size[1] / 2)), im)
    lw = max(2, round(2 * s))
    for gi, g in enumerate(garis):
        pts = g["xy"]
        if g.get("ungkap") and st.get("m") is not None:
            pts = pts[:st["m"]]
        c = _hex(g.get("c") or "#9fb0ff")
        P = [(X(a), Y(b)) for a, b in pts]
        if len(P) > 1:
            if g.get("putus"):
                _putus(d, P, c, lw, 5 * s, 4 * s)
            else:
                d.line(P, fill=c, width=lw, joint="curve")
        if (g.get("titik") or (g.get("ungkap") and pts and st.get("m") is not None)) and P:
            r = 4 * s
            d.ellipse([P[-1][0] - r, P[-1][1] - r, P[-1][0] + r, P[-1][1] + r], fill=c)
        if g.get("nama"):
            d.text((ox + L + 6 * s, oy + T + 4 * s + gi * 13 * s), "— " + _bersih(g["nama"]), font=f, fill=c)
    for vl in vline:
        xx = X(vl["x"])
        _putus(d, [(xx, oy + T), (xx, oy + H - B)], EMAS, lw, 4 * s, 3 * s)
        if vl.get("t"):
            d.text((xx + 4 * s, oy + T + 2 * s), _bersih(vl["t"]), font=f, fill=EMAS)
    n = st["n"] if p.get("urut_titik") and st.get("n") is not None else len(titik)
    hl = set(st.get("hl") or [])
    for i, t in enumerate(titik[:n]):
        c = TB if t[2] == 1 else NO if t[2] == 0 else (154, 160, 184)
        r = (7 if i in hl else 5) * s
        cx, cy = X(t[0]), Y(t[1])
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=c, outline=OR if i in hl else (255, 255, 255), width=max(1, round((3 if i in hl else 1) * s)))


GAMBAR = {"grid": (_grid_ukuran, grid), "tabel": (_tabel_ukuran, tabel), "batang": (_batang_ukuran, batang), "plot": (_plot_ukuran, plot)}
JUDUL_H = 22


# ================================================================ tata letak panel
def tata_letak(panel: list, lebar: int, tinggi: int) -> list:
    """Cari skala terbesar supaya semua panel muat di kotak (lebar × tinggi): satu baris atau dua baris."""
    def coba(baris):
        gap = 18
        s_best = 9.0
        for grp in baris:
            ws = [GAMBAR[p["tipe"]][0](p, 1.0)[0] for p in grp]
            s_best = min(s_best, (lebar - gap * (len(grp) - 1)) / max(1, sum(ws)))
        hs = [max(GAMBAR[p["tipe"]][0](p, 1.0)[1] for p in grp) for grp in baris]
        s_best = min(s_best, (tinggi - JUDUL_H * len(baris) - gap * (len(baris) - 1)) / max(1, sum(hs)))
        return min(s_best, 2.2), baris
    def muat(s, baris):
        """Ukuran sebenarnya (huruf tabel punya batas minimum, jadi tidak selalu sebanding dengan s)."""
        ws = [sum(GAMBAR[p["tipe"]][0](p, s)[0] for p in grp) + 18 * (len(grp) - 1) for grp in baris]
        hs = sum(max(GAMBAR[p["tipe"]][0](p, s)[1] for p in grp) + JUDUL_H + 18 for grp in baris) - 18
        return max(ws) <= lebar and hs <= tinggi

    opsi = [coba([panel])]
    if len(panel) > 1:
        k = math.ceil(len(panel) / 2)
        opsi.append(coba([panel[:k], panel[k:]]))
    for j, (s, baris) in enumerate(opsi):
        while s > .15 and not muat(s, baris):
            s *= .94
        opsi[j] = (s, baris)
    s, baris = max(opsi, key=lambda o: o[0])
    out, y = [], 0
    for grp in baris:
        ukuran = [GAMBAR[p["tipe"]][0](p, s)[:2] for p in grp]
        tot = sum(w for w, _ in ukuran) + 18 * (len(grp) - 1)
        x = max(0, (lebar - tot) / 2)
        hmax = max(h for _, h in ukuran)
        for p, (w, h) in zip(grp, ukuran):
            out.append((p, int(x), int(y), s))
            x += w + 18
        y += JUDUL_H + hmax + 18
    return out


# ================================================================ bingkai
def _tulis(d, x, y, teks, font, fill, lebar, batas_y=None, jarak=None):
    jarak = jarak or int(font.size * 1.35)
    for ln in AM._bungkus(d, _bersih(teks), font, lebar):
        if batas_y is not None and y + jarak > batas_y:
            break
        d.text((x, y), ln, font=font, fill=fill)
        y += jarak
    return y


def _pita(d, kode, i):
    cw = (W_FRAME - 48) / len(kode)
    for j, kk in enumerate(kode):
        cx = 24 + j * cw
        on = j == i
        d.rounded_rectangle([cx + 2, H_FRAME - 44, cx + cw - 2, H_FRAME - 14], radius=6,
                            fill=(255, 211, 77) if on else ((48, 58, 104) if j < i else SURFACE))
        t = _bersih(kk)
        tw = d.textlength(t, font=AM._f(14, "b"))
        d.text((cx + (cw - tw) / 2, H_FRAME - 38), t, font=AM._f(14, "b"), fill=(20, 20, 20) if on else (201, 207, 240))


def _kotak_teks(d, x, y, w, baris, font, isi=SURFACE, tepi=(60, 70, 120), warna=(255, 255, 255), kiri=None):
    jr = int(font.size * 1.4)
    h = 12 + jr * len(baris)
    d.rectangle([x, y, x + w, y + h], fill=isi, outline=tepi)
    if kiri:
        d.rectangle([x, y, x + 3, y + h], fill=kiri)
    for j, ln in enumerate(baris):
        d.text((x + 10, y + 6 + jr * j), ln, font=font, fill=warna)
    return y + h


def bingkai_judul(k: str, t: dict) -> Image.Image:
    img = Image.new("RGB", (W_FRAME, H_FRAME), BG)
    d = ImageDraw.Draw(img)
    d.text((48, 40), "TBChestXray · simulasi hitung tangan", font=AM._f(20, "b"), fill=BIRU_M)
    y = _tulis(d, 48, 80, t["judul"], AM._f(36, "b"), INK, W_FRAME - 96)
    y += 20
    d.text((48, y), "Kenapa tahap ini dilakukan?", font=AM._f(24, "b"), fill=HIJAU)
    y = _tulis(d, 48, y + 38, t.get("kenapa", ""), AM._f(22), INK, W_FRAME - 96)
    y += 18
    y = _tulis(d, 48, y, t.get("pengantar", ""), AM._f(17), MUTED, W_FRAME - 96, H_FRAME - 120)
    y = max(y + 14, H_FRAME - 110)
    d.text((48, y - 4), "Langkah:", font=AM._f(16, "b"), fill=MUTED)
    _pita(d, [l_["kode"] for l_ in t["langkah"]], -1)
    return img


def bingkai(k: str, t: dict, i: int, f, tinggi_teks: int, letak: list) -> Image.Image:
    """Satu bingkai video: langkah i, bingkai f (None = hasil akhir)."""
    l_ = t["langkah"][i]
    img = Image.new("RGB", (W_FRAME, H_FRAME), BG)
    d = ImageDraw.Draw(img)
    d.text((24, 12), f"TBChestXray · simulasi {NAMA[k]}", font=AM._f(17, "b"), fill=BIRU_M)
    N = len(l_["frames"])
    info = f"langkah {i + 1}/{len(t['langkah'])}" + (f" · bingkai {f + 1}/{N}" if f is not None else (" · hasil akhir" if N else ""))
    d.text((W_FRAME - 24 - d.textlength(info, font=AM._f(15)), 14), info, font=AM._f(15), fill=MUTED)
    # kolom kiri: kode, judul, kenapa, data, teks
    lx, lw, bawah = 24, 410, H_FRAME - 56
    d.text((lx, 42), _bersih(l_["kode"]), font=AM._f(30, "b"), fill=(255, 211, 77))
    y = _tulis(d, lx, 82, l_["judul"], AM._f(20, "b"), INK, lw) + 8
    d.text((lx, y), "Kenapa langkah ini?", font=AM._f(16, "b"), fill=HIJAU)
    y = _tulis(d, lx, y + 22, l_.get("kenapa", ""), AM._f(15), INK, lw, bawah) + 8
    if y < bawah - 40:
        d.text((lx, y), "Data yang dihitung:", font=AM._f(16, "b"), fill=BIRU_M)
        y = _tulis(d, lx, y + 22, l_.get("data", ""), AM._f(15), INK, lw, bawah) + 8
    if y < bawah - 40:
        _tulis(d, lx, y, l_.get("teks", ""), AM._f(14), MUTED, lw, bawah)
    # kolom kanan: rumus, teks bingkai, panel
    rx = lx + lw + 26
    rw = W_FRAME - rx - 24
    fm = AM._f(15, "m")
    rl = []
    for ln in _bersih(l_["rumus"]).split("\n"):
        rl += AM._bungkus(d, ln, fm, rw - 20)
    y = _kotak_teks(d, rx, 42, rw, rl, fm) + 8
    fr = l_["frames"][f] if f is not None else None
    tb = _bersih(fr["t"]) if fr else ("Hasil akhir langkah ini." if N else "Ringkasan langkah (tanpa animasi).")
    ft = AM._f(14, "m")
    bl = AM._bungkus(d, tb, ft, rw - 20)
    bl = (bl + [""] * tinggi_teks)[:max(tinggi_teks, 1)]
    y = _kotak_teks(d, rx, y, rw, bl, ft, isi=_campur(PINK, .13), tepi=_campur(PINK, .4), warna=INK, kiri=PINK) + 10
    for p, px, py, s in letak:
        st = fr["p"].get(p["id"]) if fr else None
        d.text((rx + px, y + py), _bersih(p.get("judul", "")), font=AM._f(14), fill=MUTED)
        GAMBAR[p["tipe"]][1](d, rx + px, y + py + JUDUL_H, p, st, s)
    _pita(d, [q["kode"] for q in t["langkah"]], i)
    return img


def _pilih_bingkai(N: int, maks: int = 40) -> list:
    if N <= maks:
        return list(range(N))
    return sorted({int(round(v)) for v in np.linspace(0, N - 1, maks)})


def bingkai_semua(k: str, t: dict, judul_ms: int = 9000, baca_ms: int = 3500, tahan_ms: int = 4500):
    """Daftar (gambar, lama tampil ms): kartu judul, lalu setiap langkah: bingkai pertama ditahan (membaca 'kenapa'),
    bingkai bergerak, lalu hasil akhir ditahan. Langkah tanpa bingkai ditampilkan diam lebih lama."""
    out = [(bingkai_judul(k, t), judul_ms)]
    d = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    for i, l_ in enumerate(t["langkah"]):
        N = len(l_["frames"])
        pilih = _pilih_bingkai(N)
        rx = 24 + 410 + 26
        rw = W_FRAME - rx - 24
        ft = AM._f(14, "m")
        th = max([len(AM._bungkus(d, _bersih(l_["frames"][f]["t"]), ft, rw - 20)) for f in pilih] + [1])
        th = min(th, 4)
        fm = AM._f(15, "m")
        nr = sum(len(AM._bungkus(d, ln, fm, rw - 20)) for ln in _bersih(l_["rumus"]).split("\n"))
        atas = 42 + 12 + int(15 * 1.4) * nr + 8 + 12 + int(14 * 1.4) * th + 10
        letak = tata_letak(l_["panel"], rw, H_FRAME - 56 - atas)
        if not N:
            out.append((bingkai(k, t, i, None, th, letak), tahan_ms + 4000))
            continue
        ms = 1300 if N <= 12 else 900 if N <= 30 else 220
        for j, f in enumerate(pilih):
            out.append((bingkai(k, t, i, f, th, letak), (baca_ms if j == 0 else 0) + ms))
        out.append((bingkai(k, t, i, None, th, letak), tahan_ms))
    return out


def ke_mp4(frames, path):
    return AM.ke_mp4(frames, path)


def poster(k: str, t: dict, kolom: int = 3, sisi: int = 420) -> Image.Image:
    """Semua langkah dalam satu gambar: hasil akhir panel terakhir (bukan tabel) setiap langkah, seperti galeri pemutar."""
    L = t["langkah"]
    baris = math.ceil(len(L) / kolom)
    kepala = 90
    img = Image.new("RGB", (kolom * sisi + 24, kepala + baris * (sisi + 70) + 10), BG)
    d = ImageDraw.Draw(img)
    _tulis(d, 16, 14, t["judul"], AM._f(24, "b"), INK, img.size[0] - 32)
    for i, l_ in enumerate(L):
        p = next((q for q in reversed(l_["panel"]) if q["tipe"] != "tabel"), l_["panel"][0])
        x0, y0 = 12 + (i % kolom) * sisi, kepala + (i // kolom) * (sisi + 70)
        d.rounded_rectangle([x0 + 4, y0, x0 + sisi - 4, y0 + sisi + 62], radius=10, outline=LINE)
        (p_, px, py, s), = tata_letak([p], sisi - 24, sisi - 40)
        py += max(0, (sisi - 40 - GAMBAR[p["tipe"]][0](p, s)[1] - JUDUL_H) // 2)
        GAMBAR[p["tipe"]][1](d, x0 + 12 + px, y0 + 10 + py, p, None, s)
        _tulis(d, x0 + 12, y0 + sisi - 14, f"{i + 1}. {l_['kode']} · {l_['judul']}", AM._f(14, "b"), INK, sisi - 24, y0 + sisi + 60)
    return img
