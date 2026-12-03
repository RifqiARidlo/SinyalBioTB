/* Pemutar simulasi mini bergerak (Mia, Afif, Arya, Wuli, Bryan). Dipakai demo HTML (disisipkan paru/demo.py) DAN
   aplikasi Streamlit (belajar.simulasi_tahap lewat components.html), jadi tampilan dan animasinya sama persis.
   Data dari simulasi_tahap.py:
     tahap   = {judul, pengantar, param: [[nama, mini, pipeline, catatan]], langkah: [...]}
     langkah = {kode, judul, kenapa, data, rumus, teks, panel: [...], frames: [{t, p: {id: keadaan}}]}   (tahap juga punya 'kenapa')
   Panel:
     grid   {nilai 2D, warna: abu|rgb|biner|panas|ambang|polos, rgb, rentang, divergen, ambang, desimal, teks:false,
             kotak [x0,x1,y0,y1], redup 2D, baris/kolom label, ukuran px, urut [[x,y]], tunggu: belum|kosong|redup,
             akum [[x,y,+d]], versi [2D]}            keadaan {n, v, sel [x,y], hl [[x,y]], win [x0,y0,x1,y1]}
     tabel  {kolom, baris, urut, versi}              keadaan {n, v, hl [baris]}
     batang {nilai, label, warna, akum [[i,+d]], versi, garis_h {y,t}}   keadaan {n, v, hl [i]}
     plot   {xr, yr, sumbu, logx, titik [[x,y,kelas]], urut_titik, garis [{xy,c,nama,putus,ungkap,titik}], vline [{x,t}], versi [{garis,titik,vline}]}
                                                     keadaan {n (titik), m (titik garis), v, hl [i]}
   Sel tabel: angka/teks, {t, c} (label berwarna), {img: 2D} (gambar kecil). */
(function () {
  "use strict";
  const CSS = `
.sp{--sp-ink:var(--ink,#e6e9ff);--sp-muted:var(--muted,#9aa5c8);--sp-line:var(--line,#2b3366);--sp-kosong:var(--paper,#11173a);--sp-surface:var(--surface,#1a2150);
  --sp-mono:var(--f-mono,Consolas,"Courier New",monospace);color:var(--sp-ink);display:grid;gap:8px}
.sp p{margin:0}.sp .sp-m{color:var(--sp-muted)}.sp .sp-s{font-size:.86rem}
.sp-steps{display:flex;flex-wrap:wrap;gap:5px}.sp button,.sp select{font:inherit;font-size:.85rem;border:1px solid var(--sp-line);background:var(--sp-surface);color:var(--sp-ink);border-radius:8px;padding:3px 9px;cursor:pointer}
.sp-steps button.on{background:#e8407f;border-color:#e8407f;color:#fff}
.sp-rumus{font-family:var(--sp-mono);font-size:.82rem;background:var(--sp-kosong);border:1px solid var(--sp-line);border-radius:10px;padding:8px 10px;white-space:pre-wrap;line-height:1.6;overflow-x:auto}
.sp-ctl{display:flex;flex-wrap:wrap;gap:6px;align-items:center}.sp-ctl input[type=range]{flex:1 1 160px}
.sp-teks{background:rgba(232,64,127,.13);border-left:3px solid #e8407f;border-radius:8px;padding:6px 10px;font-family:var(--sp-mono);font-size:.8rem;min-height:2.4em;white-space:pre-wrap}
.sp-row{display:flex;flex-wrap:wrap;gap:14px;align-items:flex-start}.sp-row>div{max-width:100%}.sp-scroll{overflow-x:auto;max-width:100%}
.sp-pj{font-size:.8rem;color:var(--sp-muted);margin-bottom:3px}
table.sp-g{border-collapse:collapse;table-layout:fixed;font-family:var(--sp-mono)}
table.sp-g td{padding:0;text-align:center;border:1px solid rgba(120,130,170,.22);cursor:pointer;overflow:hidden;white-space:nowrap}
table.sp-g th{font-weight:400;font-size:9px;color:var(--sp-muted);padding:0 3px;white-space:nowrap}
table.sp-t{border-collapse:collapse;font-size:.8rem}table.sp-t th,table.sp-t td{border-bottom:1px solid var(--sp-line);padding:3px 7px;text-align:left;vertical-align:middle}
table.sp-t th{color:var(--sp-muted);font-weight:600}table.sp-t tr.hl td{background:rgba(255,140,26,.22)}table.sp-t tr.belum td{opacity:.25}
.sp-pill{display:inline-block;border-radius:999px;padding:0 8px;color:#fff;font-size:.78rem}
.sp svg text{fill:var(--sp-muted);font-size:10px;font-family:var(--sp-mono)}
.sp-gal{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:10px}.sp-gal figure{margin:0;border:1px solid var(--sp-line);border-radius:10px;padding:8px;overflow:hidden}
.sp-gal figcaption{font-size:.8rem;margin-top:4px}
.sp-why{background:rgba(63,211,163,.12);border-left:3px solid #3fd3a3;border-radius:8px;padding:6px 10px;font-size:.88rem}.sp-why b{color:#3fd3a3}
.sp-data{background:rgba(125,143,255,.12);border-left:3px solid #7d8fff;border-radius:8px;padding:6px 10px;font-size:.88rem}.sp-data b{color:#9fb0ff}`;
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const TB = "#e3407c", NO = "#2f6bf0", OR = "#ff8c1a", PINK = "#e3407c", EMAS = "#d9a400";
  function css() { if (document.getElementById("sp-css")) return; const s = document.createElement("style"); s.id = "sp-css"; s.textContent = CSS; document.head.appendChild(s); }
  function fmt(v, d) { if (typeof v !== "number") return esc(v); if (d != null) return v.toFixed(d); return Number.isInteger(v) ? String(v) : String(Math.round(v * 100) / 100); }
  function lerp(a, b, t) { return a.map((v, i) => Math.round(v + (b[i] - v) * t)); }
  function panas(v, lo, hi, div) {
    let t = hi > lo ? (v - lo) / (hi - lo) : 0; t = Math.max(0, Math.min(1, t));
    if (div) return t < 0.5 ? lerp([47, 107, 240], [240, 242, 250], t * 2) : lerp([240, 242, 250], [227, 64, 124], (t - 0.5) * 2);
    const st = [[16, 24, 64], [61, 90, 254], [63, 211, 163], [255, 224, 102]], k = Math.min(2, Math.floor(t * 3));
    return lerp(st[k], st[k + 1], t * 3 - k);
  }
  const terang = (c) => 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2] > 140;
  const rgbs = (c) => `rgb(${c[0]},${c[1]},${c[2]})`;

  /* ---------- grid ---------- */
  function grid(p, st, kecil) {
    st = st || {};
    let nilai = p.versi && st.v != null ? p.versi[st.v] : p.nilai;
    const H = nilai.length, W = nilai[0].length;
    if (p.akum) {
      const n = st.n != null ? st.n : p.akum.length;
      nilai = Array.from({ length: H }, () => Array(W).fill(0));
      for (let k = 0; k < n; k++) { const [x, y, d] = p.akum[k]; nilai[y][x] += d; }
    }
    let tunda = null;
    if (p.urut) { const n = st.n != null ? st.n : p.urut.length; tunda = new Set(p.urut.slice(n).map(([x, y]) => x + "," + y)); }
    const hl = new Set((st.hl || []).map(([x, y]) => x + "," + y)), sel = st.sel, win = st.win, K = p.kotak;
    const u = kecil ? Math.max(4, Math.round((p.ukuran || 18) * kecil)) : (p.ukuran || 18), fs = Math.max(6.5, Math.min(12, u * 0.42));
    const tampilTeks = p.teks !== false && !kecil;
    let h = `<table class="sp-g" data-id="${esc(p.id)}">`;
    if (p.kolom && !kecil) h += `<tr><th></th>${p.kolom.map((c) => `<th>${esc(c)}</th>`).join("")}</tr>`;
    for (let y = 0; y < H; y++) {
      h += "<tr>";
      if (p.baris && !kecil) h += `<th>${esc(p.baris[y])}</th>`;
      for (let x = 0; x < W; x++) {
        const v = nilai[y][x], key = x + "," + y;
        let bg, fg = "#111", t = tampilTeks ? fmt(v, typeof v === "number" ? p.desimal : null) : "", op = 1;
        if (v === "" || v == null) { bg = "var(--sp-kosong)"; t = ""; }
        else if (p.warna === "abu") { bg = `rgb(${v},${v},${v})`; fg = v > 120 ? "#111" : "#eee"; }
        else if (p.warna === "rgb") { const c = p.rgb[y][x]; bg = rgbs(c); fg = terang(c) ? "#111" : "#eee"; }
        else if (p.warna === "biner") { bg = v ? NO : "var(--sp-kosong)"; fg = v ? "#fff" : "var(--sp-muted)"; }
        else if (p.warna === "panas") { const c = panas(v, p.rentang[0], p.rentang[1], p.divergen); bg = rgbs(c); fg = terang(c) ? "#111" : "#fff"; }
        else if (p.warna === "ambang") { const ok = typeof v === "number" && v <= p.ambang; bg = ok ? "#ff5c9a" : "rgba(150,160,200,.18)"; fg = ok ? "#fff" : "var(--sp-ink)"; }
        else { bg = "rgba(150,160,200,.14)"; fg = "var(--sp-ink)"; }
        if (tunda && tunda.has(key)) {
          if (p.tunggu === "kosong") { bg = "var(--sp-kosong)"; t = ""; }
          else if (p.tunggu === "redup") op = 0.3;
          else { bg = "#ffffff"; fg = "#b8bdd2"; t = kecil ? "" : "?"; }
        }
        if (p.redup && !p.redup[y][x]) op = Math.min(op, 0.35);
        const sh = [];
        if (K) { if (y === K[2] && x >= K[0] && x <= K[1]) sh.push(`inset 0 2px 0 ${EMAS}`); if (y === K[3] && x >= K[0] && x <= K[1]) sh.push(`inset 0 -2px 0 ${EMAS}`); if (x === K[0] && y >= K[2] && y <= K[3]) sh.push(`inset 2px 0 0 ${EMAS}`); if (x === K[1] && y >= K[2] && y <= K[3]) sh.push(`inset -2px 0 0 ${EMAS}`); }
        if (win) { const [a, b, c, d] = win; if (x >= a && x <= c && y >= b && y <= d) { if (y === b) sh.push(`inset 0 2px 0 ${OR}`); if (y === d) sh.push(`inset 0 -2px 0 ${OR}`); if (x === a) sh.push(`inset 2px 0 0 ${OR}`); if (x === c) sh.push(`inset -2px 0 0 ${OR}`); } }
        let ol = "";
        if (sel && sel[0] === x && sel[1] === y) ol = `outline:2px solid ${PINK};outline-offset:-2px;`;
        else if (hl.has(key)) ol = `outline:2px solid ${OR};outline-offset:-2px;`;
        h += `<td data-x="${x}" data-y="${y}" style="width:${u}px;min-width:${u}px;height:${u}px;line-height:${u}px;font-size:${fs}px;background:${bg};color:${fg};opacity:${op};${sh.length ? "box-shadow:" + sh.join(",") + ";" : ""}${ol}">${t}</td>`;
      }
      h += "</tr>";
    }
    return h + "</table>";
  }

  /* ---------- tabel ---------- */
  function sel(c) {
    if (c && typeof c === "object") {
      if (c.img) { const n = c.img.length, s = 3; return `<svg width="${n * s}" height="${n * s}" style="display:block">${c.img.map((r, y) => r.map((v, x) => `<rect x="${x * s}" y="${y * s}" width="${s}" height="${s}" fill="rgb(${v},${v},${v})"/>`).join("")).join("")}</svg>`; }
      return c.c ? `<span class="sp-pill" style="background:${c.c}">${esc(c.t)}</span>` : esc(c.t);
    }
    return typeof c === "number" ? fmt(c) : esc(c);
  }
  function tabel(p, st, kecil) {
    st = st || {};
    let rows = p.versi && st.v != null ? p.versi[st.v] : p.baris;
    const n = p.urut && st.n != null ? st.n : rows.length, hl = new Set(st.hl || []);
    if (kecil) rows = rows.slice(0, 6);
    return `<table class="sp-t"><tr>${p.kolom.map((k) => `<th>${esc(k)}</th>`).join("")}</tr>${rows.map((r, i) => i < n
      ? `<tr class="${hl.has(i) ? "hl" : ""}">${r.map((c) => `<td>${sel(c)}</td>`).join("")}</tr>`
      : `<tr class="belum">${r.map(() => "<td>…</td>").join("")}</tr>`).join("")}</table>`;
  }

  /* ---------- batang ---------- */
  function batang(p, st, kecil) {
    st = st || {};
    let v = p.versi && st.v != null ? p.versi[st.v] : p.nilai;
    if (p.akum) { const n = st.n != null ? st.n : p.akum.length; v = v.map(() => 0); for (let k = 0; k < n; k++) v[p.akum[k][0]] += p.akum[k][1]; }
    if (p._ym == null) p._ym = Math.max(1, ...p.nilai, ...(p.versi || []).flat(), p.garis_h ? p.garis_h.y : 0) * 1.08;
    const W = kecil ? 230 : 560, H = kecil ? 110 : 180, L = 30, B = 22, n = v.length, bw = (W - L - 6) / n, ym = p._ym, hl = new Set(st.hl || []);
    const yy = (q) => H - B - (q / ym) * (H - B - 8);
    let s = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}"><line x1="${L}" y1="${H - B}" x2="${W}" y2="${H - B}" stroke="currentColor" opacity=".3"/>`;
    s += `<text x="2" y="${yy(ym / 1.08) + 4}">${fmt(Math.round(ym / 1.08))}</text><text x="2" y="${H - B}">0</text>`;
    v.forEach((q, i) => {
      const c = hl.has(i) ? OR : (p.warna ? p.warna[i] : "#7d8fff");
      if (q > 0) s += `<rect x="${L + i * bw + (bw > 4 ? 1 : 0)}" y="${yy(q)}" width="${Math.max(1, bw - (bw > 4 ? 2 : 0))}" height="${H - B - yy(q)}" fill="${c}"/>`;
      if (p.label && p.label[i] && !(kecil && n > 30 && i % 64)) s += `<text x="${L + i * bw + bw / 2}" y="${H - 8}" text-anchor="middle">${esc(p.label[i])}</text>`;
      if (bw > 14 && q > 0 && !kecil) s += `<text x="${L + i * bw + bw / 2}" y="${yy(q) - 3}" text-anchor="middle">${fmt(q)}</text>`;
    });
    if (p.garis_h) s += `<line x1="${L}" x2="${W}" y1="${yy(p.garis_h.y)}" y2="${yy(p.garis_h.y)}" stroke="${PINK}" stroke-dasharray="5 4"/><text x="${W - 4}" y="${yy(p.garis_h.y) - 4}" text-anchor="end" style="fill:${PINK}">${esc(p.garis_h.t)}</text>`;
    return s + "</svg>";
  }

  /* ---------- plot ---------- */
  function plot(p, st, kecil) {
    st = st || {};
    const ov = p.versi && st.v != null ? p.versi[st.v] : {};
    const garis = ov.garis || p.garis || [], titik = ov.titik || p.titik || [], vline = ov.vline || p.vline || [];
    const W = kecil ? 230 : 430, H = kecil ? 170 : 300, L = kecil ? 26 : 46, B = kecil ? 20 : 38, T = 10, Rm = 10;
    const lx = (x) => p.logx ? Math.log10(1 + Math.max(0, x)) : x;
    const [x0, x1] = [lx(p.xr[0]), lx(p.xr[1])], [y0, y1] = p.yr;
    const X = (x) => L + (lx(x) - x0) / (x1 - x0 || 1) * (W - L - Rm), Y = (y) => H - B - (y - y0) / (y1 - y0 || 1) * (H - B - T);
    let s = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}"><rect x="${L}" y="${T}" width="${W - L - Rm}" height="${H - B - T}" fill="none" stroke="currentColor" opacity=".25"/>`;
    if (!kecil) {
      for (let k = 0; k <= 4; k++) {
        const yv = y0 + (y1 - y0) * k / 4; s += `<text x="${L - 4}" y="${Y(yv) + 3}" text-anchor="end">${fmt(Math.round(yv * 100) / 100)}</text>`;
        const xv = p.logx ? Math.pow(10, x0 + (x1 - x0) * k / 4) - 1 : p.xr[0] + (p.xr[1] - p.xr[0]) * k / 4;
        s += `<text x="${X(xv)}" y="${H - B + 13}" text-anchor="middle">${fmt(p.logx ? Math.round(xv) : Math.round(xv * 100) / 100)}</text>`;
      }
      if (p.sumbu) s += `<text x="${(L + W) / 2}" y="${H - 4}" text-anchor="middle">${esc(p.sumbu[0])}</text><text x="10" y="${(T + H - B) / 2}" text-anchor="middle" transform="rotate(-90 10 ${(T + H - B) / 2})">${esc(p.sumbu[1])}</text>`;
    }
    garis.forEach((g, gi) => {
      let pts = g.xy; if (g.ungkap && st.m != null) pts = pts.slice(0, st.m);
      if (pts.length > 1) s += `<polyline fill="none" stroke="${g.c || "#9fb0ff"}" stroke-width="${kecil ? 1.5 : 2}" ${g.putus ? 'stroke-dasharray="5 4"' : ""} points="${pts.map(([a, b]) => `${X(a).toFixed(1)},${Y(b).toFixed(1)}`).join(" ")}"/>`;
      if (g.titik || (g.ungkap && pts.length && st.m != null)) { const q = pts[pts.length - 1]; if (q) s += `<circle cx="${X(q[0])}" cy="${Y(q[1])}" r="4" fill="${g.c}"/>`; }
      if (g.nama && !kecil) s += `<text x="${L + 6}" y="${T + 12 + gi * 12}" style="fill:${g.c || "#9fb0ff"}">— ${esc(g.nama)}</text>`;
    });
    vline.forEach((vl) => { s += `<line x1="${X(vl.x)}" x2="${X(vl.x)}" y1="${T}" y2="${H - B}" stroke="${EMAS}" stroke-dasharray="4 3" stroke-width="2"/>${kecil ? "" : `<text x="${X(vl.x) + 4}" y="${T + 12}" style="fill:${EMAS}">${esc(vl.t || "")}</text>`}`; });
    const n = p.urut_titik && st.n != null ? st.n : titik.length, hl = new Set(st.hl || []);
    titik.slice(0, n).forEach((t, i) => {
      const c = t[2] === 1 ? TB : t[2] === 0 ? NO : "#9aa0b8";
      s += `<circle cx="${X(t[0]).toFixed(1)}" cy="${Y(t[1]).toFixed(1)}" r="${hl.has(i) ? 7 : kecil ? 3.5 : 5}" fill="${c}" ${hl.has(i) ? `stroke="${OR}" stroke-width="3"` : 'stroke="#fff" stroke-width="1"'}/>`;
    });
    return s + "</svg>";
  }
  const GAMBAR = { grid, tabel, batang, plot };

  function panelHTML(p, st, kecil) {
    return `<div><div class="sp-pj">${esc(p.judul)}</div><div class="sp-scroll">${GAMBAR[p.tipe](p, st, kecil)}</div></div>`;
  }

  /* ---------- pemutar ---------- */
  function pasang(el, data, opsi) {
    css(); opsi = opsi || {};
    const S = opsi.keadaan || { i: 0, f: null, laju: "sedang" };   // keadaan bisa disimpan pemanggil supaya tidak hilang saat tab digambar ulang
    if (S.timer) clearTimeout(S.timer);
    S.timer = null;
    if (S.i >= data.langkah.length) { S.i = 0; S.f = null; }
    el.innerHTML = `<div class="sp">
      ${data.kenapa ? `<div class="sp-why"><b>🎯 Kenapa tahap ini dilakukan?</b> ${esc(data.kenapa)}</div>` : ""}
      ${data.pengantar ? `<p class="sp-s">${esc(data.pengantar)}</p>` : ""}
      <div class="sp-steps">${data.langkah.map((l, i) => `<button type="button" data-i="${i}">${i + 1}. ${esc(l.kode)}</button>`).join("")}</div>
      <div class="sp-body"></div>
      ${data.param ? `<details><summary class="sp-s">Parameter versi mini vs pipeline</summary><div class="sp-scroll"><table class="sp-t"><tr><th>parameter</th><th>mini</th><th>pipeline</th><th>catatan</th></tr>${data.param.map((r) => `<tr>${r.map((c) => `<td>${esc(c)}</td>`).join("")}</tr>`).join("")}</table></div></details>` : ""}</div>`;
    const body = el.querySelector(".sp-body");
    const stop = () => { if (S.timer) clearTimeout(S.timer); S.timer = null; const b = body.querySelector(".sp-play"); if (b) b.textContent = "▶ Putar"; };
    const tempo = (N) => N <= 60 ? { lambat: [1700, 1], sedang: [900, 1], cepat: [400, 1] }[S.laju] : { lambat: [320, 1], sedang: [75, 1], cepat: [35, 4] }[S.laju];
    const isi = () => {
      const l = data.langkah[S.i], N = l.frames.length, fr = S.f !== null ? l.frames[S.f] : null;
      body.querySelector(".sp-teks").textContent = fr ? "🎞️ " + fr.t : (N ? "Tekan ▶ Putar untuk melihat langkah ini bergerak, atau geser bingkai. Klik kotak di grid untuk melompat ke saat kotak itu dihitung." : "Ringkasan (tanpa animasi).");
      body.querySelector(".sp-panel").innerHTML = l.panel.map((p) => panelHTML(p, fr ? fr.p[p.id] : null)).join("");
      if (N) { const pos = S.f === null ? N : S.f; body.querySelector(".sp-pos").value = pos; body.querySelector(".sp-lbl").textContent = S.f === null ? `hasil akhir (${N} bingkai)` : `bingkai ${pos + 1} / ${N}`; }
      body.querySelectorAll("table.sp-g td[data-x]").forEach((td) => td.onclick = () => {
        const id = td.closest("table").dataset.id, x = +td.dataset.x, y = +td.dataset.y;
        const j = l.frames.findIndex((q) => q.p[id] && q.p[id].sel && q.p[id].sel[0] === x && q.p[id].sel[1] === y);
        if (j >= 0) { stop(); S.f = j; isi(); }
      });
    };
    const draw = () => {
      stop();
      const l = data.langkah[S.i], N = l.frames.length;
      body.innerHTML = `<h4 style="margin:4px 0 0">${esc(l.judul)}</h4>${l.kenapa ? `<div class="sp-why"><b>🎯 Kenapa langkah ini?</b> ${esc(l.kenapa)}</div>` : ""}
        ${l.data ? `<div class="sp-data"><b>📥 Data yang dihitung:</b> ${esc(l.data)}</div>` : ""}<div class="sp-rumus">${esc(l.rumus)}</div><p class="sp-s">${esc(l.teks)}</p>
        ${N ? `<div class="sp-ctl"><button type="button" class="sp-play">▶ Putar</button><button type="button" class="sp-prev" title="mundur 1 bingkai">◀</button><button type="button" class="sp-next" title="maju 1 bingkai">▶|</button><button type="button" class="sp-end">⏭ Hasil akhir</button>
          <select class="sp-laju">${["lambat", "sedang", "cepat"].map((v) => `<option${v === S.laju ? " selected" : ""}>${v}</option>`).join("")}</select>
          <input type="range" class="sp-pos" min="0" max="${N}" value="${N}"><span class="sp-s sp-m sp-lbl"></span></div>
          <p class="sp-s sp-m"><b style="color:${PINK}">merah muda</b> = yang sedang dihitung · <b style="color:${OR}">oranye</b> = jendela / tetangga / baris yang dipakai · <b>?</b> putih = belum dihitung · redup = belum diproses / di luar daerah</p>` : ""}
        <div class="sp-teks"></div><div class="sp-row sp-panel"></div>`;
      el.querySelectorAll(".sp-steps button").forEach((b) => b.classList.toggle("on", +b.dataset.i === S.i));
      if (N) {
        const maju = () => { const [ms, lompat] = tempo(N); if (S.f === null || S.f >= N - 1) { stop(); return; } S.f = Math.min(N - 1, S.f + lompat); isi(); if (S.f >= N - 1) stop(); else S.timer = setTimeout(maju, ms); };
        body.querySelector(".sp-play").onclick = () => { if (S.timer) { stop(); return; } if (S.f === null || S.f >= N - 1) S.f = 0; body.querySelector(".sp-play").textContent = "⏸ Jeda"; isi(); S.timer = setTimeout(maju, tempo(N)[0]); };
        body.querySelector(".sp-prev").onclick = () => { stop(); S.f = S.f === null ? N - 1 : Math.max(0, S.f - 1); isi(); };
        body.querySelector(".sp-next").onclick = () => { stop(); S.f = S.f === null ? 0 : (S.f >= N - 1 ? null : S.f + 1); isi(); };
        body.querySelector(".sp-end").onclick = () => { stop(); S.f = null; isi(); };
        body.querySelector(".sp-laju").onchange = (e) => { S.laju = e.target.value; };
        body.querySelector(".sp-pos").oninput = (e) => { stop(); const v = +e.target.value; S.f = v >= N ? null : v; isi(); };
      }
      isi();
    };
    el.querySelectorAll(".sp-steps button").forEach((b) => b.onclick = () => { S.i = +b.dataset.i; S.f = null; draw(); });
    const f0 = S.f;
    draw();
    if (f0 != null && f0 < data.langkah[S.i].frames.length) { S.f = f0; isi(); }
    return { stop, ke: (i, f) => { S.i = i; draw(); if (f != null) { S.f = f; isi(); } } };
  }

  /* ---------- galeri: hasil akhir setiap langkah sekaligus ---------- */
  function galeri(el, data) {
    css();
    el.innerHTML = `<div class="sp"><div class="sp-gal">${data.langkah.map((l, i) => {
      const p = [...l.panel].reverse().find((q) => q.tipe !== "tabel") || l.panel[0];
      const k = p.tipe === "grid" ? Math.min(1, 210 / ((p.ukuran || 18) * p.nilai[0].length)) : 1;
      return `<figure><div class="sp-scroll">${GAMBAR[p.tipe](p, null, p.tipe === "tabel" ? 1 : k)}</div><figcaption><b>${i + 1}. ${esc(l.kode)}</b> · ${esc(l.judul)}<br><span class="sp-m">${esc(p.judul)}</span></figcaption></figure>`;
    }).join("")}</div></div>`;
  }

  window.SP = { pasang, galeri, grid, tabel, batang, plot };
})();
