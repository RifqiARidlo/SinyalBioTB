"""Materi penjelasan bersama untuk aplikasi Streamlit (belajar.py, app_uji.py) dan demo HTML (paru/demo.py).

Satu sumber teks supaya kedua pintu masuk TBChestXray berisi penjelasan, rumus, dan simbol yang SAMA.
Modul ini hanya berisi teks; tidak mengubah pipeline.
"""
from __future__ import annotations

import math

from paru import config as C

N = C.TARGET_SIZE

# judul bab tab 'Belajar mendalam' (urutan = DASAR)
BAB = ["0 · Peta besar", "1 · Data & pHash (Mia)", "2 · Citra = sinyal (Afif)", "3 · CLAHE & Gaussian rinci (Afif)",
       "4 · Otsu dari nol (Ridlo)", "5 · Kotak toraks (Ridlo)", "6 · Kupas tepi & udara luar (Ridlo)",
       "7 · Morfologi & pilih 2 paru (Ridlo)", "8 · Isi lubang & QC (Ridlo)", "9 · 12 fitur satu per satu (Arya)",
       "10 · Logistic regression (Wuli)", "11 · Evaluasi (Bryan)"]
BAB.insert(9, "8b · Kenapa masker begini? batas bawah, potongan dibuang (Ridlo)")
BAB.insert(5, "4b · Masking lengkap: rumus per komponen & alasan (Ridlo)")

# ================================================================ dasar & rumus baku (tampil PALING ATAS tiap bab)
# Urutan sama dengan BAB di belajar.py. Isi: (apa yang mendasari, [rumus LaTeX], arti simbol, sumber baku)
DASAR = [
    ("Rantai klasik pengolahan citra: akuisisi → pra-proses → segmentasi → ekstraksi fitur → klasifikasi → evaluasi. "
     "Setiap tahap adalah fungsi; keluaran satu tahap menjadi masukan tahap berikutnya.",
     [r"\hat{y} = \mathbf{1}\big[\,p \ge \text{thr}\,\big],\quad p = \sigma\big(g(\,\text{fitur}(\,\text{seg}(\,\text{pra}(\text{citra})))\big)"],
     "pra = grayscale, resize, CLAHE, Gaussian · seg = Otsu + morfologi · fitur = 12 angka · g = logistic regression · σ = sigmoid.",
     "Gonzalez & Woods, <i>Digital Image Processing</i> (bab 1: tahap dasar pengolahan citra)."),
    ("Data latih dan data uji harus <b>terpisah</b>. Gambar kembar (salinan/hasil potong ulang) dideteksi dengan <i>perceptual hash</i>: "
     "frekuensi rendah DCT menyimpan bentuk global gambar, jadi dua gambar mirip punya bit yang hampir sama.",
     [r"F(u,v) = \alpha_u\alpha_v\sum_{x=0}^{31}\sum_{y=0}^{31} f(x,y)\cos\frac{(2x+1)u\pi}{64}\cos\frac{(2y+1)v\pi}{64}",
      r"b_k = \mathbf{1}\big[F_k > \operatorname{median}(F_{8\times 8})\big],\qquad d_H(a,b) = \sum_{k=1}^{64} a_k \oplus b_k"],
     f"f = citra {C.PHASH_DCT}×{C.PHASH_DCT}; F = koefisien DCT; diambil {C.PHASH_KEEP}×{C.PHASH_KEEP} frekuensi terendah = 64 bit; "
     f"d_H = jarak Hamming (jumlah bit beda). Kembar bila d_H ≤ {C.HAMMING_MAX}.",
     "DCT-II: Ahmed, Natarajan & Rao (1974). pHash: Zauner (2010). Pembagian bertingkat (<i>stratified</i>) 80/20."),
    ("Citra digital = fungsi 2D f(x, y) yang di-<i>sampling</i> (piksel) dan dikuantisasi (0–255). Warna → abu-abu memakai bobot luminans "
     "karena mata paling peka pada hijau. Resize memakai rata-rata blok (<i>area</i>), yaitu filter lolos-rendah sederhana sebelum <i>downsampling</i>.",
     [r"Y = 0{,}299\,R + 0{,}587\,G + 0{,}114\,B",
      r"f_{256}(x,y) = \tfrac{1}{4}\sum_{i=0}^{1}\sum_{j=0}^{1} f_{512}(2x+i,\;2y+j)"],
     "R, G, B = kanal warna; Y = kecerahan; f₅₁₂ → f₂₅₆ = setiap piksel baru rata-rata blok 2×2.",
     "ITU-R BT.601 (bobot luminans). Teorema sampling Nyquist–Shannon (alasan dirata-rata dulu sebelum diperkecil)."),
    ("<b>CLAHE</b>: ekualisasi histogram per petak, dengan histogram dipotong di batas tertentu supaya kontras tidak berlebihan, "
     "lalu antar-petak diinterpolasi bilinear. <b>Gaussian</b>: konvolusi dengan kernel lonceng untuk meredam noise sebelum Otsu.",
     [r"s_k = (L-1)\sum_{j=0}^{k} p_{\text{clip}}(j),\qquad \text{batas clip} = \text{clip}\cdot\frac{\text{piksel per petak}}{L}",
      r"G(x,y) = \frac{1}{2\pi\sigma^2}\,e^{-\frac{x^2+y^2}{2\sigma^2}},\qquad g = f * G"],
     f"L = 256 level; p_clip = histogram petak setelah dipotong & kelebihannya dibagi rata; clip = {C.CLAHE_CLIP}, petak {C.CLAHE_TILE[0]}×{C.CLAHE_TILE[1]}; "
     f"σ = {C.SMOOTH_SIGMA} px; * = konvolusi.",
     "Ekualisasi histogram (Gonzalez & Woods bab 3). CLAHE: Pizer dkk. (1987), Zuiderveld (1994). Filter Gaussian (Gonzalez & Woods bab 3)."),
    ("Thresholding Otsu: pilih batas t yang membelah histogram menjadi 2 kelas dengan <b>varians antar kelas terbesar</b> "
     "(sama dengan varians di dalam kelas terkecil). Tidak ada parameter yang disetel; hanya histogram.",
     [r"w_0(t)=\sum_{i=0}^{t}p(i),\quad \mu_0(t)=\frac{\sum_{i=0}^{t} i\,p(i)}{w_0(t)},\quad w_1 = 1-w_0,\quad \mu_1(t)=\frac{\sum_{i=t+1}^{255} i\,p(i)}{w_1(t)}",
      r"\sigma_B^2(t) = w_0\,w_1\,(\mu_0-\mu_1)^2,\qquad \sigma_B^2 + \sigma_W^2 = \sigma_T^2,\qquad t^* = \arg\max_t \sigma_B^2(t)"],
     "p(i) = n(i)/N peluang nilai i; w = proporsi kelas; μ = rata-rata kelas; σ²_B = varians antar kelas (<i>between</i>); "
     "σ²_W = varians di dalam kelas (<i>within</i>); σ²_T = varians total (tetap).",
     "Otsu, N. (1979). <i>A threshold selection method from gray-level histograms.</i> IEEE Trans. SMC 9(1):62–66."),
    ("Proyeksi integral (<i>projection profile</i>): jumlahkan masker tubuh per kolom dan per baris. Kolom/baris yang cukup banyak berisi tubuh "
     "= daerah toraks. Garis tengah = kolom paling terang (tulang belakang) di tengah kotak.",
     [r"P_x(x) = \frac{1}{H}\sum_{y} m(x,y),\qquad P_y(y) = \frac{1}{W}\sum_{x} m(x,y)",
      r"x_0 = \min\{x : P_x(x) > \tau\},\; x_1 = \max\{x : P_x(x) > \tau\},\qquad x_{\text{tengah}} = \arg\max_{x\in[0{,}35,\,0{,}65]} \bar{I}(x)"],
     f"m = masker tubuh (Otsu 1); τ = {C.PROFILE_THRESHOLD}; Ī(x) = rata-rata kecerahan kolom (dihaluskan 9 kolom) di dalam kotak.",
     "Analisis proyeksi profil (Gonzalez & Woods, bab representasi & deskripsi); dipakai luas pada segmentasi paru rontgen dada."),
    ("Analisis konektivitas: daerah gelap yang <b>tersambung ke tepi kotak</b> adalah udara di luar tubuh, bukan paru. "
     "Erosi memutus jembatan tipis antara paru dan udara luar sebelum komponen diberi label.",
     [r"A \ominus B = \{\,z \mid (B)_z \subseteq A\,\}\quad\text{(erosi)}",
      r"\text{udara luar} \iff \text{panjang kontak dengan tepi kotak} > 1{,}0\cdot\sqrt{\text{luas komponen}}"],
     f"A = masker gelap; B = cakram radius {C.ERODE_RADIUS} px; (B)_z = B digeser ke z. Kupas atas/bawah maks {C.KUPAS_MAKS_ATAS_BAWAH:.0%} tinggi kotak, "
     f"bingkai {C.KUPAS_BINGKAI} px dianggap gelap.",
     "Morfologi matematis: Serra (1982), Gonzalez & Woods bab 9. Pelabelan komponen terhubung 8-tetangga (Rosenfeld & Pfaltz, 1966)."),
    ("Morfologi matematis: <b>closing</b> = dilasi lalu erosi, menutup celah sempit (bayangan iga) tanpa memperbesar bentuk. "
     "Lalu komponen terhubung diberi label dan dipilih yang terbesar di setiap sisi garis tengah.",
     [r"A \oplus B = \{\,z \mid (\hat{B})_z \cap A \neq \varnothing\,\},\qquad A \bullet B = (A \oplus B) \ominus B",
      r"\text{paru}_{\text{sisi}} = \arg\max_{k\,\in\,\text{sisi}} |C_k|,\quad |C_k| \ge 3\%\,N^2,\quad 0{,}15 \le \bar{y}_k / N \le 0{,}85"],
     f"⊕ = dilasi, ⊖ = erosi, • = closing; B = cakram radius {C.CLOSE_RADIUS} px; C_k = komponen ke-k; |C_k| = luasnya; ȳ_k = pusat baris.",
     "Serra (1982) <i>Image Analysis and Mathematical Morphology</i>; Gonzalez & Woods bab 9.5 (closing, komponen terhubung)."),
    ("<b>Isi lubang</b>: latar yang tidak tersambung ke tepi citra adalah lubang, jadi dijadikan paru. "
     "<b>QC</b> = aturan masuk akal anatomi: harus ada 2 paru dan luasnya wajar.",
     [r"\text{isi}(A) = A \,\cup\, \big(A^c \setminus \text{komponen } A^c \text{ yang menyentuh tepi}\big)",
      r"\text{QC lolos} \iff \text{2 paru} \;\wedge\; 0{,}08 \le \frac{|\text{paru}|}{N^2} \le 0{,}55"],
     "A^c = komplemen (latar); N² = 65.536 piksel.",
     "Hole filling dengan rekonstruksi morfologis: Soille (2003) <i>Morphological Image Analysis</i>; Gonzalez & Woods bab 9.5.9."),
    ("Masker akhir adalah hasil berurutan dari aturan bab 4–8. Satu piksel jadi paru hanya bila <b>lolos semua aturan</b>; "
     "piksel yang hilang bisa dilacak ke aturan pertama yang membuangnya.",
     [r"\text{paru}(x,y) = [\,I \le t_2\,] \wedge [\text{tidak dikupas}] \wedge [\text{bukan udara luar}] \wedge [\text{di komponen terpilih}] \;(\text{lalu closing + isi lubang})"],
     "Setiap kurung siku = 1 aturan dari bab 4–8; ∧ = DAN.",
     "Sama dengan bab 4–8 (Otsu 1979; Serra 1982). Batasan diketahui tercatat di PANDUAN.md bagian <i>Batasan</i>."),
    ("Fitur statistik orde-1 (median, simpangan baku) dan orde-2 (tekstur GLCM) dari piksel di dalam masker paru, "
     "setelah dinormalisasi terhadap toraks (z-score) supaya beda kecerahan antar-foto tidak ikut terbaca.",
     [r"z(x,y) = \frac{I(x,y) - \mu_{\text{toraks}}}{\sigma_{\text{toraks}}},\qquad \text{std} = \sqrt{\tfrac{1}{n}\sum (I-\bar{I})^2}",
      r"\text{homogen} = \sum_{i,j}\frac{P(i,j)}{1+(i-j)^2},\qquad \text{kasar}(x,y) = \frac{\sqrt{E_{7\times7}[I^2]-E_{7\times7}[I]^2}}{\sigma_{\text{toraks}}}",
      r"\text{luas} = \frac{|\text{paru}|}{|\text{kotak}|},\qquad \text{asim} = |\,\text{kanan} - \text{kiri}\,|"],
     f"P(i, j) = GLCM ternormalisasi ({C.GLCM_LEVELS} level, jarak 1 px, 4 arah, dirata-rata); kasar_lokal = persentil ke-90 peta kasar di paru; "
     f"jendela {C.LOCAL_WIN}×{C.LOCAL_WIN}.",
     "GLCM & homogenitas: Haralick, Shanmugam & Dinstein (1973) IEEE Trans. SMC 3(6). Statistik orde-1: Gonzalez & Woods bab 11."),
    ("Logistic regression: kombinasi linear fitur (sudah distandarkan) diubah menjadi peluang dengan sigmoid. "
     "Bobot dicari dengan meminimalkan <i>log-loss</i> + penalti L2; kelas diberi bobot seimbang.",
     [r"x'_j = \frac{x_j - \bar{x}_j}{s_j},\qquad s = b + \sum_{j=1}^{12} w_j\,x'_j,\qquad p = \frac{1}{1+e^{-s}}",
      r"J(w,b) = \frac{1}{2}\lVert w\rVert^2 + C\sum_{n} c_{y_n}\Big[-y_n\ln p_n - (1-y_n)\ln(1-p_n)\Big],\qquad c_k = \frac{N}{2\,N_k}"],
     f"x̄, s = rata-rata & sd fitur di data latih; C = {C.LR_C}; c_k = bobot kelas <i>balanced</i>; "
     f"threshold dipilih di data latih supaya sensitivitas ≥ {C.TARGET_SENSITIVITY:.0%}.",
     "<a href='https://academic.oup.com/jrsssb/article/20/2/215/7027376' target='_blank'>Cox, D. R. (1958), The Regression Analysis of Binary "
     "Sequences, JRSS B 20(2): 215–232</a> (regresi untuk data 0/1; hanya abstraknya yang diperiksa, pemakaian model logistik di teks penuh "
     "belum terverifikasi); <a href='https://hastie.su.domains/ElemStatLearn/' target='_blank'>Hastie, Tibshirani &amp; Friedman, <i>The Elements of "
     "Statistical Learning</i>, edisi 2 (2009)</a> bab 4.4 Logistic Regression; scikit-learn (lbfgs)."),
    ("Kinerja diukur di data uji yang tidak pernah dilihat saat latihan. AUC = peluang skor TB acak lebih tinggi dari skor Normal acak "
     "(setara uji Mann–Whitney). Ketidakpastian diukur dengan bootstrap.",
     [r"\text{AUC} = \frac{1}{n_1 n_0}\sum_{i\in TB}\sum_{j\in N}\Big(\mathbf{1}[s_i > s_j] + \tfrac{1}{2}\mathbf{1}[s_i = s_j]\Big)",
      r"\text{sensitivitas} = \frac{TP}{TP+FN},\quad \text{spesifisitas} = \frac{TN}{TN+FP},\quad \text{akurasi} = \frac{TP+TN}{n}"],
     f"s = skor model; n₁, n₀ = jumlah TB dan Normal; selang 95% = persentil 2,5 & 97,5 dari {C.N_BOOTSTRAP} sampel bootstrap.",
     "Mann & Whitney (1947); Hanley & McNeil (1982) <i>Radiology</i> 143:29–36; Efron (1979) bootstrap."),
]
DASAR.insert(5, ("Masker = matriks 0/1. Semua masking = ambang Otsu + logika himpunan (∧ ∨ ¬) + morfologi (erosi, dilasi, closing) "
                   "+ komponen terhubung, dipandu pengetahuan anatomi: 2 paru, kiri-kanan tulang belakang, dikelilingi dinding dada terang.",
                   [r"\text{paru} = \text{isi}\Big(\arg\max_{\text{sisi}}\big(\big((([I\le t_2]\wedge K)\wedge\neg\,\text{luar})\setminus\text{udara}\big)\bullet B_6\big)\Big)"],
                   "I = citra halus; t₂ = Otsu 2; K = kotak toraks; luar = kupas tepi; udara = aturan kontak tepi; • = closing; isi = isi lubang.",
                   "Otsu (1979); Serra (1982) morfologi matematis; Rosenfeld & Pfaltz (1966) komponen terhubung; Gonzalez & Woods bab 9–10."))


# ================================================================ data apa yang dipakai Otsu dan masking?
# (langkah, data yang masuk, memakai nilai abu-abu piksel?, keluaran)
ALUR_DATA = [
    ("Pra-proses (Afif)", "rontgen asli → abu-abu → resize 256×256 (I_resize) → CLAHE → Gaussian", "ya", "I = I_halus, 256×256, nilai 0–255"),
    ("Otsu 1", "histogram SEMUA 65.536 piksel I", "ya (hanya histogramnya)", "satu angka t₁"),
    ("M1 tubuh", "setiap piksel I dibandingkan dengan t₁", "ya", "masker m₁ (0/1)"),
    ("M2 kotak K", "m₁ dihitung per kolom/baris; garis tengah dari rata-rata I per kolom", "garis tengah saja", "kotak K, x_tengah"),
    ("Otsu 2", "histogram piksel I yang ada DI DALAM K saja", "ya (hanya histogramnya)", "satu angka t₂"),
    ("M3 gelap G", "setiap piksel I dibandingkan dengan t₂, lalu ∧ K", "ya (TERAKHIR kali)", "masker G (0/1)"),
    ("M4 kupas tepi", "masker G", "tidak, hanya 0/1", "luar, D"),
    ("M5 udara luar", "masker D, K", "tidak, hanya 0/1", "A"),
    ("M6 closing", "masker A", "tidak, hanya 0/1", "S"),
    ("M7 pilih 2 paru", "potongan S + x_tengah", "tidak: luas & posisi", "2 potongan"),
    ("M8 isi lubang + QC", "2 potongan", "tidak, hanya 0/1", "masker paru kanan & kiri"),
    ("Fitur (Arya)", "masker paru + K ditempel di I_resize (SEBELUM CLAHE)", "ya, nilai I_resize", "12 fitur"),
]
ALUR_INTI = ("Jawaban singkat: <b>ya, masking memakai data yang sama dengan Otsu</b>, yaitu citra halus I (hasil Afif). "
             "Otsu sendiri <b>tidak membuat masker</b>; Otsu hanya membaca histogram dan menghasilkan <b>satu angka</b> ambang t. "
             "Masker dibuat dengan membandingkan <b>setiap piksel I</b> dengan t (M1 dengan t₁, M3 dengan t₂). "
             "Sesudah M3, nilai abu-abu tidak dipakai lagi: M4–M8 hanya mengolah masker 0/1 (posisi, bentuk, luas). "
             "Setelah masker paru jadi, Arya menempelkannya ke I_resize (sebelum CLAHE) untuk menghitung 12 fitur.")

# ================================================================ kamus simbol
# (kelompok, simbol, cara baca, arti)
SIMBOL = [
    ("Citra", "I(x, y)", "I di x koma y", "nilai kecerahan piksel di kolom x, baris y; 0 = hitam, 255 = putih. I = citra halus 256×256 (sesudah CLAHE + Gaussian)"),
    ("Citra", "x, y", "x, y", "x = kolom (0 kiri → 255 kanan), y = baris (0 atas → 255 bawah)"),
    ("Citra", "I_resize", "I resize", "citra 256×256 sebelum CLAHE; dipakai Arya untuk fitur"),
    ("Otsu", "i", "i", "satu nilai abu-abu 0–255 (sumbu mendatar histogram)"),
    ("Otsu", "n(i)", "n dari i", "banyak piksel yang nilainya tepat i (tinggi batang histogram)"),
    ("Otsu", "N", "N besar", "jumlah piksel yang dihitung: Otsu 1 = 65.536 (seluruh citra), Otsu 2 = isi kotak K"),
    ("Otsu", "p(i) = n(i)/N", "p dari i", "peluang sebuah piksel bernilai i (histogram yang dinormalkan, totalnya 1)"),
    ("Otsu", "t, t₁, t₂, t*", "t, t satu, t dua, t bintang", "ambang (threshold). t = yang sedang dicoba; t₁ = hasil Otsu 1; t₂ = hasil Otsu 2; t* = t terbaik"),
    ("Otsu", "kelas 0 / kelas 1", "", "kelas 0 = piksel ≤ t (gelap); kelas 1 = piksel > t (terang)"),
    ("Otsu", "n₀, n₁", "n nol, n satu", "banyak piksel kelas 0 dan kelas 1"),
    ("Otsu", "w₀, w₁", "w nol, w satu (bobot)", "proporsi piksel kelas 0 dan 1: w₀ = n₀/N, w₁ = 1 − w₀"),
    ("Otsu", "μ₀, μ₁, μ_T", "mu nol, mu satu, mu total", "rata-rata nilai piksel kelas 0, kelas 1, dan semua piksel"),
    ("Otsu", "σ², σ", "sigma kuadrat, sigma", "σ² = varians (rata-rata kuadrat jarak ke rata-rata); σ = √σ² = simpangan baku"),
    ("Otsu", "σ²_B", "sigma kuadrat B (between)", "varians ANTAR kelas = w₀·w₁·(μ₀ − μ₁)²: besar bila dua kelompok jauh dan seimbang"),
    ("Otsu", "σ²_W", "sigma kuadrat W (within)", "varians DI DALAM kelas: kecil bila tiap kelompok seragam"),
    ("Otsu", "σ²_T", "sigma kuadrat T (total)", "varians semua piksel = σ²_B + σ²_W, tidak bergantung t"),
    ("Otsu", "η", "eta", "mutu pemisahan σ²_B/σ²_T, 0–1; makin dekat 1 makin bersih"),
    ("Hitung", "Σ", "sigma besar (jumlah)", "jumlahkan semua suku, misalnya Σ_{i=0..t} p(i) = p(0) + p(1) + … + p(t)"),
    ("Hitung", "Π", "pi besar (kali)", "kalikan berurutan; di kupas tepi: 1·1·1·0 = 0 → berhenti di piksel terang pertama"),
    ("Hitung", "argmax", "arg maks", "NILAI t yang membuat rumus terbesar (bukan nilai terbesarnya)"),
    ("Hitung", "|M|", "nilai mutlak / kardinal M", "untuk masker: banyak piksel bernilai 1 (luas, dalam piksel)"),
    ("Hitung", "√", "akar", "√|C| = panjang sisi persegi yang luasnya |C|"),
    ("Masker", "[ syarat ]", "kurung Iverson", "1 bila syarat benar, 0 bila salah. [I ≤ t₂] = 1 untuk piksel gelap"),
    ("Masker", "m₁, K, G, D, E, A, S", "", "nama masker berurutan: tubuh, kotak, gelap, sesudah kupas, sesudah erosi, tanpa udara, sesudah closing"),
    ("Masker", "∧", "DAN", "1 bila kedua masker 1 di piksel itu (irisan)"),
    ("Masker", "∨, ⋁", "ATAU", "1 bila salah satu 1 (gabungan); ⋁ = ATAU untuk banyak suku (mis. 4 arah)"),
    ("Masker", "¬", "BUKAN", "membalik 0 ↔ 1. ¬luar = piksel yang bukan luar"),
    ("Masker", "∖", "dikurangi", "A ∖ B = A ∧ ¬B: piksel di A yang tidak di B"),
    ("Masker", "⋃", "gabungan", "satukan beberapa potongan menjadi satu masker"),
    ("Morfologi", "B_r", "B r", "cakram (lingkaran penuh) berjari-jari r piksel: B₃ = 7×7, B₆ = 13×13"),
    ("Morfologi", "⊖", "erosi", "piksel tetap 1 hanya bila SEMUA tetangga di cakram 1 → masker menipis, jembatan tipis putus"),
    ("Morfologi", "⊕", "dilasi", "piksel jadi 1 bila ADA tetangga di cakram yang 1 → masker menebal, celah tertutup"),
    ("Morfologi", "•", "closing", "A • B = (A ⊕ B) ⊖ B: dilasi lalu erosi; menutup celah sempit tanpa membesarkan tepi luar"),
    ("Morfologi", "C_k", "C k", "potongan (komponen terhubung) ke-k: piksel 1 yang saling bersentuhan 8 arah"),
    ("Morfologi", "T", "T (tepi)", "cincin tepi kotak selebar 2 px = K ∧ ¬(K ⊖ 5×5)"),
    ("Morfologi", "x̄, ȳ", "x bar, y bar", "pusat massa potongan (rata-rata kolom dan baris pikselnya)"),
    ("Morfologi", "isi(·)", "isi lubang", "0 yang terkurung penuh oleh 1 dijadikan 1 (binary_fill_holes)"),
    ("Kotak", "P_x, P_y", "P x, P y", "profil: proporsi piksel tubuh di setiap kolom (P_x) dan baris (P_y), 0–1"),
    ("Kotak", "τ", "tau", f"batas profil = {C.PROFILE_THRESHOLD}: kolom/baris dengan > 25% tubuh masuk kotak"),
    ("Kotak", "Ī(x)", "I bar dari x", "rata-rata kecerahan kolom x di dalam kotak; puncaknya = tulang belakang = garis tengah"),
    ("Kotak", "L, L_max", "L, L maks", "panjang lintasan gelap dari tepi kotak; L_max = batasnya (atas/bawah 15% tinggi kotak)"),
    ("Logika", "⇔", "jika dan hanya jika", "kedua sisi selalu benar bersamaan"),
    ("Logika", "∈", "anggota", "i ∈ {0, …, 255}: i salah satu dari 0 sampai 255"),
]


# ================================================================ panduan ujian (tab 'Panduan ujian' di demo dan aplikasi)
UJIAN_TAHAP = [
    [
        "Pipeline",
        "semua",
        "Tab Pipeline: 14 tahap untuk 1 gambar + 0 Data (Mia) dan 15 Evaluasi (Bryan), semua 6 orang kebagian giliran (1–4 Afif, 5–9 Ridlo, 10–13 Arya, 14 Wuli); input vs output, matriks, peta selisih, hitungan, funnel semua gambar, pembanding CNN",
        "Satu alur yang sama untuk setiap gambar"
    ],
    [
        "0 · Data",
        "Mia",
        "Tabel sumber, pHash + bit, pasangan kembar, tabel 80/20",
        "Data bersih, tidak bocor, proporsi kelas terjaga"
    ],
    [
        "1 · Pra-proses",
        "Afif",
        "Matriks 8×8 → 4×4, histogram CLAHE + LUT petak, kernel Gaussian",
        "Citra seragam 256×256 dan kontras cukup untuk Otsu"
    ],
    [
        "2 · Segmentasi",
        "Ridlo",
        "Slider Otsu + σ²_B, profil toraks, 5 langkah masker, tabel QC",
        "Masker paru kanan & kiri yang benar; foto gagal dikeluarkan"
    ],
    [
        "3 · Fitur",
        "Arya",
        "Peta z, histogram + median, GLCM + contoh 4×4, peta kekasaran, boxplot",
        "12 angka bermakna yang membedakan TB dan Normal"
    ],
    [
        "4 · Model",
        "Wuli",
        "Tabel suku demi suku, sigmoid, grafik bobot",
        "Skor peluang TB + threshold sensitivitas 90% dari data latih"
    ],
    [
        "5 · Evaluasi",
        "Bryan",
        "Confusion matrix + slider, ROC, AUC manual, tabel per sumber, galeri FN/FP",
        "Kinerja jujur di data uji; cek model menyontek"
    ]
]
UJIAN_ALUR = ("File PNG → <b>Mia</b> memastikan datanya bersih dan dibagi 80/20 → <b>Afif</b> menyeragamkan (abu-abu, 256×256, CLAHE, Gaussian) "
              "→ <b>Ridlo</b> memotong paru dengan Otsu → <b>Arya</b> mengukur 12 angka dari paru → <b>Wuli</b> melatih logistic regression "
              "→ <b>Bryan</b> menilai di data uji: AUC {auc}, sensitivitas {sens}, spesifisitas {spes}, AUC NLM {auc_nlm}.")
UJIAN_QA = {
    "Mia": [
        [
            "Kenapa data harus dicek kembarnya?",
            "Kalau foto yang sama (atau hampir sama) masuk latih dan uji, model cukup menghafal. Nilai uji jadi terlalu bagus dan tidak jujur."
        ],
        [
            "Apa itu pHash dan jarak Hamming?",
            "pHash meringkas foto menjadi 64 bit dari frekuensi rendah DCT (bentuk besar). Hamming = jumlah bit yang berbeda. ≤ 5 dari 64 dianggap kembar."
        ],
        [
            "Kenapa akurasi 83% tidak berarti apa-apa?",
            "Karena 5 dari 6 foto Normal. Menjawab \"Normal\" terus sudah 83% tanpa menemukan satu TB pun. Perlu sensitivitas dan AUC."
        ],
        [
            "Apa itu stratified?",
            "Proporsi TB di data latih dan data uji dibuat sama (≈17%), supaya uji mewakili data."
        ]
    ],
    "Afif": [
        [
            "Kenapa resize memakai rata-rata, bukan ambil 1 piksel?",
            "Ambil 1 dari 4 piksel membuang 75% informasi dan menimbulkan aliasing (garis iga jadi patah/pola palsu). Rata-rata 2×2 = filter low-pass sebelum mengecil."
        ],
        [
            "Bagaimana CLAHE bekerja?",
            "Citra dibagi 8×8 petak. Tiap petak: histogram dipotong di batas 2,0×1024/256 = 8, kelebihannya dibagi rata, lalu CDF dijadikan tabel (LUT). Nilai akhir dicampur dari 4 petak terdekat."
        ],
        [
            "Kenapa histogram dipotong (clip)?",
            "Tanpa batas, daerah datar (sedikit variasi) akan diperkuat berlebihan sehingga noise ikut terang."
        ],
        [
            "Untuk apa Gaussian?",
            "Meredam bintik kecil sebelum Otsu. Tanpa Gaussian, piksel gelap pecah menjadi ratusan potongan kecil sehingga paru sulit dipilih."
        ]
    ],
    "Ridlo": [
        [
            "Bagaimana Otsu memilih t?",
            "Mencoba semua t = 0..255 dan menghitung σ²_B = w₀·w₁·(μ₀−μ₁)². t dengan σ²_B terbesar = dua kelompok paling terpisah."
        ],
        [
            "Kenapa Otsu dua kali?",
            "Otsu 1 memisahkan tubuh dari latar untuk menemukan batas toraks. Otsu 2 di dalam kotak memisahkan paru (gelap) dari tulang/jantung (terang). Satu kali saja akan bercampur dengan latar hitam."
        ],
        [
            "Kenapa lubang diisi?",
            "Bercak TB terang di dalam paru tidak gelap, jadi Otsu menganggapnya bukan paru. Fill holes memasukkannya kembali; tanpa itu justru bagian sakit yang terbuang."
        ],
        [
            "Bagaimana membedakan paru dari daerah gelap di pinggir foto?",
            "Dengan kupas tepi: dari setiap sisi kotak toraks berjalan ke dalam; semua piksel gelap sebelum menabrak dinding dada/iga yang terang dibuang. Paru selalu berada di balik dinding dada, jadi tidak terkupas. Tanpa langkah ini 61% masker bocor ke pinggir foto dan AUC uji hanya 0,878 (dengan kupas tepi sekitar 0,95)."
        ],
        [
            "Bagaimana kalau segmentasi gagal?",
            "Foto tidak dipakai melatih/menilai dan dicatat di segmentasi_gagal.csv. TB lebih sering gagal (sekitar 7%) daripada Normal (sekitar 3%), karena bercak putih membuat paru tidak lagi gelap sehingga Otsu tidak menemukannya utuh. Dalam praktik, foto yang gagal harus dibaca manual oleh dokter."
        ]
    ],
    "Arya": [
        [
            "Kenapa fitur diambil sebelum CLAHE?",
            "CLAHE meratakan kecerahan per petak. Paru yang memutih karena TB bisa dibuat terlihat normal. Kecerahan asli dibutuhkan untuk fitur median."
        ],
        [
            "Kenapa z-score relatif toraks?",
            "Foto dari mesin berbeda punya terang berbeda. Dibandingkan dengan tubuhnya sendiri, yang tersisa adalah informasi \"paru lebih putih dari biasanya\"."
        ],
        [
            "Apa itu GLCM?",
            "Tabel yang menghitung berapa kali level kecerahan i bersebelahan dengan level j. Homogenitas tinggi = tetangga mirip = tekstur halus."
        ],
        [
            "Kenapa ada fitur asimetri?",
            "TB sering mengenai satu paru. Selisih kanan-kiri menangkap ketidakseimbangan itu."
        ]
    ],
    "Wuli": [
        [
            "Kenapa standardisasi pakai rata-rata data latih saja?",
            "Kalau memakai data uji, informasi uji bocor ke model. Uji harus benar-benar asing."
        ],
        [
            "Apa arti bobot negatif?",
            "Makin besar fitur itu, makin kecil peluang TB. Contoh: homogenitas tinggi (paru halus) → condong Normal."
        ],
        [
            "Untuk apa class_weight balanced?",
            "TB hanya 1/6 data. Tanpa bobot, model cenderung menjawab Normal. Dengan balanced, kesalahan pada TB dihitung ~3× lebih berat dan Normal ~0,6×."
        ],
        [
            "Kenapa threshold bukan 0,5?",
            "Untuk skrining TB, TB yang terlewat lebih berbahaya. Threshold dipilih di data latih supaya ≥ 90% TB tertangkap."
        ]
    ],
    "Bryan": [
        [
            "Apa beda akurasi dan AUC?",
            "Akurasi bergantung pada threshold dan proporsi kelas. AUC mengukur kemampuan mengurutkan (TB lebih tinggi dari Normal) di semua threshold."
        ],
        [
            "Bagaimana menghitung AUC manual?",
            "Bandingkan semua pasangan TB-Normal: 1 bila skor TB lebih tinggi, 0,5 bila seri, 0 bila lebih rendah. Rata-ratanya = AUC."
        ],
        [
            "Kenapa cek per sumber?",
            "TB banyak dari Belarus, Normal dari RSNA. Model bisa hanya mengenali rumah sakit. Di NLM (punya dua kelas) AUC tetap mirip → model memang melihat paru."
        ],
        [
            "Apa itu selang kepercayaan bootstrap?",
            "Data uji diambil ulang acak 1.000 kali dengan pengembalian; 95% nilai metrik berada di rentang itu. Menunjukkan seberapa stabil angka kita."
        ]
    ]
}
UJIAN_TIM = [
    [
        "Kenapa tidak memakai deep learning?",
        "Tujuannya pipeline yang bisa dijelaskan setiap langkahnya. CNN butuh GPU, sulit dijelaskan, dan di dataset ini terbukti mudah belajar asal rumah sakit (DeGrave 2021). Logistic regression bisa dihitung dengan tangan."
    ],
    [
        "Kenapa AUC kalian lebih rendah dari paper (≈0,99)?",
        "Paper memakai CNN pada citra penuh, dan sebagian kemampuannya diduga berasal dari perbedaan sumber. Kami hanya memakai 12 fitur seluruh paru tanpa zona, dicek per sumber, dan dinilai di data uji yang tidak bocor."
    ],
    [
        "Kalau dipakai di puskesmas, aman?",
        "Belum. Ini latihan akademik. Threshold disetel untuk menangkap ~90% TB, sehingga banyak Normal ikut dicurigai dan tetap perlu dokter serta tes dahak."
    ],
    [
        "Apa keterbatasan terbesar?",
        "Fitur dihitung dari paru utuh, sehingga TB kecil di puncak paru bisa tersamarkan; sekitar 7% foto TB dan 3% foto Normal gagal disegmentasi (TB berat paling sering gagal); data dari 3 sumber saja."
    ]
]


# ================================================================ per tahap (Mia, Afif, Arya, Wuli, Bryan): data apa masuk/keluar + kamus simbol
# Isinya dipakai kartu "🔎 Data apa yang dipakai" dan "📖 Kamus simbol" di setiap tab, sama seperti tab Ridlo.
ALUR_TAHAP = {
    "mia": {
        "inti": "Mia bekerja pada <b>file citra utuh</b> (belum ada pra-proses apa pun). Yang dihasilkan bukan citra baru, tetapi "
                "<b>daftar</b>: citra mana yang dipakai, termasuk grup kembar mana, dan masuk <b>latih</b> atau <b>uji</b>. "
                "pHash memakai versi kecil 32×32 citra hanya untuk sidik jari; citra itu tidak diteruskan ke tahap lain.",
        "alur": [
            ("Inventaris", "folder Normal/ dan Tuberculosis/, metadata.xlsx", "nama file, kelas, sumber, ukuran, kanal", "inventaris_semua.csv"),
            ("Baca + pHash", "setiap citra → abu-abu → 32×32 → DCT", "8×8 frekuensi rendah → 64 bit", "hash 16 digit heksadesimal"),
            ("Pasangan kembar", "semua pasangan hash (XOR, hitung bit)", "jarak Hamming ≤ 5", "pasangan_kembar.csv"),
            ("Identik", "pasangan d = 0 + korelasi thumbnail", "r ≥ 0,999", "citra yang dibuang + alasannya"),
            ("Grup", "pasangan kembar yang tersisa", "union-find, maks 20 per grup", "nomor grup tiap citra"),
            ("Bagi 80/20", "citra dipakai + kelas + grup", "StratifiedGroupKFold, seed 42", "pembagian.csv: latih / uji"),
        ],
    },
    "afif": {
        "inti": "Afif mengubah <b>file citra asli</b> (ukuran dan warna beragam) menjadi citra <b>256×256 abu-abu</b> yang seragam. "
                "Ada dua keluaran penting: <b>I_resize</b> (sebelum CLAHE, dipakai Arya untuk fitur) dan <b>I_halus</b> "
                "(sesudah CLAHE + Gauss, dipakai Ridlo untuk Otsu dan masking).",
        "alur": [
            ("Grayscale", "citra RGB (B, G, R) atau abu-abu", "Y = 0,299R + 0,587G + 0,114B", "abu-abu 0–255"),
            ("Resize", "abu-abu ukuran asli", "padding hitam ke persegi, INTER_AREA (rata 2×2)", "I_resize 256×256 → ke Arya"),
            ("CLAHE", "I_resize", "64 petak, histogram dipotong (clip 2,0), CDF → LUT, interpolasi bilinear", "I_clahe"),
            ("Gaussian", "I_clahe", "σ = 2 px (13 ketukan), dua lintasan", "I_halus → ke Ridlo"),
        ],
    },
    "arya": {
        "inti": "Arya memakai <b>masker paru Ridlo</b> (0/1) yang ditempelkan ke <b>I_resize dari Afif</b> (sebelum CLAHE), "
                "supaya kecerahan asli paru tidak diratakan CLAHE. Hasilnya <b>12 angka</b> per citra.",
        "alur": [
            ("μ, σ toraks", "I_resize di dalam kotak K", "rata-rata dan simpangan baku", "μ, σ (khusus citra ini)"),
            ("z-score", "I_resize, μ, σ", "z = (I − μ)/σ", "peta z"),
            ("median, std", "z / I_resize di masker paru kanan dan kiri", "nilai tengah, simpangan baku", "4 fitur"),
            ("GLCM", "I_resize // 8 di masker paru", "pasangan tetangga 4 arah → homogenitas", "2 fitur"),
            ("kasar lokal", "I_resize, jendela 7×7", "σ lokal / σ toraks, persentil 90", "2 fitur"),
            ("luas, asimetri", "masker paru, kotak K", "|paru|/|K|, |kanan − kiri|", "4 fitur → total 12 → ke Wuli"),
        ],
    },
    "wuli": {
        "inti": "Wuli hanya melihat <b>tabel 12 fitur</b> (satu baris per citra) dari Arya, dan <b>hanya baris LATIH</b> dari pembagian Mia. "
                "Tidak ada piksel yang dibaca lagi. Keluarannya: μ dan σ tiap fitur, 12 bobot + intercept, dan satu threshold.",
        "alur": [
            ("Standardisasi", "12 fitur data latih", "x' = (x − μ)/σ, μ dan σ dari latih", "μ, σ disimpan di model"),
            ("Latih LR", "x' latih + label", "minimalkan log-loss + L2, class_weight balanced", "w (12), b"),
            ("Skor", "x' satu citra", "s = b + Σ w·x', p = sigmoid(s)", "p 0–1"),
            ("Threshold", "p data latih yang TB", "terbesar yang masih menangkap ≥ 90% TB", "threshold → model.pkl"),
        ],
    },
    "bryan": {
        "inti": "Bryan memakai <b>skor p dari model Wuli</b> untuk citra <b>UJI</b> (yang tidak pernah dilihat saat latihan), label "
                "sebenarnya, threshold Wuli, dan sumber rumah sakit dari Mia. Keluarannya angka kinerja, bukan model baru.",
        "alur": [
            ("Confusion", "p, label, threshold", "p ≥ threshold → TB", "TP, FN, TN, FP"),
            ("Metrik", "TP, FN, TN, FP", "akurasi, sensitivitas, spesifisitas", "angka kinerja"),
            ("ROC & AUC", "p, label (tanpa threshold)", "semua threshold; semua pasangan TB–Normal", "kurva ROC, AUC"),
            ("Bootstrap", "p, label", "1.000× ambil ulang dengan pengembalian", "selang 95%"),
            ("Per sumber", "p, label, sumber", "metrik per rumah sakit", "kinerja_per_sumber.csv"),
        ],
    },
}

SIMBOL_TAHAP = {
    "mia": [
        ("f(x, y)", "f di x koma y", "nilai piksel citra kecil yang di-hash"),
        ("DCT, C(u, v)", "C di u koma v", "koefisien frekuensi: u = frekuensi mendatar, v = tegak; C(0,0) = kecerahan rata-rata"),
        ("α(k)", "alfa k", "faktor normalisasi DCT: √(1/N) untuk k = 0, √(2/N) untuk lainnya"),
        ("N", "N", "ukuran sisi citra yang di-DCT (pipeline 32, mini 8)"),
        ("median", "median", "nilai tengah koefisien frekuensi rendah; batas bit 0/1"),
        ("bit, hash", "", "bit = [C > median]; hash = deretan bit (pipeline 64 bit)"),
        ("XOR, ⊕", "eks-or", "1 bila dua bit berbeda, 0 bila sama"),
        ("d(a, b)", "jarak Hamming", "banyak bit yang berbeda antara hash a dan b"),
        ("r", "r", "korelasi thumbnail (dinormalkan z); 1 = pola kecerahan identik"),
        ("union / find", "", "union = gabungkan dua grup; find = cari akar (wakil) grup"),
        ("80/20, bertingkat", "", "80% latih, 20% uji; proporsi TB sama di kedua sisi"),
        ("grup bocor", "", "grup kembar yang anggotanya terpecah ke latih dan uji (harus 0)"),
    ],
    "afif": [
        ("R, G, B", "merah, hijau, biru", "intensitas tiap kanal warna 0–255 (OpenCV menyimpan urutan B, G, R)"),
        ("Y", "Y (luminans)", "kecerahan abu-abu = 0,299R + 0,587G + 0,114B"),
        ("I_resize", "I resize", "citra 256×256 sesudah resize (sebelum CLAHE); dipakai Arya"),
        ("n(v), h(v)", "n dari v", "histogram: banyak piksel bernilai v di satu petak"),
        ("clip", "clip", "batas relatif histogram (2,0); batas = clip × piksel petak / 256"),
        ("h'(v)", "h aksen", "histogram sesudah dipotong dan kelebihannya dibagi rata"),
        ("CDF(v)", "fungsi distribusi kumulatif", "jumlah h' dari 0 sampai v"),
        ("LUT(v)", "tabel peta", "nilai baru untuk nilai lama v = round(CDF·255/N)"),
        ("σ", "sigma", "lebar kernel Gauss (2 px); makin besar makin halus"),
        ("k(i)", "k dari i", "bobot Gauss di jarak i dari pusat, jumlah semua bobot = 1"),
        ("H(x, y)", "H", "hasil lintasan Gauss mendatar (sebelum lintasan tegak)"),
        ("I_halus", "I halus", "citra sesudah CLAHE + Gauss; dipakai Otsu Ridlo"),
    ],
    "arya": [
        ("K", "kotak toraks", "persegi panjang dari Ridlo (M2) tempat μ dan σ dihitung"),
        ("μ, σ", "mu, sigma", "rata-rata dan simpangan baku kecerahan di K (citra itu sendiri)"),
        ("z", "z-score", "(I − μ)/σ: berapa σ lebih terang/gelap dari rata-rata toraks"),
        ("median", "median", "nilai tengah z di paru"),
        ("std", "simpangan baku", "√(rata-rata (I − Ī)²) di paru"),
        ("q", "q", "level GLCM = I // 8 (0–31)"),
        ("G_θ[a, b]", "G theta", "banyak pasangan tetangga arah θ dengan level a dan b (simetris)"),
        ("P", "P", "G dinormalkan: G / ΣG"),
        ("H (homogenitas)", "", "Σ P/(1 + (a − b)²); 1 = semua tetangga sama"),
        ("σ_lokal", "sigma lokal", "simpangan baku di jendela 7×7 sekitar satu piksel"),
        ("P90", "persentil 90", "nilai yang dilampaui hanya 10% piksel"),
        ("|paru| / |K|", "luas relatif", "banyak piksel paru dibagi banyak piksel kotak"),
        ("asim", "asimetri", "|kanan − kiri|; TB sering hanya di satu sisi"),
    ],
    "wuli": [
        ("x, x'", "x, x aksen", "fitur asli dan fitur terstandar (x − μ)/σ"),
        ("y", "y", "label: 1 = TB, 0 = Normal"),
        ("w, b", "bobot, intercept", "parameter yang dipelajari; w > 0 berarti fitur naik → lebih curiga TB"),
        ("s", "skor linear", "b + Σ w·x'"),
        ("σ(s), p", "sigmoid, peluang", "1/(1 + e^(−s)): mengubah s menjadi peluang 0–1"),
        ("e", "e", "bilangan Euler ≈ 2,718"),
        ("ln", "logaritma natural", "dipakai di log-loss"),
        ("J", "fungsi rugi", "½‖w‖² + C·Σ s_i·log-loss_i; yang dikecilkan saat belajar"),
        ("C", "C", "kekuatan regularisasi kebalikan (1,0): makin kecil makin kuat menahan bobot"),
        ("s_i", "bobot kelas", "class_weight balanced: n / (2·n_kelas); TB yang sedikit dihitung lebih berat"),
        ("η, ∂J/∂w", "eta, turunan", "besar langkah dan arah penurunan gradien"),
        ("threshold", "", "batas p untuk menyebut TB; dipilih supaya ≥ 90% TB latih tertangkap"),
    ],
    "bryan": [
        ("TP, FN", "", "TB tertangkap, TB terlewat"),
        ("TN, FP", "", "Normal benar, Normal dikira TB"),
        ("akurasi", "", "(TP + TN) / semua"),
        ("sensitivitas, TPR", "", "TP / (TP + FN): persen TB tertangkap"),
        ("spesifisitas", "", "TN / (TN + FP): persen Normal benar"),
        ("FPR", "", "1 − spesifisitas"),
        ("ROC", "", "kurva TPR vs FPR untuk semua threshold"),
        ("AUC", "luas di bawah ROC", "peluang skor TB acak > skor Normal acak (seri = ½)"),
        ("n₁, n₀", "", "banyak TB dan Normal di data uji"),
        ("peringkat", "", "urutan skor dari terkecil (1) ke terbesar; dipakai rumus Mann-Whitney"),
        ("bootstrap", "", "ambil ulang n citra acak DENGAN pengembalian, ulangi 1.000×"),
        ("CI 95%", "selang kepercayaan", "persentil 2,5 sampai 97,5 dari hasil bootstrap"),
    ],
}


# ---------------------------------------------------------------- KENAPA setiap tahap dan setiap langkah simulasi
# Dipakai pemutar simulasi (demo + aplikasi) dan video per tahap (alat/buat_video_tahap.py).
# "tahap" = kenapa tahap ini ada; "langkah"[kode] = (kenapa langkah ini dilakukan, data apa yang dihitung: masuk → hitung → keluar).
KENAPA_TAHAP = {
    "mia": {
        "tahap": "Model hanya sebaik datanya. Bila foto yang sama ada di data latih DAN data uji, nilai uji tampak bagus padahal model "
                 "hanya hafal. Bila kelas timpang tidak disadari, akurasi menipu. Karena itu data dicatat, gambar kembar dicari, "
                 "lalu data dibagi latih/uji dengan aman SEBELUM tahap lain dimulai.",
        "langkah": {
            "Inventaris": ("Kita harus tahu isi data sebelum memakainya: jumlah per kelas (timpang atau tidak), asal rumah sakit "
                           "(untuk cek apakah model menyontek sumber), serta ukuran dan kanal (bekal pra-proses Afif).",
                           "Masuk: file di folder Normal/ dan Tuberculosis/ + metadata.xlsx. Dihitung: kelas, sumber, lebar × tinggi, "
                           "jumlah kanal tiap file. Keluar: tabel inventaris + rekap per kelas."),
            "DCT": ("Membandingkan piksel satu per satu gagal bila foto sedikit beda terang atau ber-noise. DCT memisahkan bentuk kasar "
                    "(frekuensi rendah) dari detail halus, jadi sidik jari citra tahan terhadap perubahan kecil.",
                    "Masuk: citra mini 8×8 (pipeline: diperkecil ke 32×32). Dihitung: setiap koefisien C(u, v) = jumlah piksel × pola "
                    "cosinus (u, v). Keluar: matriks DCT 8×8 (pipeline 32×32)."),
            "Bit": ("Angka DCT harus diringkas menjadi sidik jari pendek yang mudah dibandingkan. Membandingkan dengan median membuat "
                    "separuh bit 1 dan separuh 0, sehingga tidak bergantung pada terang-gelap foto.",
                    "Masuk: pojok kiri atas DCT 4×4 (pipeline 8×8). Dihitung: median 16 angka itu, lalu [C > median] per angka. "
                    "Keluar: 16 bit (pipeline 64 bit) = pHash."),
            "Hamming": ("Perlu satu angka 'seberapa beda' dua citra. Jarak Hamming = banyak bit yang tidak sama: 0 berarti sidik jarinya "
                        "kembar, kecil berarti sangat mirip.",
                        "Masuk: pHash dua citra. Dihitung: XOR per bit, lalu jumlah bit 1. Keluar: d (0–16; pipeline 0–64)."),
            "Semua pasangan": ("Kembar bisa tersebar di mana saja, jadi SEMUA pasangan harus dicek, bukan hanya yang bersebelahan.",
                               "Masuk: pHash 20 citra. Dihitung: d untuk 190 pasangan. Keluar: matriks jarak; pasangan dengan d ≤ batas "
                               "ditandai kembar."),
            "Identik": ("Salinan persis tidak menambah informasi, hanya membuat model hafal dan memberi bobot ganda. Salinan dengan "
                        "label berbeda membingungkan model (gambar sama, jawaban beda), jadi keduanya dibuang.",
                        "Masuk: pasangan dengan d = 0. Dihitung: korelasi thumbnail r (dinormalkan z) dan label keduanya. "
                        "Keluar: daftar citra yang dibuang."),
            "Grup": ("Foto mirip (bukan identik) masih berguna, tetapi tidak boleh terpisah ke latih dan uji, karena model akan "
                     "'mengenali' foto uji yang sudah dilihat. Union-find menggabungkan rantai kembar (A~B, B~C) menjadi satu grup.",
                     "Masuk: pasangan kembar yang tidak dibuang. Dihitung: union-find. Keluar: nomor grup per citra."),
            "Kelas timpang": ("Kalau TB hanya sedikit, model yang selalu menjawab Normal sudah tampak akurat. Ini harus diketahui supaya "
                              "Wuli memberi bobot seimbang dan Bryan memakai sensitivitas, spesifisitas, AUC.",
                              "Masuk: label citra yang dipakai. Dihitung: banyak TB dan Normal, akurasi model 'selalu Normal'. "
                              "Keluar: perbandingan kelas."),
            "80/20": ("Data uji harus disisihkan sekali dan tidak disentuh sampai evaluasi, supaya angka akhir jujur. Bertingkat menjaga "
                      "proporsi TB sama; per grup mencegah kembar bocor ke uji.",
                      "Masuk: citra + label + grup. Dihitung: StratifiedGroupKFold (5 lipatan → 1 lipatan = 20%) dengan seed 42. "
                      "Keluar: kolom bagian = latih / uji."),
        },
    },
    "afif": {
        "tahap": "Rontgen datang dari rumah sakit dan mesin yang berbeda: ukuran, kanal warna, dan kontrasnya tidak sama. Otsu (Ridlo) "
                 "hanya bekerja baik bila paru selalu tampak lebih gelap dan tidak penuh bintik noise. Pra-proses menyeragamkan semua "
                 "citra: satu kanal, 256×256, kontras lokal diratakan, noise diredam.",
        "langkah": {
            "Grayscale": ("Otsu dan fitur bekerja pada SATU angka kecerahan per piksel, bukan tiga. Bobot luminans mengikuti kepekaan "
                          "mata, jadi hasilnya sama dengan 'terang' yang dilihat dokter.",
                          "Masuk: R, G, B setiap piksel (32×32 = 1.024 piksel; pipeline 512×512). Dihitung: Y = 0,299R + 0,587G + 0,114B. "
                          "Keluar: citra abu-abu 1 kanal."),
            "Resize": ("Semua citra harus berukuran sama supaya parameter (radius, ambang luas, petak CLAHE) berlaku sama. Citra lebih kecil "
                       "juga lebih cepat. Rata-rata 2×2 meredam noise dan mencegah pola palsu.",
                       "Masuk: citra abu-abu 32×32 (pipeline 512×512). Dihitung: rata-rata setiap blok 2×2. Keluar: I_resize 16×16 "
                       "(pipeline 256×256)."),
            "Histogram": ("CLAHE harus tahu sebaran kecerahan di setiap petak sebelum meregangkan kontrasnya.",
                          "Masuk: piksel satu petak I_resize (mini 256 piksel; pipeline 1.024 piksel per petak). Dihitung: n(v) = banyak "
                          "piksel bernilai v. Keluar: histogram 256 batang."),
            "Potong": ("Tanpa pemotongan, daerah rata (mis. latar hitam) akan diregangkan berlebihan dan noisenya ikut menyala. Batas clip "
                       "membatasi penguatan kontras.",
                       "Masuk: histogram petak. Dihitung: batas = clip × piksel/256; kelebihan di atas batas dijumlah lalu dibagi rata ke "
                       "semua level. Keluar: histogram terpotong h'."),
            "CDF & LUT": ("Untuk meratakan kontras, nilai yang padat piksel harus direnggangkan. CDF memberi urutan peringkat tiap nilai; "
                          "LUT mengubah peringkat itu menjadi nilai baru 0–255.",
                          "Masuk: histogram terpotong h'. Dihitung: CDF(v) = jumlah kumulatif, LUT(v) = round(CDF(v)·255/N). Keluar: "
                          "tabel peta 256 angka."),
            "Petakan": ("Tabel peta baru berguna bila setiap piksel benar-benar diganti. Hasilnya: tepi paru dan iga lebih tegas, jadi "
                        "Otsu lebih mudah memisahkan paru.",
                        "Masuk: I_resize + LUT. Dihitung: I_clahe(x, y) = LUT(I_resize(x, y)) untuk setiap piksel. Keluar: I_clahe."),
            "Gauss →": ("CLAHE ikut menguatkan bintik noise. Bintik kecil membuat ambang Otsu memecah paru menjadi banyak potongan. Gaussian "
                        "dikerjakan mendatar dulu karena kernel 2D bisa dipisah (lebih cepat, hasil sama).",
                        "Masuk: I_clahe. Dihitung: H(x, y) = Σ k(i)·I(x+i, y), 13 bobot Gauss σ = 2, tepi dipantulkan. Keluar: H."),
            "Gauss ↓": ("Arah tegak melengkapi rata-rata berbobot 2D. Hasilnya I_halus: kontras tetap, bintik noise hilang, siap untuk "
                        "Otsu Ridlo.",
                        "Masuk: H. Dihitung: I_halus(x, y) = Σ k(i)·H(x, y+i). Keluar: I_halus (dicek vs OpenCV GaussianBlur)."),
            "Ringkas": ("Melihat seluruh rantai sekaligus menunjukkan alasan setiap langkah dan dua keluaran Afif: I_halus untuk Ridlo, "
                        "I_resize untuk Arya.",
                        "Masuk: citra asal. Dihitung: rantai grayscale → resize → CLAHE → Gauss. Keluar: 5 citra berdampingan."),
        },
    },
    "arya": {
        "tahap": "Logistic Regression tidak bisa membaca gambar; ia butuh angka. Arya meringkas paru menjadi 12 angka yang punya arti "
                 "medis: seberapa putih (bercak/opak), seberapa belang (std, GLCM, kekasaran lokal), seberapa luas paru, dan seberapa "
                 "beda kiri-kanan. Angka diambil dari I_resize (sebelum CLAHE) di dalam masker paru Ridlo.",
        "langkah": {
            "μ, σ toraks": ("Rontgen dari mesin berbeda punya terang berbeda. Membandingkan paru dengan toraks foto itu SENDIRI membuat fitur "
                            "tidak bergantung pada pengaturan mesin.",
                            "Masuk: I_resize di kotak toraks K (dari Ridlo). Dihitung: μ = rata-rata, σ = simpangan baku. Keluar: dua "
                            "angka μ dan σ."),
            "z-score": ("Angka mentah 0–255 tidak bisa dibandingkan antar foto. z-score menyatakan 'berapa σ lebih terang dari rata-rata "
                        "toraks', jadi bercak putih terlihat sebagai z positif di foto mana pun.",
                        "Masuk: I_resize + μ, σ. Dihitung: z(x, y) = (I − μ)/σ setiap piksel. Keluar: peta z."),
            "median": ("TB membuat paru lebih putih (infiltrat, konsolidasi). Median z per paru mengukur kecerahan khas paru tanpa "
                       "terganggu beberapa piksel ekstrem.",
                       "Masuk: nilai z di dalam masker paru kanan dan kiri. Dihitung: urutkan, ambil nilai tengah. Keluar: kanan_median, "
                       "kiri_median."),
            "std": ("Paru sehat cenderung rata, paru TB belang (bercak, kavitas). Simpangan baku mengukur keragaman kecerahan.",
                    "Masuk: I_resize di dalam masker per paru. Dihitung: std = √(rata-rata (I − Ī)²). Keluar: kanan_std, kiri_std."),
            "GLCM": ("std tidak tahu letak piksel. GLCM menghitung pasangan piksel BERTETANGGA, jadi membedakan tekstur halus dari "
                     "tekstur kasar walau std-nya sama.",
                     "Masuk: I_resize dikuantisasi (piksel // 8 → 32 level) di dalam masker. Dihitung: banyak pasangan (a, b) bertetangga "
                     "jarak 1 di 4 arah. Keluar: 4 matriks GLCM."),
            "Homogenitas": ("Matriks GLCM terlalu besar untuk model. Homogenitas meringkasnya jadi satu angka: tinggi bila tetangga mirip "
                            "(halus), rendah bila belang.",
                            "Masuk: 4 GLCM. Dihitung: P = G/ΣG, H = Σ P/(1 + (a − b)²), dirata-rata 4 arah. Keluar: glcm_homogen per paru."),
            "kasar lokal": ("Bercak TB sering kecil dan setempat. std seluruh paru bisa tidak berubah, tetapi jendela kecil di sekitar "
                            "bercak menjadi sangat belang.",
                            "Masuk: I_resize di dalam masker. Dihitung: std di jendela 7×7 setiap piksel, dibagi σ toraks, lalu persentil 90. "
                            "Keluar: kasar_lokal per paru."),
            "12 fitur": ("Wuli butuh satu baris angka per citra dengan urutan tetap. Selisih kiri-kanan ditambahkan karena TB sering "
                         "hanya di satu sisi.",
                         "Masuk: 5 fitur × 2 paru. Dihitung: + |luas kanan − luas kiri| dan |median kanan − median kiri|. Keluar: "
                         "12 angka per citra."),
        },
    },
    "wuli": {
        "tahap": "12 angka dari Arya harus diubah menjadi satu keputusan TB/Normal. Logistic Regression memberi bobot pada setiap fitur "
                 "(bisa dibaca: fitur mana mendorong ke TB), mengeluarkan peluang 0–1, lalu threshold memutuskan. Model sederhana "
                 "ini dipilih supaya setiap keputusan bisa dijelaskan.",
        "langkah": {
            "Data": ("Model belajar dari contoh berlabel. Dua fitur dipakai di simulasi supaya titik dan garis keputusan bisa digambar "
                     "di bidang datar.",
                     "Masuk: 12 citra latih asli (fitur Arya + label Mia). Dihitung: ambil 2 fitur paling memisahkan (AUC tertinggi). "
                     "Keluar: tabel 12 × 2 + titik di bidang."),
            "Standardisasi": ("Fitur punya satuan berbeda (std puluhan, luas pecahan). Tanpa disamakan, bobot dan penalti L2 tidak adil. "
                              "μ dan σ diambil dari data LATIH saja agar data uji tidak bocor.",
                              "Masuk: fitur latih. Dihitung: μ, σ per fitur; x' = (x − μ)/σ. Keluar: fitur baku (rata-rata 0, sd 1)."),
            "Belajar": ("Bobot terbaik tidak diketahui di awal. Gradient descent menggeser w dan b sedikit demi sedikit ke arah yang "
                        "menurunkan log-loss, sampai garis keputusan memisahkan TB dari Normal sebaik mungkin.",
                        "Masuk: x', y, bobot kelas (balanced), C = 1. Dihitung: p = σ(b + w·x'), gradien ∂J/∂w, ∂J/∂b, langkah η. "
                        "Keluar: w, b per iterasi + kurva J."),
            "Prediksi": ("Jumlah berbobot s bisa bernilai berapa saja. Sigmoid mengubahnya menjadi peluang 0–1 yang mudah dibaca.",
                         "Masuk: x' satu citra + w, b. Dihitung: s = b + Σ w·x', p = 1/(1 + e^(−s)). Keluar: peluang TB p."),
            "Threshold": ("Batas 0,5 bukan yang terbaik untuk skrining. Melewatkan pasien TB lebih berbahaya daripada salah curiga, jadi "
                          "threshold dipilih agar ≥ 90% TB latih tertangkap.",
                          "Masuk: skor p semua TB latih. Dihitung: urutkan, ambil skor urutan ke-(k+1) terendah. Keluar: threshold."),
            "Model asli": ("Model sungguhan memakai 12 fitur dengan cara hitung yang sama. Bobot menunjukkan fitur mana yang paling "
                           "berpengaruh dan arahnya.",
                           "Masuk: 12 fitur latih asli (3.224 citra). Dihitung: scikit-learn LogisticRegression (C = 1, balanced). "
                           "Keluar: 12 bobot + intersep + μ, σ + threshold (model.pkl)."),
        },
    },
    "bryan": {
        "tahap": "Model harus diuji pada citra yang tidak pernah dilihat saat belajar. Bryan mengukur seberapa sering model benar, "
                 "berapa TB yang terlewat, seberapa yakin angka itu (bootstrap), dan apakah model menyontek asal rumah sakit.",
        "langkah": {
            "Data uji": ("Nilai pada data latih terlalu optimis (model sudah melihatnya). Hanya data uji yang memberi gambaran jujur "
                         "untuk pasien baru.",
                         "Masuk: 12 citra uji asli + 12 fitur. Dihitung: skor p model asli. Keluar: tabel skor + label."),
            "Confusion": ("Satu angka akurasi menyembunyikan JENIS salah. Confusion matrix memisahkan TB terlewat (FN, berbahaya) dari "
                          "Normal dicurigai (FP, hanya pemeriksaan lanjut).",
                          "Masuk: skor p, threshold Wuli, label. Dihitung: ŷ = [p ≥ threshold], lalu cocokkan dengan y satu per satu. "
                          "Keluar: TP, FN, TN, FP."),
            "Metrik": ("Akurasi bisa menipu bila kelas timpang. Sensitivitas (TB tertangkap) dan spesifisitas (Normal benar) "
                       "menunjukkan kekuatan di tiap kelas.",
                       "Masuk: TP, FN, TN, FP. Dihitung: (TP+TN)/n, TP/(TP+FN), TN/(TN+FP). Keluar: 3 persen."),
            "ROC": ("Metrik di atas bergantung pada satu threshold. ROC menunjukkan semua pilihan threshold sekaligus.",
                    "Masuk: skor + label. Dihitung: untuk setiap threshold dari tinggi ke rendah: TPR, FPR. Keluar: titik-titik kurva ROC."),
            "AUC": ("Perlu satu angka yang tidak bergantung threshold. AUC = peluang TB acak diberi skor lebih tinggi daripada Normal "
                    "acak: 0,5 = menebak, 1 = sempurna.",
                    "Masuk: skor TB dan Normal. Dihitung: bandingkan setiap pasangan TB–Normal (menang 1, seri ½). Keluar: AUC."),
            "Bootstrap": ("Data uji terbatas, jadi AUC bisa kebetulan tinggi atau rendah. Bootstrap memperkirakan rentang AUC bila data uji "
                          "diambil ulang.",
                          "Masuk: skor + label data uji. Dihitung: 1.000× ambil n citra acak dengan pengembalian, hitung AUC. Keluar: "
                          "persentil 2,5–97,5 = CI 95%."),
            "Per sumber": ("Bila TB dan Normal datang dari rumah sakit berbeda, model bisa belajar 'ciri rumah sakit', bukan TB. AUC di "
                           "dalam SATU sumber (NLM punya TB dan Normal) mengecek hal itu.",
                           "Masuk: skor, label, sumber. Dihitung: AUC terpisah per sumber. Keluar: tabel AUC per sumber."),
        },
    },
    "ridlo": {
        "tahap": "Fitur Arya harus dihitung HANYA di paru. Tulang, jantung, latar, dan teks di foto akan mengacaukan angka bila ikut "
                 "dihitung. Ridlo membuat masker paru kanan dan kiri dari citra halus I dengan Otsu dan operasi masker yang bisa "
                 "dijelaskan langkah demi langkah.",
        "langkah": {
            "Citra": ("Masking dan Otsu bekerja langsung pada angka kecerahan. Melihat angkanya membuat setiap keputusan bisa dihitung "
                      "tangan.",
                      "Masuk: citra halus I dari Afif (mini 28×28; pipeline 256×256). Dihitung: belum ada. Keluar: grid angka 0–255."),
            "Otsu 1": ("Ambang tubuh vs latar berbeda di setiap foto. Otsu memilih ambang otomatis yang paling memisahkan dua kelompok "
                       "kecerahan, tanpa angka tetap.",
                       "Masuk: histogram SEMUA piksel I. Dihitung: w₀, w₁, μ₀, μ₁, σ²_B(t) untuk setiap t. Keluar: t₁ = argmax σ²_B."),
            "M1": ("Perlu tahu di mana tubuh berada untuk membatasi pencarian paru.",
                   "Masuk: I + t₁. Dihitung: m₁ = [I > t₁] setiap piksel. Keluar: masker tubuh 0/1."),
            "M2": ("Paru selalu di dalam rongga dada. Kotak toraks membuang latar dan tepi foto; garis tengah (tulang belakang) memisahkan "
                   "paru kanan dari kiri.",
                   "Masuk: m₁ dan I. Dihitung: proporsi tubuh per kolom/baris P_x, P_y > τ; kolom paling terang di tengah. Keluar: kotak K "
                   "+ x_tengah."),
            "Otsu 2": ("Di dalam dada, pemisahnya berbeda: paru (gelap) vs jaringan/tulang (terang). Otsu dihitung ulang hanya di kotak K "
                       "supaya latar tidak ikut memengaruhi ambang.",
                       "Masuk: histogram piksel I di dalam K. Dihitung: σ²_B(t) setiap t. Keluar: t₂."),
            "M3": ("Paru adalah daerah gelap di dalam dada.",
                   "Masuk: I, t₂, K. Dihitung: G = [I ≤ t₂] ∧ K. Keluar: masker gelap G."),
            "M4": ("Udara di luar tubuh (ketiak, bahu) juga gelap dan menempel ke tepi kotak. Kupas tepi menghapusnya sebelum memilih "
                   "potongan paru.",
                   "Masuk: G. Dihitung: jalan dari 4 sisi kotak, piksel gelap yang tersambung ke tepi dikupas (atas/bawah dibatasi). "
                   "Keluar: D = G tanpa pinggiran gelap."),
            "M5a": ("Paru kadang tersambung ke udara luar lewat celah tipis. Erosi memutus sambungan tipis itu.",
                    "Masuk: D. Dihitung: E = min di tetangga + (erosi), cincin T = piksel tepi kotak. Keluar: E dan T."),
            "M5b": ("Setelah diputus, setiap potongan dinilai sendiri: potongan yang banyak menyentuh tepi adalah udara luar.",
                    "Masuk: E, T. Dihitung: label potongan, luas, kontak dengan T, batas √luas. Keluar: potongan kandidat paru."),
            "M5c": ("Erosi tadi mengikis tepi paru. Dilasi mengembalikan ukurannya, lalu dipotong dengan D supaya tidak melebar keluar.",
                    "Masuk: kandidat + D. Dihitung: max di tetangga + (dilasi), lalu ∧ D. Keluar: A."),
            "M6": ("Iga dan pembuluh membuat celah di paru. Closing menyambung potongan yang terpisah celah sempit.",
                   "Masuk: A. Dihitung: dilasi lalu erosi (lingkaran radius r), ∧ K. Keluar: S."),
            "M7": ("Masih ada potongan kecil yang bukan paru. Paru kanan dan kiri adalah potongan TERBESAR di tiap sisi garis tengah.",
                   "Masuk: S, x_tengah. Dihitung: label, luas, pusat tiap potongan; ambil terbesar kiri dan kanan. Keluar: 2 potongan paru."),
            "M8": ("Bercak putih di paru (justru tanda TB!) bisa membuat lubang di masker. Lubang diisi supaya fitur menghitung SELURUH "
                   "paru; QC menolak masker yang luasnya tidak wajar (di luar 8–55% citra).",
                   "Masuk: 2 potongan paru. Dihitung: banjir dari tepi citra, 0 yang tidak terjangkau = lubang → 1; QC: harus 2 paru dan luas di rentang wajar. "
                   "Keluar: masker paru kanan + kiri."),
        },
    },
}


# ================================================================ Wuli: logistic regression diringkas (4 langkah memutuskan + 2 asal angka),
# dipakai demo HTML dan aplikasi. Tampilan awal: judul, satu kalimat, satu angka. Rinciannya dibuka lewat "Penjelasan lengkap".
# (judul, alamat, catatan). Tiap tautan dibuka dan dicocokkan isinya pada 4 Desember 2026.
LR_SUMBER = {
    "sk_lr": ("scikit-learn 1.9.1: LogisticRegression", "https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html",
              "arti C, solver lbfgs, class_weight, n_iter_"),
    "sk_rumus": ("scikit-learn 1.9.1: User Guide, Logistic regression", "https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression",
                 "fungsi kesalahan = log-loss + penalti; solver lbfgs (cara quasi-Newton, mendekati BFGS)"),
    "sk_scaler": ("scikit-learn 1.9.1: StandardScaler", "https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html",
                  "z = (x − u) / s, u dan s dari data latih"),
    "sk_kelas": ("scikit-learn 1.9.1: compute_class_weight", "https://scikit-learn.org/stable/modules/generated/sklearn.utils.class_weight.compute_class_weight.html",
                 "rumus balanced = n_samples / (n_classes × jumlah tiap kelas)"),
    "g_norm": ("Google ML Crash Course: Normalization", "https://developers.google.com/machine-learning/crash-course/numerical-data/normalization",
               "penskalaan z-score (bahasa Inggris)"),
    "g_lr": ("Google ML Crash Course: Logistic regression", "https://developers.google.com/machine-learning/crash-course/logistic-regression",
             "model yang memperkirakan peluang (bahasa Inggris)"),
    "g_sigmoid": ("Google ML Crash Course: Sigmoid function", "https://developers.google.com/machine-learning/crash-course/logistic-regression/sigmoid-function",
                  "keluaran sigmoid selalu di antara 0 dan 1"),
    "g_loss": ("Google ML Crash Course: Loss and regularization", "https://developers.google.com/machine-learning/crash-course/logistic-regression/loss-regularization",
               "log-loss dan regularisasi"),
    "g_gd": ("Google ML Crash Course: Gradient descent", "https://developers.google.com/machine-learning/crash-course/linear-regression/gradient-descent",
             "contohnya regresi linear; dipakai di sini untuk ide menggeser bobot sedikit demi sedikit"),
    "g_thr": ("Google ML Crash Course: Thresholds and the confusion matrix", "https://developers.google.com/machine-learning/crash-course/classification/thresholding",
              "peluang di atas ambang masuk kelas positif; biaya kesalahan memengaruhi pilihan ambang"),
    "who_triase": ("WHO TPP database: community-based triage/referral test for TB (2015)",
                   "https://www.who.int/tools/target-product-profile-database/item/defining-the-needs-for-next-generation-assays-for-tuberculosis-tuberculosis-diagnostic-find-5074",
                   "minimal: sensitivitas di atas 90%, spesifisitas di atas 70%; halaman berstatus arsip (Archive)"),
    "who_2025": ("WHO: berita Target Product Profiles untuk tes skrining TB (2025)",
                 "https://www.who.int/news/item/13-08-2025-who-releases-new-target-product-profiles-for-tuberculosis-screening-tests",
                 "ada profil target skrining yang lebih baru; angka targetnya belum terverifikasi (berita ini tidak memuat angka)"),
}


def lr_langkah(info: dict, bobot: list[dict], uji: dict) -> list[dict]:
    """Enam kartu Tahap 4. info = ringkasan['tahap4'], uji = ringkasan['tahap5'], bobot = isi hasil/4_model/bobot_model.csv.
    Angka model hanya berasal dari tiga masukan itu dan config.py (atau hitungan langsung darinya).
    rontgen: angka kunci yang bergantung pada rontgen yang dibuka ('s', 'p', 'putus'); diisi oleh demo / aplikasi."""
    def a(x, d=3):
        return f"{x:,.{d}f}".replace(",", "_").replace(".", ",").replace("_", ".").replace("-", "−")

    def p(x):
        return a(100 * x, 1) + "%"

    n, n1, n0 = info["n_latih"], info["n_tb"], info["n_normal"]
    thr, b0 = info["threshold"], info["intercept"]
    urut = sorted(bobot, key=lambda r: -r["bobot"])
    per = {r["fitur"]: r for r in bobot}
    contoh = urut[0]
    target = C.TARGET_SENSITIVITY
    boleh = int((1 - target) * n1)                 # sama dengan threshold_sensitivitas()
    kena = round(info["sens_latih"] * n1)
    cw1, cw0 = n / (2 * n1), n / (2 * n0)
    p_nol = 1 / (1 + math.exp(-b0))
    ci = uji["ci95"]["sensitivitas"]

    def K(kunci, kelompok, judul, kalimat, angka, ket, rumus, simbol, contoh_isi, alasan, sumber, rontgen=None, bobot_tabel=None):
        return {"kunci": kunci, "kelompok": kelompok, "judul": judul, "kalimat": kalimat, "angka": angka, "ket": ket, "rontgen": rontgen,
                "rumus": rumus, "simbol": simbol, "contoh": contoh_isi, "alasan": alasan, "sumber": sumber, "bobot": bobot_tabel}

    pakai, asal = "Cara model memutuskan satu rontgen", "Dari mana angka-angkanya (dikerjakan sekali, sebelum model dipakai)"
    return [
        K("skala", pakai, "Samakan skala",
          "Tiap ukuran dari rontgen diubah menjadi “seberapa jauh dari rata-rata”, supaya adil dibandingkan.",
          str(len(bobot)), "ukuran rontgen (disebut fitur) yang disamakan skalanya",
          "x′ = (x − rata-rata) ÷ sd",
          [("x", "nilai asli satu fitur pada rontgen ini"), ("rata-rata", "rata-rata fitur itu di rontgen latih (contoh untuk belajar)"),
           ("sd", "simpangan baku: seberapa menyebar nilai fitur itu di rontgen latih"),
           ("x′", "nilai baru. 0 = persis rata-rata; +1 = satu sd di atasnya; −1 = satu sd di bawahnya")],
          [f"{contoh['fitur']}: rata-rata latih {a(contoh['rata2_latih'])}, sd {a(contoh['sd_latih'])}. "
           f"Nilai satu sd di atas rata-rata (sekitar {a(contoh['rata2_latih'] + contoh['sd_latih'])}) menjadi x′ = +1."],
          [f"Skala aslinya jauh berbeda: rata-rata kanan_std {a(per['kanan_std']['rata2_latih'], 2)}, sedangkan rata-rata kanan_luas "
           f"{a(per['kanan_luas']['rata2_latih'])}. Setelah disamakan, bobot di langkah 2 bisa dibandingkan satu sama lain.",
           "Rata-rata dan sd dihitung <b>hanya dari data latih</b>, supaya data uji tidak ikut mengajari model."],
          ["sk_scaler", "g_norm"]),
        K("jumlah", pakai, "Kali bobot, lalu jumlahkan",
          "Tiap ukuran dikali besar pengaruhnya (disebut bobot), lalu semuanya dijumlahkan menjadi satu skor.",
          None, "skor s rontgen ini; makin besar, makin condong ke TB",
          "s = b + w₁·x′₁ + w₂·x′₂ + … + w₁₂·x′₁₂\n  = b + Σ w·x′",
          [("s", "skor gabungan; boleh negatif atau positif, belum berupa peluang"), ("w", "bobot satu fitur, hasil belajar (langkah 5)"),
           ("x′", "nilai fitur setelah disamakan skalanya (langkah 1)"), ("Σ", "jumlahkan untuk ke-12 fitur"),
           ("b", f"intercept, angka awal sebelum fitur dihitung; di model ini {a(b0)}")],
          [f"Kalau semua fitur persis rata-rata (semua x′ = 0), maka s = b = {a(b0)}.",
           f"Fitur {contoh['fitur']} yang satu sd di atas rata-rata menambah skor sebesar bobotnya, {a(contoh['bobot'])}."],
          ["Dengan cara ini sumbangan tiap fitur bisa dilihat satu per satu dan dihitung dengan tangan.",
           "Bobot positif: nilai di atas rata-rata mendorong ke TB. Bobot negatif: mendorong ke Normal.",
           "<b>Keterbatasan:</b> bobot bekerja bersama-sama dan sebagian fitur mengukur hal serupa (misalnya ukuran yang sama untuk paru kanan "
           "dan kiri), jadi satu bobot jangan dibaca sebagai sebab medis. Contohnya kiri_luas berbobot positif "
           f"(+{a(per['kiri_luas']['bobot'])}), padahal keterangan fiturnya menghubungkan paru yang <i>kecil</i> dengan masalah."],
          ["g_lr", "sk_lr"], "s", [{"fitur": r["fitur"], "arti": r["arti"], "bobot": a(r["bobot"])} for r in urut]),
        K("sigmoid", pakai, "Ubah jadi angka 0 sampai 1",
          "Skor tadi diubah menjadi angka antara 0 dan 1; makin dekat 1, makin kuat dugaan TB menurut model.",
          None, "peluang TB menurut model untuk rontgen ini",
          "p = 1 ÷ (1 + e^(−s))",
          [("p", "peluang TB menurut model, antara 0 dan 1"), ("s", "skor dari langkah 2"), ("e", "bilangan tetap, sekitar 2,718"),
           ("e^(−s)", "e dipangkatkan minus s")],
          ["s = 0 menjadi p = 0,5.", f"Semua fitur rata-rata: s = {a(b0)}, sehingga p = {a(p_nol)}."],
          ["Skor s bisa bernilai berapa saja. Fungsi ini (namanya <b>sigmoid</b>) selalu menghasilkan angka di antara 0 dan 1, "
           "dan skor yang lebih besar selalu memberi angka yang lebih besar.",
           "p adalah dugaan model, bukan kepastian dan bukan diagnosis. Karena TB sengaja diberi bobot lebih berat saat belajar "
           "(langkah 5), p juga tidak boleh dibaca sebagai persentase penderita TB di masyarakat."],
          ["g_sigmoid", "g_lr"], "p"),
        K("putus", pakai, "Bandingkan dengan batas, lalu putuskan",
          f"Kalau angkanya {a(thr)} atau lebih, jawabannya TB (perlu diperiksa lanjut); kalau kurang, Normal.",
          a(thr), "batas keputusan (threshold)",
          f"jawaban = TB      bila p ≥ {a(thr, 4)}\njawaban = Normal  bila p < {a(thr, 4)}",
          [("p", "peluang TB menurut model (langkah 3)"), (a(thr, 4), "batas keputusan; asalnya dijelaskan di langkah 6")],
          [f"Di {a(uji['n_uji'], 0)} rontgen uji (tidak dipakai belajar): {uji['TP']} TB tertangkap, <b>{uji['FN']} TB terlewat</b>, "
           f"{uji['TN']} Normal dijawab benar, <b>{uji['FP']} Normal dikira TB</b>."],
          ["Batasnya tidak memakai 0,5, tetapi dipilih dari data latih berdasarkan sasaran banyaknya kasus TB yang harus tertangkap.",
           "“TB” di sini berarti dicurigai dan perlu pemeriksaan lanjutan. Ini alat belajar, bukan alat diagnosis."],
          ["g_thr"], "putus"),
        K("belajar", asal, "Bagaimana bobot dipelajari",
          "Komputer menebak, mengukur seberapa salah tebakannya, lalu memperbaiki bobot berulang-ulang.",
          a(n, 0), f"rontgen latih ({a(n1, 0)} TB, {a(n0, 0)} Normal)",
          "yang diperkecil:  J = ½·‖w‖² + C · Σ c · log-loss\n"
          "satu rontgen:     log-loss = −[ y·ln p + (1−y)·ln(1−p) ]\n"
          "bobot kelas:      c = n ÷ (2 × n_kelas)\n"
          "gradien bobot j:  ∂J/∂wⱼ = C · Σ c·(p − y)·x′ⱼ + wⱼ\n"
          "gradien b:        ∂J/∂b  = C · Σ c·(p − y)",
          [("J", "total “denda” yang ingin dibuat sekecil mungkin"), ("‖w‖²", "jumlah kuadrat semua bobot; denda untuk bobot yang terlalu besar (penalti L2)"),
           ("C", f"pengatur kuatnya penalti; di sini {a(C.LR_C, 0)}. Makin kecil C, makin kuat penaltinya"),
           ("Σ", "jumlahkan untuk semua rontgen latih"), ("y", "jawaban sebenarnya: 1 = TB, 0 = Normal"), ("p", "tebakan model (langkah 3)"),
           ("ln", "logaritma natural"), ("log-loss", "denda satu tebakan: kecil bila yakin dan benar, besar bila yakin tetapi salah"),
           ("c", "pengali denda menurut kelas"), ("n, n_kelas", "jumlah semua rontgen latih, dan jumlah di kelas itu"),
           ("∂J/∂wⱼ", "gradien: ke arah mana dan seberapa cepat J berubah bila bobot ke-j dinaikkan sedikit")],
          [f"Bobot kelas TB = {a(n, 0)} ÷ (2 × {a(n1, 0)}) = <b>{a(cw1, 2)}</b>. Normal = {a(n, 0)} ÷ (2 × {a(n0, 0)}) = <b>{a(cw0, 2)}</b>.",
           "Contoh hitungan (bukan dari data): jawaban sebenarnya TB. Bila p = 0,9, log-loss = −ln 0,9 = 0,105. Bila p = 0,1, log-loss = −ln 0,1 = 2,303.",
           "Awalnya semua bobot dan b bernilai 0, sehingga p = 0,5 untuk setiap rontgen dan log-loss tiap rontgen = −ln 0,5 = 0,693.",
           "Lalu berulang: hitung p, hitung denda, hitung gradien, geser bobot ke arah yang menurunkan denda.",
           f"Berhenti setelah <b>{info['iterasi']} putaran</b>, sebelum batas maksimal 5.000, karena syarat berhentinya sudah terpenuhi. "
           f"Rata-rata log-loss di data latih di akhir: <b>{a(info['log_loss_latih'])}</b> (tanpa bobot kelas). Intercept b = {a(b0)}."],
          [f"TB jauh lebih sedikit ({a(n1, 0)} banding {a(n0, 0)}). Dengan bobot kelas (class_weight = balanced), kesalahan pada 1 rontgen TB "
           f"dihitung sekitar {a(cw1 / cw0, 1)} kali kesalahan pada 1 rontgen Normal, supaya TB tidak terabaikan.",
           "Penalti pada bobot besar dipakai supaya model tidak terlalu menghafal data latih.",
           f"C = {a(C.LR_C, 0)} adalah nilai bawaan scikit-learn. <b>Keterbatasan:</b> nilai ini ditetapkan saja, tidak dibandingkan dengan nilai C lain.",
           "Penggeser bobotnya bernama <b>lbfgs</b> (pilihan bawaan scikit-learn). Rumus gradien di atas menunjukkan arah turun; "
           "lbfgs yang menentukan seberapa jauh melangkah.",
           "Data uji tidak disentuh pada tahap ini."],
          ["sk_lr", "sk_rumus", "sk_kelas", "g_loss", "g_gd"]),
        K("batas", asal, "Bagaimana batas dipilih",
          f"Batas disetel pada rontgen latih supaya paling sedikit {a(100 * target, 0)} dari 100 kasus TB tertangkap.",
          p(info["sens_latih"]), f"TB latih tertangkap; di data uji {p(uji['sensitivitas'])}",
          f"k = ⌊(1 − {a(target, 2)}) × n_TB⌋\nbatas = skor TB urutan ke-(k + 1), diurutkan dari yang terkecil",
          [("n_TB", "jumlah rontgen TB di data latih"), ("k", "jumlah kasus TB yang boleh terlewat"), ("⌊ ⌋", "bulatkan ke bawah"),
           ("sensitivitas", "dari semua yang benar TB, berapa persen yang dijawab TB"),
           ("spesifisitas", "dari semua yang benar Normal, berapa persen yang dijawab Normal")],
          [f"k = ⌊{a(1 - target, 2)} × {a(n1, 0)}⌋ = {boleh}. Batas = skor TB urutan ke-{boleh + 1} = <b>{a(thr, 4)}</b>.",
           f"Data latih: sensitivitas {p(info['sens_latih'])} ({kena} dari {a(n1, 0)} TB), spesifisitas {p(info['spes_latih'])}.",
           f"Data uji: sensitivitas <b>{p(uji['sensitivitas'])}</b> ({uji['TP']} dari {uji['n_tb']} TB), spesifisitas {p(uji['spesifisitas'])}. "
           f"Selang kepercayaan 95% untuk sensitivitas uji: {p(ci[0])} sampai {p(ci[1])}."],
          [f"<b>Keterbatasan:</b> di data uji sensitivitas <b>belum mencapai {a(100 * target, 0)}%</b>. Angka latih diukur pada data yang sama "
           "dengan yang dipakai melatih model dan memilih batas, jadi angka uji lebih jujur menggambarkan rontgen baru.",
           "Sasaran 90% dipakai karena melewatkan orang sakit dianggap lebih merugikan daripada salah curiga.",
           "Pembanding: profil WHO 2015 untuk tes triase TB (kini berstatus arsip) meminta sensitivitas di atas 90% dan spesifisitas di atas 70% "
           "terhadap tes konfirmasi. WHO menerbitkan profil skrining baru pada 2025; angka targetnya belum terverifikasi di sini. "
           "Hasil pada dataset ini tidak membuktikan program memenuhi syarat WHO."],
          ["g_thr", "who_triase", "who_2025"]),
    ]


# ================================================================ DATA & KELAS SEBELUM PRA-PROSES (tab 'Data' dan 'Kelas')
# Versi ringkas: setiap butir 1 baris tabel. Dipakai demo HTML dan aplikasi (isi sama). Angka dibaca dari hasil Mia.

def _n(x, d: int = 0) -> str:
    """Angka gaya Indonesia: 3.500 dan 0,95."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    s = f"{x:,.{d}f}"
    return s.replace(",", "#").replace(".", ",").replace("#", ".")


def _seksi(judul: str, kolom: list, isi: list, pengantar: str = "", warna: str = "") -> dict:
    return {"judul": judul, "pengantar": pengantar, "warna": warna, "tabel": {"kolom": kolom, "isi": isi}, "kartu": []}


SUMBER_SINGKAT = {
    "NLM": "Montgomery (AS) + Shenzhen (Tiongkok); satu-satunya yang punya dua kelas → dipakai cek AUC NLM",
    "Belarus": "portal TB Belarus; hanya TB",
    "RSNA": "RSNA Pneumonia Challenge (NIH); hanya Normal, ±¾ seluruh data",
}

KOLOM_CSV = [
    ("inventaris_semua.csv", "file, label, kelas, sumber", "nama file; 1 = TB, 0 = Normal; asal rumah sakit"),
    ("inventaris_semua.csv", "terbaca, tinggi, lebar, kanal", "bisa dibuka?; ukuran px; 1 atau 3 kanal"),
    ("inventaris_semua.csv", "phash", "sidik jari 64 bit (16 digit heksa)"),
    ("inventaris_semua.csv", "dipakai, alasan_dibuang", "lolos atau tidak; alasannya"),
    ("inventaris_semua.csv", "grup", "nomor grup kembar (selalu satu sisi latih/uji)"),
    ("pasangan_kembar.csv", "file_i, file_j, kelas_i, kelas_j", "dua foto yang mirip + kelasnya"),
    ("pasangan_kembar.csv", "hamming, r_thumbnail, identik", "bit beda (0–64); korelasi 32×32; salinan?"),
    ("pembagian.csv", "path, bagian", "lokasi file untuk Afif; latih / uji"),
]

TANDA_TB = [
    ("Infiltrat / konsolidasi", "bercak putih berawan, sering di paru atas", "kekasaran lokal, homogenitas, std"),
    ("Kavitas", "lubang gelap berdinding tebal di dalam bercak", "kekasaran lokal (lubang diisi Ridlo M8)"),
    ("Nodul", "bintik putih kecil", "kekasaran lokal, std"),
    ("TB milier", "butir halus 1–3 mm merata di kedua paru", "homogenitas, kekasaran lokal"),
    ("Fibrosis", "paru mengerut, garis putih kasar", "luas, asimetri luas"),
    ("Efusi pleura", "sudut bawah paru tumpul & putih (cairan)", "luas, asimetri luas; sering gagal QC"),
    ("Kelenjar hilus", "pangkal paru menebal", "sedikit (di tepi masker)"),
    ("Kalsifikasi", "titik seputih tulang (bekas TB lama)", "kecil"),
]

ANATOMI_NORMAL = [
    ("Udara paru", "dua daerah gelap besar", "yang dicari Otsu 2"),
    ("Pembuluh darah", "garis halus bercabang", "tekstur ringan di dalam paru"),
    ("Iga & selangka", "pita putih melengkung", "ditutup closing (M5)"),
    ("Jantung", "putih di tengah, condong kiri", "paru kiri sedikit lebih kecil"),
    ("Diafragma", "kubah putih di bawah paru", "batas bawah masker"),
    ("Sudut kostofrenikus", "runcing dan gelap", "ujung bawah masker runcing"),
    ("Trakea", "pipa gelap di tengah atas", "dibuang (bukan 2 paru terbesar)"),
]


def data_kelas(hasil) -> dict:
    """Isi tab 'Data' dan 'Kelas' (sebelum pra-proses Afif), ringkas. Mengembalikan {'data': [...], 'kelas': [...]}."""
    import json
    from pathlib import Path

    import pandas as pd

    hasil = Path(hasil)
    R = json.loads((hasil / "ringkasan.json").read_text(encoding="utf-8"))
    D0, Q, M4, E = R["tahap0"], R.get("tahap2", []), R.get("tahap4", {}), R.get("tahap5", {})

    def baca(nama, **kw):
        p = hasil / "0_data" / nama
        return pd.read_csv(p, **kw) if p.exists() else None
    inv, bag = baca("inventaris_semua.csv", dtype={"phash": str}), baca("pembagian.csv")
    pst = hasil / "3_fitur" / "statistik_fitur_latih.csv"
    stat = pd.read_csv(pst) if pst.exists() else None

    nT, nN = D0["n_tb_file"], D0["n_normal_file"]
    sp = {(r["bagian"], r["kelas"]): r["n"] for r in D0["split"]}
    q = {r["kelas"]: r for r in Q if r.get("sumber") == "SEMUA"}
    sumber = sorted({r["sumber"] for r in D0["sumber"]})
    src = {s_: {r["kelas"]: r["n"] for r in D0["sumber"] if r["sumber"] == s_} for s_ in sumber}
    nTp = sum(v.get("TB", 0) for v in src.values())
    nNp = sum(v.get("Normal", 0) for v in src.values())
    lu = lambda k: f"{_n(sp.get(('latih', k), 0))} / {_n(sp.get(('uji', k), 0))}"  # noqa: E731

    # ---------------------------------------------------------------- DATA
    kanal = {str(k): int(v) for k, v in D0.get("kanal", {}).items()}
    k1 = kanal.get("1", 0)
    k1_tb = inv is not None and k1 and set(inv[inv["kanal"] == 1]["kelas"]) == {"TB"}
    uk = ", ".join(f"{r['lebar']}×{r['tinggi']}" for r in D0["ukuran"])
    dib = inv[~inv["dipakai"].astype(bool)]["file"].tolist() if inv is not None else []

    data = [
        _seksi("A · Asal data", ["Butir", "Isi", "Catatan"], [
            ["Dataset", "TB Chest X-ray Database (Kaggle; Rahman dkk., IEEE Access 2020)", "publik, bisa diulang"],
            ["Folder", "Normal\\ dan Tuberculosis\\ + metadata .xlsx", "metadata → URL asal (sumber)"],
            ["Nama file", "Normal-1.png, Tuberculosis-1.png, …", "nomor urut saja, tanpa data pasien"],
            ["Label y", "dari nama folder: Tuberculosis → 1, Normal → 0", "baru dipakai Wuli & Bryan"],
        ]),
        _seksi("B · Sumber", ["Sumber", "TB", "Normal", "Latih / uji", "Segmentasi berhasil", "Catatan"], [
            [s_, _n(src[s_].get("TB", 0)), _n(src[s_].get("Normal", 0)),
             (f"{_n(int(((bag['sumber'] == s_) & (bag['bagian'] == 'latih')).sum()))} / "
              f"{_n(int(((bag['sumber'] == s_) & (bag['bagian'] == 'uji')).sum()))}") if bag is not None else "–",
             ", ".join(f"{r['kelas']} {_n(r['persen_berhasil'], 1)}%" for r in Q if r.get("sumber") == s_) or "–",
             SUMBER_SINGKAT.get(s_, "")] for s_ in sumber]
            + [["Semua", _n(nTp), _n(nNp), f"{_n(sum(v for (b, _), v in sp.items() if b == 'latih'))} / "
                                           f"{_n(sum(v for (b, _), v in sp.items() if b == 'uji'))}", "", ""]]),
        _seksi("C · Bentuk file", ["Sifat", "Nilai", "Artinya untuk Afif"], [
            ["Format", "PNG (lossless)", "detail halus tidak hilang"],
            ["Kedalaman", "8 bit: 0 = hitam (udara), 255 = putih (tulang/cairan)", "histogram 256 level"],
            ["Ukuran", f"{uk} px, semua sama", "resize 512 → 256 = rata-rata 2×2"],
            ["Kanal", ", ".join(f"{_n(v)} file {k} kanal" for k, v in sorted(kanal.items())),
             ("file 1 kanal semuanya TB → disamakan oleh grayscale" if k1_tb else "disamakan oleh grayscale")],
        ]),
        _seksi("D · Pembersihan (Mia)", ["Langkah", "Hasil"], [
            ["Gambar kembar (Hamming ≤ 5)", f"{_n(D0['n_pasangan_kembar'])} pasangan → {_n(D0['n_grup_kembar'])} grup, selalu satu sisi"],
            ["Salinan identik dibuang", f"{_n(D0['n_dibuang'])} file" + (f": {', '.join(dib)}" if dib else "")],
            ["Tidak terbaca", _n(D0["n_tidak_terbaca"])],
            ["Diteruskan ke Afif", f"{_n(D0['n_dipakai'])} citra ({_n(nTp)} TB + {_n(nNp)} Normal)"],
            ["Bagi 80/20 (sekali, bertingkat)", f"latih / uji: TB {lu('TB')}, Normal {lu('Normal')}; grup bocor {_n(D0['grup_bocor'])}"],
        ]),
        _seksi("E · Kolom file catatan Mia (hasil\\0_data\\)", ["File", "Kolom", "Arti"], [list(r) for r in KOLOM_CSV]),
        _seksi("F · Yang diterima Afif", ["Masuk", "Dibaca jadi", "Diubah Afif"], [
            ["path dari pembagian.csv", "uint8 512×512 (×3 atau ×1), 0–255", "grayscale → resize 256 → CLAHE → Gaussian"]]),
    ]

    # ---------------------------------------------------------------- KELAS
    n_lat, t_lat, nm_lat = M4.get("n_latih"), M4.get("n_tb"), M4.get("n_normal")
    cw = (n_lat / (2 * t_lat), n_lat / (2 * nm_lat)) if n_lat and t_lat and nm_lat else None
    kelas = [
        _seksi("A · Angka per kelas", ["", "TB", "Normal"], [
            ["label y", "1 (positif, yang dicari)", "0"],
            ["file → dipakai", f"{_n(nT)} → {_n(nTp)}", f"{_n(nN)} → {_n(nNp)}"],
            ["latih / uji", lu("TB"), lu("Normal")],
            ["segmentasi berhasil", f"{_n(q['TB']['persen_berhasil'], 1)}%" if "TB" in q else "–",
             f"{_n(q['Normal']['persen_berhasil'], 1)}%" if "Normal" in q else "–"],
            ["melatih / dinilai (lolos QC)", f"{_n(t_lat)} / {_n(E.get('n_tb'))}", f"{_n(nm_lat)} / {_n(E.get('n_normal'))}"],
            ["bobot kelas (balanced)", _n(cw[0], 2) if cw else "–", _n(cw[1], 2) if cw else "–"],
        ], pengantar=f"Timpang 1 : {_n(nNp / nTp, 1) if nTp else '–'}. Model 'selalu Normal' sudah akurat "
                     f"{_n(100 * D0['baseline_selalu_normal'], 1)}% tapi menemukan 0 TB → pakai sensitivitas, spesifisitas, AUC."),
        _seksi("B · Kelas TB (y = 1): tanda di rontgen", ["Tanda", "Tampak", "Fitur yang menangkap"], [list(r) for r in TANDA_TB],
               pengantar="Infeksi <i>Mycobacterium tuberculosis</i>. Satu foto bisa punya satu atau beberapa tanda.", warna="tb"),
        _seksi("C · Kelas Normal (y = 0): anatomi biasa", ["Bagian", "Tampak", "Di pipeline"], [list(r) for r in ANATOMI_NORMAL],
               pengantar="Tanpa kelainan paru. Bagian ini ada juga di foto TB, jadi bukan tanda penyakit.", warna="normal"),
    ]
    if stat is not None:
        kelas.append(_seksi("D · Beda TB vs Normal (median data latih)", ["Fitur", "TB", "Normal", "AUC 1 fitur"],
                            [[r.fitur, _n(r.TB_median, 3), _n(r.Normal_median, 3), _n(float(r.auc_satu_fitur), 2)] for r in stat.itertuples()],
                            pengantar="AUC 0,5 = tidak membeda. Kecerahan (median) hampir sama; beda paling jelas di tekstur, luas, asimetri."))
    kelas.append(_seksi("E · Jebakan", ["Jebakan", "Singkatnya"], [
        ["Kelas = sumber", f"Belarus hanya TB, RSNA hanya Normal → dicek di NLM: AUC {_n(E.get('auc_nlm'), 3)} ≈ semua {_n(E.get('auc'), 3)}"],
        ["Label dari folder", "tidak diperiksa ulang; bekas TB pun berlabel TB"],
        ["Tidak ada penyakit lain", "pneumonia/kanker tidak ada di data → bisa dijawab TB"],
        ["TB berat sering gagal segmentasi", "yang gagal tidak dipakai → evaluasi sedikit optimistis"],
    ]))
    return {"data": data, "kelas": kelas}
