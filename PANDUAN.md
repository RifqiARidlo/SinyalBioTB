# TBChestXray: Deteksi Tuberkulosis pada Citra Rontgen Dada dengan Segmentasi Paru Otsu, 12 Fitur Statistik-Tekstur, dan Logistic Regression

Mengolah citra, mengekstrak fitur untuk paru. Dua pintu masuk, dua-duanya bernama **TBChestXray**:

| Menu `MULAI.bat` | Apa | Kapan dipakai |
|---|---|---|
| 1 · TBChestXray demo | `hasil/demo_paru.html`: halaman HTML statis, 2 contoh (TB & Normal) sudah dihitung pipeline, dibagi per orang | presentasi, dibagikan tanpa Python |
| 2 · TBChestXray aplikasi | `app_uji.py` (Streamlit, localhost:8501): rontgen apa saja diproses langsung, ada tab Belajar mendalam | menguji gambar baru, belajar/menjelaskan tiap tahap |

Kedua pintu masuk berisi penjelasan yang **sama** (satu sumber teks: `materi.py`):

| Isi | Demo (menu 1) | Aplikasi (menu 2) |
|---|---|---|
| 📐 Dasar & rumus baku (rumus standar + arti simbol + sumber) | di atas setiap tab orang | di atas setiap tab + setiap bab Belajar mendalam |
| 🔎 Data apa yang dipakai Otsu dan masking? | tab Ridlo | tab 2 Segmentasi + bab 4b |
| 📖 Kamus simbol (43 simbol: cara baca + arti) | tab Ridlo | tab 2 Segmentasi + bab 4b |
| 🎬 Animasi masking 14 adegan (Data → Otsu 1 → M1 … M8 → Arya) | tab Ridlo, tombol Putar | tab 2 Segmentasi + bab 4b, tombol Putar + buat MP4 |
| 🖼️ Ilustrasi semua 14 langkah dalam satu layar (+ poster PNG) | tab Ridlo | tab 2 Segmentasi + bab 4b, tombol unduh poster |
| 🧪 Simulasi hitung tangan: rontgen mini 28×28, 13 langkah, angka di setiap piksel, klik/pilih piksel → hitungannya | tab Ridlo (klik kotak) | tab 2 Segmentasi + bab 4b (isi x, y) |
| 🎞️ Simulasi bergerak (▶ Putar): Otsu mencoba t satu per satu, profil dijumlah kolom demi kolom, jendela + bergeser piksel demi piksel (erosi/dilasi/closing), kupas tepi berjalan dari 4 sisi, nomor potongan menyebar, air dari tepi mencari lubang; angka hitungan berubah tiap bingkai | tab Ridlo (▶ Putar, geser bingkai, klik piksel = lompat) | tab 2 Segmentasi + bab 4b (▶ Putar, geser bingkai) |
| Masking lengkap M1–M8 (rumus per komponen + angka + alasan) | tab Ridlo | tab 2 Segmentasi + bab 4b |
| 📒 Hitungan nyata Ridlo (Otsu 1, M1, M2, Otsu 2, M3–M8): tujuan, aturan berurutan, angka rontgen ini dimasukkan ke rumus (n, Σ, rata-rata μ, varians σ², total, σ²_W + σ²_B = σ_T²), tabel Otsu di beberapa t, cara garis tengah dicari dan dicek, gambar + grafik | tab Ridlo | tab 2 Segmentasi |
| 🔍 Tab Pipeline tahap 5–9 dirinci per langkah tab Ridlo (5 = Otsu 1 + M1 + M2, 6 = Otsu 2 + M3, 7 = M4 + M5a–c, 8 = M6 + M7, 9 = M8): gambar sebelum, sesudah, perubahan, angka rontgen ini, aturan, hitungan di titik yang diklik | tab Pipeline (di bawah tahap 5–9) | tab 0 Pipeline (di bawah tahap 5–9) |
| 🔎 Data apa yang dipakai + 📖 kamus simbol untuk **Mia, Afif, Arya, Wuli, Bryan** (alur langkah: data masuk → yang dihitung → keluaran; 12–13 simbol per orang) | tab tiap orang | tab 1 Afif, 3 Arya, 4 Wuli, 5 Bryan, Kelas & kondisi paru (Mia) |
| 🎞️ Simulasi hitung tangan bergerak per orang (data mini, ▶ Putar, geser bingkai, klik kotak = lompat): **Mia** 20 citra mini 8×8 → DCT, bit sidik, Hamming, pasangan identik/mirip, grup, split 80/20 · **Afif** RGB 32×32 → grayscale, resize 2×2, histogram + clip + CDF CLAHE, Gaussian → dan ↓ · **Arya** μ σ toraks, z-score, median, std, GLCM 4 arah, homogenitas, kasar lokal, 12 fitur · **Wuli** 12 citra, standardisasi, gradient descent garis keputusan + loss, sigmoid, threshold · **Bryan** 12 citra uji, confusion matrix, metrik, ROC, AUC pasangan, bootstrap, AUC per sumber | tab tiap orang | tab yang sama (pemutar yang sama persis) |
| 🖼️ Ilustrasi semua langkah sekaligus (hasil akhir tiap langkah) untuk Mia, Afif, Arya, Wuli, Bryan | tab tiap orang | tab yang sama (expander) |
| 🎯 Kenapa tahap ini dilakukan + kenapa setiap langkah + 📥 data yang dihitung (masuk → hitung → keluar), untuk keenam orang termasuk Ridlo | di setiap simulasi | di setiap simulasi |
| 🎬 Video simulasi per orang (Mia, Afif, Arya, Wuli, Bryan; ±2–3 menit: kartu 'kenapa tahap ini', lalu tiap langkah dengan kenapa, data, rumus, animasi) + poster semua langkah | tab tiap orang (video dari `hasil\video\`) | tab yang sama: putar file atau tombol "Buat video MP4" |
| 🖱️ Klik gambar = pilih titik piksel yang diperiksa | tab Pipeline (klik gambar) | semua gambar bertanda kotak merah muda di tab 0–5: klik → slider x, y ikut pindah |
| 🗂️ **Data sebelum pra-proses** (asal data, sumber, bentuk file, pembersihan Mia, kolom CSV, yang diterima Afif) dan **Kelas TB & Normal** (angka per kelas, tanda TB, anatomi normal, 12 fitur, jebakan); ringkas, 1 baris per butir, teks dari `materi.data_kelas` | tab Data, tab Kelas (sebelum Afif; tombol di atas juga membuka tab ini) | tab Data sebelum pra-proses, tab Kelas TB & Normal (sebelum tab 1 Afif) |
| 🎓 Panduan ujian (tanya-jawab per orang) | tab Panduan Ujian | tab 🎓 Panduan ujian |

**Demo tanpa dataset**: bila hanya teks/tampilan yang berubah, `python -m paru.demo --ulang` membangun ulang `hasil\demo_paru.html` dari data yang sudah tertanam di dalamnya (gambar & angka tetap).

**Video + poster**: menu 6 membuat `hasil\video\masking_<nama>.mp4` (±70 detik, 14 adegan) dan `ilustrasi_masking_<nama>.png` (semua langkah dalam 1 gambar) untuk 2 contoh demo; bisa diputar di PowerPoint.
Menu 6 juga membuat `hasil\video\simulasi_<mia|afif|arya|wuli|bryan>.mp4` dan `ilustrasi_simulasi_<...>.png` (`python alat\buat_video_tahap.py`, bisa `--tahap afif`). Semua video bisa diputar di PowerPoint,
browser, dan HP. Rontgen lain: `python alat\buat_video_masking.py --file <png>` atau tombol "Buat video MP4" di aplikasi.
Video H.264 butuh ffmpeg (paket `imageio-ffmpeg`, opsional); tanpa ffmpeg dibuat MP4 codec mp4v (VLC/Windows/PowerPoint).

**Data apa yang dipakai masking?** Sama dengan Otsu: citra halus I (sesudah CLAHE + Gaussian). Otsu hanya menghasilkan angka t
dari histogram; masker dibuat dengan membandingkan setiap piksel I dengan t (M1: I > t₁, M3: I ≤ t₂ di dalam kotak). Sesudah M3,
M4–M8 hanya mengolah masker 0/1 (posisi, bentuk, luas). Fitur Arya dihitung dari I_resize (sebelum CLAHE) di dalam masker paru.

Deteksi TB dari rontgen dada dengan pipeline yang bisa dijelaskan langkah demi langkah:
**pra-proses → segmentasi paru (Otsu) → 12 fitur → Logistic Regression → evaluasi**.
Setiap tahap dikerjakan dan dijelaskan oleh satu orang. Ini alat belajar, bukan alat diagnosis.

Penjelasan lengkap (rumus, matriks piksel, animasi Otsu, tanya-jawab ujian) ada di **`hasil\demo_paru.html`**.
Buka lewat menu 1. Tab **Pipeline** mengikuti satu rontgen melewati 11 tahap: setiap tahap menunjukkan input vs output,
nilai piksel, matriks, peta selisih, rumus, dan tombol hitung di titik yang diklik. Kotak AUC/akurasi/sensitivitas/spesifisitas
di bagian atas bisa diklik untuk melihat rumus dengan angka asli. Tombol **Kelas & kondisi paru** menjelaskan isi tiap kelas.
Setiap tab juga menampilkan potongan kode Python yang benar-benar dijalankan. Tab **Ridlo** dibuka dengan kartu **📐 Dasar & rumus baku** (Otsu + 4 jenis operasi masker), lalu kartu **Masking lengkap M1–M8**: rumus setiap masker, tabel komponen (arti, nilai di rontgen ini, alasan/dari mana), tabel potongan udara luar dan potongan yang dipilih/dibuang. Angkanya dihitung `paru/demo.py` (`rincian_masking`) dengan fungsi dan parameter yang sama dengan pipeline.

## Mulai cepat

1. Instal **Python 3.11** dari https://www.python.org/downloads/windows/. Di layar pertama installer,
   **centang "Add python.exe to PATH"**. Cukup sekali per laptop.
2. Klik dua kali **`MULAI.bat`**. Pada pemakaian pertama library terinstal otomatis (perlu internet, ±3–5 menit).
3. Pilih menu:

| Menu | Isi |
|---|---|
| 1 | Demo semua tahap di browser (`hasil\demo_paru.html`) |
| 2 | Aplikasi uji (localhost:8501): drag-and-drop satu rontgen atau pilih dari `data_uji_holdout\`. Kartu SUSPEK TB / Tidak suspek, lalu tab 0 Pipeline 14 tahap + 0 Data (Mia) dan 15 Evaluasi (Bryan): 1–4 Pra-proses (Afif), 5–9 Segmentasi Otsu (Ridlo, dirinci per langkah M), 10–13 Fitur dipecah per langkah: z-score, GLCM, kekasaran lokal, 12 fitur (Arya), 14 Keputusan LR (Wuli) — dengan heatmap yang bisa diklik (input vs output, matriks 7×7, peta selisih, rumus, hitungan di titik yang dipilih slider x/y). Lalu tab 1 Pra-proses, 2 Segmentasi Otsu (slider t + histogram σ²_B), 3 Fitur, 4 Keputusan LR (kalkulator y), 5 Evaluasi AUC & akurasi (slider threshold, ROC), Kelas & kondisi paru, dan **📚 Belajar mendalam** (12 bab, lihat di bawah). Setiap tab punya kode Python aslinya |
| 3 | Jalankan pipeline penuh dengan dataset asli (±1–3 menit) |
| 4 | Uji instalasi dengan 160 rontgen sintetis (±30 detik) |
| 5 | Bungkus folder menjadi ZIP untuk dibagikan |
| 6 | Buat video animasi masking M1–M8 (MP4) untuk 2 contoh demo, di `hasil\video\` |

Kalau ZIP yang kamu terima sudah berisi folder `hasil`, menu 1 dan 2 langsung bisa dipakai.
Untuk menu 3, dataset Kaggle *Tuberculosis (TB) Chest X-ray Database* ditaruh di `TB_Chest_Radiography_Database\`
(berisi `Normal\`, `Tuberculosis\`, dan file metadata .xlsx). Bila folder itu tidak ada, program menanyakan lokasinya.

## Pembagian tugas

| Tahap | Orang | File | Isi |
|---|---|---|---|
| 0 Data | Mia | `paru/tahap0_data.py` | inventaris, gambar kembar (pHash + Hamming), kelas timpang, bagi 80/20 sekali (bertingkat, kembar satu sisi) |
| 1 Pra-proses | Afif | `paru/tahap1_praproses.py` | grayscale Y = 0,299R + 0,587G + 0,114B, resize 512→256 (rata-rata 2×2), CLAHE (clip 8), Gaussian σ = 2 |
| 2 Segmentasi | Ridlo | `paru/tahap2_segmentasi.py` | Otsu 1 → batas toraks + garis tengah; Otsu 2 di kotak → kupas tepi + buang udara luar → closing → 2 terbesar → isi lubang; QC |
| 3 Fitur | Arya | `paru/tahap3_fitur.py` | per paru: median z, std, GLCM homogenitas, kekasaran lokal, luas; asimetri luas & median (12 fitur) |
| 4 Model | Wuli | `paru/tahap4_model.py` | standardisasi (data latih), Logistic Regression C = 1 balanced, threshold sensitivitas 90% di data latih |
| 5 Evaluasi | Bryan | `paru/tahap5_evaluasi.py` | confusion matrix, akurasi, sensitivitas, spesifisitas, AUC + bootstrap, AUC per sumber, galeri FN/FP |

File bersama: `paru/config.py` (semua parameter + alasan), `paru/satu_citra.py` (tahap 1→3 untuk satu citra),
`run_pipeline.py` (menjalankan semuanya), `app_uji.py` (aplikasi), `belajar.py` (tab Belajar mendalam), `paru/demo.py` + `paru/demo_template.html` (demo).
Materi belajar (tidak mengubah pipeline): `materi.py` (teks bersama), `simulasi_masking.py` (simulasi Ridlo 28×28),
`simulasi_tahap.py` (simulasi mini Mia/Afif/Arya/Wuli/Bryan; memanggil fungsi pipeline yang sama dan dicek dengan assert),
`simulasi_pemutar.js` (satu pemutar untuk demo dan aplikasi), `komponen/klik_citra/` (gambar yang bisa diklik di aplikasi),
`rincian_ridlo.py` (hitungan nyata Ridlo per rontgen), `pipa_ridlo.py` (tahap 5–9 di tab Pipeline dirinci per langkah M), `video_tahap.py` + `alat/buat_video_tahap.py` (video simulasi per orang); teks "kenapa" ada di `materi.py` (`KENAPA_TAHAP`).
Laporan akhir (tidak mengubah pipeline): `alat/laporan_gambar.py` (gambar, mutual information, top-k fitur, tabel semua pasien) lalu `alat/buat_laporan.py` → `hasil/laporan/Laporan_Akhir_TBChestXray.docx` + `.pdf` (PDF lewat MS Word).

## Hasil saat ini (data uji, 806 citra)

| Metrik | Nilai |
|---|---|
| AUC | 0,950 |
| Sensitivitas | 86,5% |
| Spesifisitas | 88,8% |
| Akurasi | 88,5% (model "selalu Normal": 83,5%, sensitivitas 0%) |
| AUC subset NLM (satu sumber, dua kelas) | 0,949 |
| Segmentasi berhasil | TB 92,9%, Normal 96,7% (yang gagal tidak dipakai) |

AUC di subset NLM hampir sama dengan AUC keseluruhan. Artinya model tidak sekadar mengenali asal rumah sakit.
Threshold dipilih di data latih untuk sensitivitas 90%; di data uji tercapai 86,5%.

## Keputusan desain yang perlu disebut saat presentasi

- **Fitur dari citra resize, bukan CLAHE.** CLAHE meratakan kecerahan per petak, sehingga paru yang memutih karena TB
  bisa terlihat normal. CLAHE dan Gaussian hanya dipakai untuk membantu Otsu.
- **12 fitur dipilih dari 15 kandidat sederhana** dengan cross-validation di data latih saja (data uji tidak dipakai).
  Versi pertama (z-score di dalam paru, entropi, kontras) hanya mencapai AUC ±0,67, karena menormalkan di dalam paru
  menghapus informasi "paru lebih putih".
- **Tanpa zona dan tanpa deep learning**, supaya setiap langkah bisa dihitung dan dijelaskan dengan tangan.
- **Kupas tepi** (Ridlo): dari setiap sisi kotak toraks berjalan ke dalam; piksel gelap sebelum menabrak dinding dada
  dibuang (dari atas/bawah paling dalam 15% tinggi kotak, karena puncak paru bisa menyentuh tepi atas). Tanpa langkah ini 61% masker bocor ke daerah gelap di pinggir foto (bukan paru), dan AUC hanya 0,878.
- **Segmentasi gagal tidak dipakai** (TB 7,1%, Normal 3,3%). TB berat lebih sering gagal karena paru tidak lagi gelap,
  jadi angka evaluasi sedikit optimistis untuk kasus berat. Tidak ada kotak cadangan.

## Hasil yang ditulis

```
hasil\
  demo_paru.html                    halaman penjelasan semua tahap
  video\masking_<nama>.mp4          animasi masking M1–M8 (menu 6)
  video\ilustrasi_masking_<nama>.png  semua langkah masking dalam 1 gambar (menu 6)
  ringkasan.json                    semua angka ringkas
  0_data\pembagian.csv              citra dipakai + latih/uji + grup kembar
  0_data\pasangan_kembar.csv
  2_segmentasi\qc_segmentasi.csv    berhasil/gagal per kelas dan sumber
  2_segmentasi\segmentasi_gagal.csv
  3_fitur\fitur.csv                 12 fitur semua citra
  3_fitur\statistik_fitur_latih.csv
  4_model\model.pkl, bobot_model.csv
  5_evaluasi\skor_uji.csv, kinerja_per_sumber.csv
data_uji_holdout\TB, \Normal        salinan citra uji untuk dicoba di aplikasi
```

## Tab Belajar mendalam (bahan belajar)

Tab terakhir di aplikasi membedah rontgen yang sedang dibuka, satu bab per tahap (13 bab). Setiap bab diawali 4 kartu:
**data masuk → yang dihitung → keputusan program → data keluar**, lalu langkah bernomor dengan angka asli, grafik, dan tabel.
Langkah perantara yang tidak disimpan pipeline dihitung ulang dengan fungsi yang sama dan dicek sama persis (tanda ✔).
Pipeline tidak diubah.

| Bab | Isi |
|---|---|
| 0 Peta besar | diagram alur, bentuk/tipe/rentang data di setiap tahap, berapa angka yang dibawa ke tahap berikutnya |
| 1 Data (Mia) | pHash langkah demi langkah (32×32 → DCT → 64 bit), jarak Hamming ke semua foto, foto paling mirip, kelas timpang |
| 2 Sinyal (Afif) | profil 1 baris piksel + garis t Otsu, histogram, spektrum FFT (Gaussian = filter lolos-rendah, teori vs terukur), konvolusi 1D |
| 3 CLAHE & Gaussian (Afif) | histogram petak → clip → CDF → LUT, interpolasi 4 petak, Gaussian 13×13 bobot × piksel, bukti tanpa Gaussian |
| 4 Otsu (Ridlo) | data masuk, histogram, kurva w₀ w₁ μ₀ μ₁, σ²_B dan σ²_W, tabel calon t, hitung tangan di t*, η, keputusan per piksel, sensitivitas t, latihan matriks 4×4 yang bisa diubah |
| 4b Masking lengkap (Ridlo) | dibuka dengan: data apa yang dipakai Otsu dan masking, kamus simbol, animasi 14 adegan (+ tombol buat MP4); lalu 8 masker M1–M8 berurutan; tiap masker: rumus, tabel komponen (arti, nilai di rontgen ini, alasan/dari mana), tabel potongan, aliran jumlah piksel |
| 5 Kotak toraks (Ridlo) | profil kolom/baris + batas 25%, garis tengah dari kolom paling terang |
| 6 Kupas tepi (Ridlo) | 4 arah kupas berwarna, contoh 1 baris (cumprod), tabel setiap potongan: luas, kontak tepi, keputusan udara/kandidat |
| 7 Morfologi (Ridlo) | kuas lingkaran, dilasi → erosi, zoom celah yang ditutup, tabel potongan: luas, pusat, sisi, dipilih/dibuang |
| 8 Isi lubang & QC (Ridlo) | lubang yang diisi (bercak TB), aturan QC, ringkasan jumlah piksel tiap langkah |
| 8b Kenapa masker begini? (Ridlo) | dasar setiap aturan masker, jejak keputusan 1 piksel (aturan mana yang membuangnya), sebab batas bawah paru per kolom (diafragma terang / dikupas / erosi / potongan lain), alasan setiap potongan abu-abu yang dibuang di langkah 2 terbesar |
| 9 Fitur (Arya) | z-score, median, std, GLCM (matriks + bobot + contoh 4×4), kekasaran lokal, luas, asimetri, posisi rontgen ini vs TB/Normal |
| 10 LR (Wuli) | standardisasi, air terjun kontribusi, sigmoid, latihan ulang dengan gradient descent (bobot = scikit-learn), pemilihan threshold |
| 11 Evaluasi (Bryan) | confusion matrix, AUC tangan 4×4 + rumus peringkat, bootstrap CI, per sumber |

## Batasan (diketahui, sengaja tidak diubah)

Segmentasi hanya memakai kecerahan + aturan bentuk, jadi ada kasus yang memang tidak tertangani. Pipeline tidak diubah supaya angka evaluasi tetap sama.

| Batasan | Penyebab | Contoh | Akibat |
|---|---|---|---|
| Foto terpotong rapat | tubuh mengisi seluruh foto, Otsu 1 tidak menemukan latar | `Tuberculosis-434.png` | kotak toraks = seluruh citra, Otsu 2 sama dengan Otsu 1 (t₂ = t₁); cincin tepi kotak kosong (erosi OpenCV menganggap luar citra = 1), jadi aturan kontak udara luar tidak bisa bekerja, hanya kupas tepi |
| Paru menyentuh tepi kiri/kanan foto | kupas tepi berjalan ke dalam selama piksel gelap; dari kiri/kanan panjangnya tidak dibatasi, dan dinding dada yang biasanya menghentikannya tidak terlihat | `Tuberculosis-434.png` (paru kiri bawah) | bagian paru itu ikut dibuang sebagai "udara luar", batasnya lurus mendatar |
| Paru di balik diafragma/jantung | bayangan hati, diafragma, jantung terang (> t₂) | hampir semua foto | sudut bawah belakang paru tidak masuk masker |
| Foto portable AP | kontras rendah, posisi miring | sebagian FP di data uji | segmentasi berisik, skor bisa naik |

Penjelasan dan visualnya: aplikasi → tab 📚 Belajar mendalam → bab 5 dan 8b (muncul peringatan otomatis).

## Masalah umum

| Gejala | Solusi |
|---|---|
| "Python tidak ditemukan" | Instal Python dari python.org, centang Add to PATH, buka ulang jendela |
| Instalasi library gagal | Perlu internet; hapus folder `.venv` lalu jalankan ulang `MULAI.bat` |
| "Folder dataset tidak ditemukan" | Tempel path folder dataset saat ditanya (salin dari address bar Explorer) |
| Menu 1/2: "Belum ada model/demo" | Jalankan menu 3 (data asli) atau menu 4 (sintetis) dulu |
| Aplikasi tidak terbuka di browser | Buka manual http://localhost:8501; tutup jendela hitam untuk berhenti |
| Laptop sangat lambat | Ubah `WORKERS=0` menjadi `2` di `jalankan_pipeline.bat` |
