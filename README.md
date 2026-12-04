# TBChestXray: Deteksi Tuberkulosis pada Citra Rontgen Dada dengan Segmentasi Paru Otsu, 12 Fitur Statistik-Tekstur, dan Logistic Regression

Pipeline sederhana yang setiap langkahnya bisa dijelaskan dan dihitung tangan, tanpa deep learning:

grayscale → resize 256 → CLAHE → Gaussian → Otsu 2× (batas toraks, lalu paru) + kupas tepi → 12 fitur → logistic regression

| Tahap | Pemilik | Kode |
|---|---|---|
| 0 Data (cek duplikat, bagi 80/20) | Mia | `paru/tahap0_data.py` |
| 1 Pra-proses | Afif | `paru/tahap1_praproses.py` |
| 2 Segmentasi Otsu | Ridlo | `paru/tahap2_segmentasi.py` |
| 3 Fitur | Arya | `paru/tahap3_fitur.py` |
| 4 Model | Wuli | `paru/tahap4_model.py` |
| 5 Evaluasi | Bryan | `paru/tahap5_evaluasi.py` |

Hasil di data uji (806 citra, tidak dipakai melatih): AUC 0,950, akurasi 88,5%, sensitivitas 86,5%, spesifisitas 88,8%.

## Menjalankan

1. Instal Python 3.11 (centang *Add to PATH*).
2. Klik dua kali `MULAI.bat`:
   - menu 1: TBChestXray demo, HTML statis semua tahap (`hasil/demo_paru.html`)
   - menu 2: TBChestXray aplikasi, Streamlit interaktif (`app_uji.py`) di http://localhost:8501
   - menu 3: jalankan pipeline penuh (butuh dataset)
   - menu 6: video animasi masking M1–M8 (Ridlo) dan video simulasi Mia, Afif, Arya, Wuli, Bryan (`hasil/video/*.mp4`) untuk presentasi

Demo dan aplikasi berisi penjelasan yang sama (teks di `materi.py`): dasar & rumus baku di setiap tab, data apa yang dipakai
Otsu dan masking, kamus simbol, animasi masking 14 adegan, ilustrasi semua langkah (poster PNG), simulasi hitung tangan
rontgen mini 28×28 per piksel (bisa diputar bergerak piksel demi piksel), masking lengkap M1–M8, dan panduan ujian.
Tahap Mia, Afif, Arya, Wuli, dan Bryan juga punya alur data, kamus simbol, simulasi hitung tangan bergerak dengan data mini,
dan ilustrasi semua langkah, serta video per orang. Setiap tahap dan langkah menjelaskan kenapa dilakukan dan data apa yang dihitung.
Sebelum tahap Afif ada tab **Data** (setiap butir data sebelum pra-proses) dan tab **Kelas** (TB & Normal, setiap tanda dijelaskan sendiri).
Di aplikasi, gambar bisa diklik untuk memilih titik piksel yang diperiksa (sama seperti demo).

Dataset: [TB Chest Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset), ekstrak ke folder `TB_Chest_Radiography_Database/`. Folder `hasil/` sudah berisi model dan demo, jadi aplikasi bisa dicoba tanpa dataset (unggah rontgen sendiri).

Penjelasan lengkap: [PANDUAN.md](PANDUAN.md). Alat belajar, bukan alat diagnosis.
