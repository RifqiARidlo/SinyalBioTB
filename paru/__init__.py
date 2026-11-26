"""Pipeline deteksi TB sederhana: pra-proses -> segmentasi Otsu -> 12 fitur -> Logistic Regression.

tahap0_data.py        Mia    inventaris, gambar kembar (pHash), bagi 80/20
tahap1_praproses.py   Afif   grayscale, resize, CLAHE, Gaussian
tahap2_segmentasi.py  Ridlo  Otsu, batas toraks, masker paru, QC
tahap3_fitur.py       Arya   z-score toraks, median, std, GLCM, kekasaran lokal, luas, asimetri
tahap4_model.py       Wuli   standardisasi, Logistic Regression, threshold
tahap5_evaluasi.py    Bryan  confusion matrix, akurasi, sensitivitas, spesifisitas, AUC, per sumber
satu_citra.py                tahap 1-3 untuk satu citra (dipakai pipeline, demo, dan aplikasi uji)
"""
