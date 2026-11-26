"""Semua parameter pipeline di satu tempat, masing-masing dengan alasan singkat.

Pemilik tiap bagian: Mia (data), Afif (pra-proses), Ridlo (segmentasi), Arya (fitur), Wuli (model), Bryan (evaluasi).
"""

SEED = 42
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

# ---------------- Tahap 0 (Mia): data ----------------
PHASH_DCT = 32           # citra diperkecil ke 32x32 lalu DCT
PHASH_KEEP = 8           # ambil 8x8 frekuensi terendah -> 64 bit sidik jari
HAMMING_MAX = 5          # jarak Hamming <= 5 bit (dari 64) -> dianggap gambar kembar
CORR_DUP = 0.999         # Hamming 0 dan korelasi thumbnail >= 0,999 -> salinan identik, dibuang
GROUP_MAX = 20           # satu grup kembar paling banyak 20 citra (mencegah rantai A~B~C~... menggabung semua)
TEST_FRACTION = 0.20     # 80% latih, 20% uji; dibagi SEKALI, bertingkat per kelas, kembar selalu satu sisi

# ---------------- Tahap 1 (Afif): pra-proses ----------------
TARGET_SIZE = 256        # 512 -> 256: setiap piksel baru = rata-rata blok 2x2
CLAHE_CLIP = 2.0         # batas histogram per petak = 2,0 x (1024 piksel / 256 level) = 8
CLAHE_TILE = (8, 8)      # 8x8 petak -> tiap petak 32x32 px pada citra 256
SMOOTH_SIGMA = 2.0       # Gaussian sigma 2 px sebelum Otsu: meredam noise supaya paru tidak pecah jadi bintik

# ---------------- Tahap 2 (Ridlo): segmentasi paru ----------------
PROFILE_THRESHOLD = 0.25       # kolom/baris termasuk toraks bila > 25% pikselnya tubuh (Otsu 1)
MIDLINE_SEARCH = (0.35, 0.65)  # garis tengah (tulang belakang) dicari di 35-65% lebar kotak toraks
ERODE_RADIUS = 3               # erosi radius 3 px: memutus sambungan tipis paru dengan udara luar
KUPAS_MAKS_ATAS_BAWAH = 0.15   # kupas dari atas/bawah maksimal 15% tinggi kotak (puncak paru bisa menyentuh tepi atas)
KUPAS_BINGKAI = 6              # 6 px paling luar kotak dianggap gelap saat mengupas (abaikan garis/label putih di pinggir foto)
AIR_CONTACT_RATIO = 1.0        # komponen = udara luar bila panjang kontak dengan tepi kotak > 1,0 x akar(luas)
CLOSE_RADIUS = 6               # closing radius 6 px: menyambung potongan paru yang terpisah iga
LUNG_Y_RANGE = (0.15, 0.85)    # pusat paru harus di 15-85% tinggi citra
MIN_LUNG_FRACTION = 0.03       # satu paru minimal 3% luas citra
LUNG_AREA_RANGE = (0.08, 0.55) # QC: luas kedua paru wajar 8-55% citra

# ---------------- Tahap 3 (Arya): fitur ----------------
GLCM_LEVELS = 32         # level GLCM = piksel // 8 -> 32 level (jarak 1 px, 4 arah)
LOCAL_WIN = 7            # jendela 7x7 px untuk kekasaran lokal (256 px ~ 43 cm film -> 7 px ~ 1,2 cm)

# ---------------- Tahap 4 (Wuli): model ----------------
LR_C = 1.0                    # kekuatan regularisasi L2 (bawaan scikit-learn); tetap, tidak dicari
TARGET_SENSITIVITY = 0.90     # threshold dipilih di data LATIH supaya >= 90% TB tertangkap (target triase WHO)

# ---------------- Tahap 5 (Bryan): evaluasi ----------------
N_BOOTSTRAP = 1000            # selang kepercayaan 95% dengan bootstrap
