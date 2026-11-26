@echo off
rem ====================================================================
rem  Menyiapkan lingkungan Python (.venv) dan semua library, termasuk
rem  Streamlit untuk aplikasi. Dipanggil otomatis oleh MULAI.bat dan .bat
rem  lain; tidak perlu dijalankan sendiri. Instal hanya sekali; hapus
rem  folder .venv untuk instal ulang.
rem ====================================================================
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" if exist ".venv\terpasang_v2.ok" exit /b 0

set "PYCMD="
where py >nul 2>nul
if not errorlevel 1 set "PYCMD=py -3"
if defined PYCMD goto :cek_versi
where python >nul 2>nul
if not errorlevel 1 set "PYCMD=python"
if defined PYCMD goto :cek_versi
echo.
echo [PERLU PYTHON] Python belum terpasang di laptop ini.
echo   1. Halaman unduhan python.org akan terbuka.
echo   2. Unduh Python 3.11 atau lebih baru, jalankan installernya.
echo   3. WAJIB centang "Add python.exe to PATH" di layar pertama installer.
echo   4. Setelah selesai, tutup jendela ini lalu klik dua kali MULAI.bat lagi.
start "" "https://www.python.org/downloads/windows/"
exit /b 1

:cek_versi
%PYCMD% -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3,10) else 1)"
if errorlevel 1 (
    echo [GAGAL] Butuh Python 3.10 atau lebih baru ^(disarankan 3.11^). Versi yang terdeteksi:
    %PYCMD% --version
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Membuat lingkungan virtual .venv ...
    %PYCMD% -m venv .venv
    if errorlevel 1 (
        echo [GAGAL] Tidak bisa membuat .venv
        exit /b 1
    )
)

echo.
echo Menginstal library ^(sekali saja, perlu internet, sekitar 3-5 menit^) ...
".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
".venv\Scripts\python.exe" -m pip install -r requirements-lock.txt
if errorlevel 1 (
    echo.
    echo Versi terkunci tidak cocok dengan Python ini; memakai versi terbaru yang kompatibel ...
    echo CATATAN: model bawaan di folder hasil mungkin tidak terbaca. Bila aplikasi error,
    echo          jalankan ulang pipeline ^(menu 3 di MULAI.bat^).
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [GAGAL] Instalasi library gagal. Periksa koneksi internet lalu jalankan ulang.
        exit /b 1
    )
)
echo ok> ".venv\terpasang_v2.ok"
exit /b 0
