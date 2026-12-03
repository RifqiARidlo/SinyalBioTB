@echo off
setlocal EnableExtensions
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
title TBChestXray
cd /d "%~dp0"

rem  Pertama kali: siapkan Python + library (sekali saja).
call "%~dp0siapkan_env.bat"
if errorlevel 1 (
    pause
    exit /b 1
)

:menu
cls
echo ==============================================================
echo   TBChestXray
echo   Deteksi Tuberkulosis pada Citra Rontgen Dada dengan Segmentasi Paru Otsu,
echo   12 Fitur Statistik-Tekstur, dan Logistic Regression
echo   alat belajar, bukan alat diagnosis
echo ==============================================================
echo.
echo   1. TBChestXray demo     : halaman HTML statis, 2 contoh (TB ^& Normal) sudah dihitung,
echo                             6 tahap per orang. Tanpa server, bisa dibagikan.
echo   2. TBChestXray aplikasi : Streamlit interaktif, rontgen APA SAJA diproses langsung,
echo                             ada tab Belajar mendalam. Perlu server lokal (localhost:8501).
echo   3. Jalankan pipeline penuh dengan dataset asli (sekitar 1-3 menit)
echo   4. Uji instalasi dengan data sintetis (sekitar 30 detik)
echo   5. Bungkus folder ini menjadi ZIP untuk dibagikan
echo   6. Buat video + poster: masking M1-M8 (Ridlo) dan simulasi Mia, Afif, Arya, Wuli, Bryan
echo   0. Keluar
echo.
set "PILIH="
set /p "PILIH=Ketik nomor lalu Enter: "
if "%PILIH%"=="1" goto :demo
if "%PILIH%"=="2" goto :aplikasi
if "%PILIH%"=="3" goto :pipeline
if "%PILIH%"=="4" goto :uji
if "%PILIH%"=="5" goto :bungkus
if "%PILIH%"=="6" goto :video
if "%PILIH%"=="0" exit /b 0
goto :menu

:demo
if exist "hasil\demo_paru.html" (
    start "" "hasil\demo_paru.html"
) else if exist "hasil_uji\demo_paru.html" (
    echo Demo data asli belum ada; membuka demo data sintetis.
    start "" "hasil_uji\demo_paru.html"
    pause
) else (
    echo Belum ada demo. Jalankan menu 3 atau 4 dulu.
    pause
)
goto :menu

:aplikasi
if not exist "hasil\4_model\model.pkl" if not exist "hasil_uji\4_model\model.pkl" (
    echo.
    echo Belum ada model. Jalankan menu 3 ^(data asli^) atau menu 4 ^(sintetis^) dulu.
    pause
    goto :menu
)
start "Aplikasi uji - tutup jendela ini untuk berhenti" cmd /c "%~dp0buka_aplikasi.bat"
echo.
echo Aplikasi dibuka di jendela baru dan di browser ^(http://localhost:8501^).
pause
goto :menu

:pipeline
call "%~dp0jalankan_pipeline.bat"
goto :menu

:uji
call "%~dp0uji_sintetis.bat"
goto :menu

:video
echo.
echo Membuat video di hasil\video\ ^(sekitar 20 detik per contoh^)...
".venv\Scripts\python.exe" alat\buat_video_masking.py
echo Membuat video simulasi Mia, Afif, Arya, Wuli, Bryan ^(sekitar 1 menit^)...
".venv\Scripts\python.exe" alat\buat_video_tahap.py
if exist "hasil\video" start "" "hasil\video"
pause
goto :menu

:bungkus
echo.
echo ZIP selalu berisi kode, panduan, dan hasil ^(model + demo^).
set "DS="
set /p "DS=Ikutkan dataset rontgen dan data_uji_holdout juga? Ukuran ZIP jadi sekitar 800 MB. (y/N): "
set "EXTRA="
if /I "%DS%"=="y" set "EXTRA=--dengan-dataset"
".venv\Scripts\python.exe" alat\bungkus.py %EXTRA%
pause
goto :menu
