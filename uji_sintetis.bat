@echo off
setlocal EnableExtensions
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
title Uji cepat pipeline (data sintetis)

rem  Membuat 160 rontgen SINTETIS (bukan data medis) lalu menjalankan semua
rem  tahap. Tujuannya hanya memastikan instalasi dan program berjalan
rem  (sekitar 30 detik) sebelum memproses 4.200 citra asli.

cd /d "%~dp0"
call "%~dp0siapkan_env.bat"
if errorlevel 1 goto :gagal

if not exist "data_uji\TB_Chest_Radiography_Database" (
    ".venv\Scripts\python.exe" alat\buat_dataset_sintetis.py --out data_uji --tb 40 --normal 120
    if errorlevel 1 goto :gagal
)
".venv\Scripts\python.exe" run_pipeline.py --dataset "data_uji" --out "hasil_uji" --holdout tidak
if errorlevel 1 goto :gagal

start "" "hasil_uji\demo_paru.html"
echo.
echo UJI BERHASIL. Angka di hasil_uji tidak bermakna medis.
pause
exit /b 0

:gagal
echo.
echo [GAGAL] Baca pesan di atas.
pause
exit /b 1
