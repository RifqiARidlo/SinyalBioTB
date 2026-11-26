@echo off
setlocal EnableExtensions
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
title Pipeline deteksi TB

rem ======================= UBAH BAGIAN INI =======================
rem  Folder dataset Kaggle (berisi folder Normal dan Tuberculosis)
set "DATASET_DIR=%~dp0TB_Chest_Radiography_Database"
rem  Folder hasil
set "OUT_DIR=%~dp0hasil"
rem  Jumlah proses paralel; 0 = jumlah CPU - 1
set "WORKERS=0"
rem ===============================================================

cd /d "%~dp0"
call "%~dp0siapkan_env.bat"
if errorlevel 1 goto :gagal

if exist "%DATASET_DIR%\" goto :dataset_ok
echo.
echo Folder dataset tidak ditemukan: %DATASET_DIR%
echo Unduh "Tuberculosis (TB) Chest X-ray Database" dari Kaggle dan ekstrak.
set /p "DATASET_DIR=Tempel path foldernya (berisi folder Normal dan Tuberculosis): "
set "DATASET_DIR=%DATASET_DIR:"=%"
if not exist "%DATASET_DIR%\" (
    echo [GAGAL] Folder tetap tidak ditemukan: %DATASET_DIR%
    goto :gagal
)
:dataset_ok

echo.
echo Dataset : %DATASET_DIR%
echo Hasil   : %OUT_DIR%
echo.
".venv\Scripts\python.exe" run_pipeline.py --dataset "%DATASET_DIR%" --out "%OUT_DIR%" --workers %WORKERS%
if errorlevel 1 goto :gagal

if exist "%OUT_DIR%\demo_paru.html" start "" "%OUT_DIR%\demo_paru.html"
echo.
echo SELESAI. Demo: %OUT_DIR%\demo_paru.html
echo Citra uji disalin ke data_uji_holdout untuk dicoba di aplikasi (menu 2).
pause
exit /b 0

:gagal
echo.
echo [GAGAL] Baca pesan di atas. Log lengkap: %OUT_DIR%\log_pipeline.txt
pause
exit /b 1
