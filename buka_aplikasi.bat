@echo off
setlocal EnableExtensions
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
title Aplikasi uji deteksi TB

rem ====================================================================
rem  Membuka aplikasi di browser: drag-and-drop satu rontgen (misalnya dari
rem  folder data_uji_holdout), lihat setiap tahap sampai keputusan model.
rem  Butuh hasil pipeline: hasil\4_model\model.pkl (atau hasil_uji\...).
rem  Tutup jendela ini untuk menghentikan aplikasi.
rem ====================================================================

cd /d "%~dp0"
call "%~dp0siapkan_env.bat"
if errorlevel 1 goto :gagal

echo.
echo Aplikasi berjalan di http://localhost:8501
echo Browser terbuka otomatis. Tutup jendela ini untuk berhenti.
echo.
start "" cmd /c "timeout /t 4 >nul & start http://localhost:8501"
".venv\Scripts\python.exe" -m streamlit run app_uji.py
if errorlevel 1 goto :gagal
exit /b 0

:gagal
echo.
echo [GAGAL] Baca pesan di atas.
pause
exit /b 1
