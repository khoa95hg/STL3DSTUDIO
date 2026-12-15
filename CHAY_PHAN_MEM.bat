@echo off
chcp 65001 >nul
cd /d "%~dp0"
py -3 -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo Khong cai duoc thu vien. Hay cai Python 3.11/3.12 va thu lai.
    pause
    exit /b 1
)
py -3 stl_gallery_viewer.py
if errorlevel 1 pause
