@echo off
chcp 65001 >nul
cd /d "%~dp0"
py -3 -m pip install -r requirements.txt pyinstaller
if errorlevel 1 (
    echo Khong cai duoc cac thu vien can thiet.
    pause
    exit /b 1
)
py -3 -m PyInstaller --noconfirm --clean --windowed --name "STL 3D STUDIO" --icon "app_icon.ico" --collect-all stl stl_gallery_viewer.py
if errorlevel 1 (
    echo Dong goi that bai.
    pause
    exit /b 1
)
echo.
echo Hoan tat. File EXE nam trong thu muc dist\STL 3D STUDIO\
pause
