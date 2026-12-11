@echo off
chcp 65001 >nul
cd /d "%~dp0"
".venv\Scripts\python.exe" -c "import cv2, numpy, PIL" >nul 2>&1
if errorlevel 1 (
    echo Первый запуск: ставлю библиотеки, это займёт минуту...
    if exist ".venv" rmdir /s /q ".venv"
    call :make_venv
    if not exist ".venv\Scripts\python.exe" (
        echo Python не найден — ставлю Python 3.13 через winget, это займёт пару минут...
        winget install -e --id Python.Python.3.13 --scope user --silent --accept-package-agreements --accept-source-agreements
        call :make_venv
    )
    if not exist ".venv\Scripts\python.exe" (
        echo Не удалось поставить Python. Установите Python 3.10+ с python.org
        echo ^(при установке отметьте «Add python.exe to PATH»^) и запустите run.bat снова.
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
)
".venv\Scripts\python.exe" -c "import pymupdf" >nul 2>&1
if errorlevel 1 (
    echo Ставлю библиотеку для PDF, это займёт минуту...
    ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
)
start "" ".venv\Scripts\pythonw.exe" app.py
exit /b 0

:make_venv
py -3.13 -m venv .venv 2>nul || py -3 -m venv .venv 2>nul || python -m venv .venv 2>nul
if not exist ".venv\Scripts\python.exe" if exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" -m venv .venv
exit /b 0
