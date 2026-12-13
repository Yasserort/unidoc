@echo off
REM ============================================================
REM  Etape 1 : installation de l'environnement Python + tests
REM  Utilise Python 3.13 (3.14 est trop recent pour PyStemmer).
REM  Journal : logs\1_installer.log
REM ============================================================
chcp 65001 >nul
cd /d "%~dp0.."
if not exist logs mkdir logs
set LOG=logs\1_installer.log
echo === Debut %date% %time% === > %LOG%

set PY=
py -3.13 --version >nul 2>&1 && set PY=py -3.13
if "%PY%"=="" ( py -3.12 --version >nul 2>&1 && set PY=py -3.12 )
if "%PY%"=="" ( py -3.11 --version >nul 2>&1 && set PY=py -3.11 )
if "%PY%"=="" (
  echo ERREUR : installez Python 3.11, 3.12 ou 3.13. >> %LOG%
  echo Python 3.11 a 3.13 introuvable.
  pause
  exit /b 1
)
echo Python choisi : %PY% >> %LOG%

REM Recree l'environnement s'il a ete cree avec une autre version de Python
if exist .venv (
  .venv\Scripts\python -c "import sys; sys.exit(0 if sys.version_info[:2] in [(3,11),(3,12),(3,13)] else 1)" >nul 2>&1 || rmdir /s /q .venv
)
echo Creation de l'environnement virtuel...
if not exist .venv ( %PY% -m venv .venv >> %LOG% 2>&1 )
.venv\Scripts\python --version >> %LOG% 2>&1
echo Installation des dependances (quelques minutes)...
.venv\Scripts\python -m pip install --upgrade pip >> %LOG% 2>&1
.venv\Scripts\python -m pip install -r requirements.txt >> %LOG% 2>&1
echo PIP_EXIT=%errorlevel% >> %LOG%

echo Tests avec modeles simules...
.venv\Scripts\python -m pytest tests -q -p no:warnings >> %LOG% 2>&1
echo PYTEST_EXIT=%errorlevel% >> %LOG%
echo === Fin %date% %time% === >> %LOG%
echo.
echo Termine. Journal : %LOG%
