@echo off
REM ============================================================
REM  Etape 0 : telecharge le modele d'embedding et le reranker
REM  (reprend automatiquement en cas de coupure). Journal : logs\0_modeles.log
REM ============================================================
chcp 65001 >nul
cd /d "%~dp0.."
if not exist logs mkdir logs
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
echo Telechargement des modeles (peut etre long, ne fermez pas)...
.venv\Scripts\python scripts\download_models.py > logs\0_modeles.log 2>&1
echo MODELES_EXIT=%errorlevel% >> logs\0_modeles.log
type logs\0_modeles.log | findstr /C:"OK" /C:"Tentative" /C:"modeles" /C:"Téléchargement"
echo Termine.
