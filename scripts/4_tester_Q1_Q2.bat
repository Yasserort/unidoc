@echo off
REM  Test en ligne de commande des 3 approches sur Q1 et Q2. Journal : logs\4_test.log
chcp 65001 >nul
cd /d "%~dp0.."
if not exist logs mkdir logs
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
echo Test Q1 et Q2 (quelques minutes)...
.venv\Scripts\python -m unidoc ask "Quelle est la condition de rachat d'un module ?" --mode all > logs\4_test.log 2>&1
.venv\Scripts\python -m unidoc ask "Quels sont les grands thèmes abordés dans ce corpus ?" --mode all >> logs\4_test.log 2>&1
echo TEST_EXIT=%errorlevel% >> logs\4_test.log
echo Termine. Resultats dans logs\4_test.log
pause
