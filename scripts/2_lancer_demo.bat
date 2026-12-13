@echo off
REM ============================================================
REM  Etape 2 : indexation + graphe GraphRAG (si besoin) + interface
REM  Les etapes deja faites sont sautees. Journal : logs\2_demo.log
REM ============================================================
chcp 65001 >nul
cd /d "%~dp0.."
if not exist logs mkdir logs
set LOG=logs\2_demo.log
set PY=.venv\Scripts\python
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
echo === Debut %date% %time% === > %LOG%
if not exist .env if not exist .env.txt (
  echo Fichier .env absent : copiez .env.example en .env et mettez votre cle API.
  pause
  exit /b 1
)
if not exist storage\models_ok (
  echo Modeles pas encore telecharges : lancez d'abord 0_telecharger_modeles.bat
  pause
  exit /b 1
)
REM Modeles deja telecharges : on travaille hors ligne (plus de coupure possible)
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
if exist storage\index_stats.json (
  echo [1/3] Index deja construit, etape sautee.
) else (
  echo [1/3] Indexation des PDF...
  %PY% -m unidoc ingest >> %LOG% 2>&1
  echo INGEST_EXIT=%errorlevel% >> %LOG%
)
if exist storage\graphrag\stats.json (
  echo [2/3] Graphe GraphRAG deja construit, etape sautee.
) else (
  echo [2/3] Construction du graphe GraphRAG - appels au LLM, quelques minutes...
  %PY% -m unidoc graph >> %LOG% 2>&1
  echo GRAPH_EXIT=%errorlevel% >> %LOG%
)
echo [3/3] Lancement de l'interface : http://localhost:8501
%PY% -m streamlit run app.py >> %LOG% 2>&1
