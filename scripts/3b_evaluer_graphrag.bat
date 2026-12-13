@echo off
REM ============================================================
REM  Etape 3 : evaluation Ragas des 3 approches (5 questions)
REM  Pipeline : modele de .env.txt (gpt-oss-20b) ; juge : qwen3 (autre quota)
REM  Journal : logs\3_eval.log   Resultats : eval\results\
REM ============================================================
chcp 65001 >nul
cd /d "%~dp0.."
if not exist logs mkdir logs
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set RAGAS_DO_NOT_TRACK=true
set LLM_REASONING_EFFORT=low
set RAGAS_JUDGE_MODEL=qwen/qwen3.8-27b
echo Evaluation Ragas en cours - GraphRAG seulement, 10 a 15 minutes...
.venv\Scripts\python -m unidoc eval --subset --modes graphrag > logs\3b_eval_graphrag.log 2>&1
echo EVAL_EXIT=%errorlevel% >> logs\3b_eval_graphrag.log
echo Termine. Resultats dans eval\results\
