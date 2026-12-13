@echo off
setlocal
cd /d "%~dp0.."
title UniDoc - publication sur GitHub
set REPO=https://github.com/Yasserort/unidoc.git

where git >nul 2>nul
if errorlevel 1 goto nogit

if not exist ".git" git init -q
git config user.name >nul 2>nul || git config user.name "Yasserort"
git config user.email >nul 2>nul || git config user.email "Yasserort@users.noreply.github.com"

git add -A

echo.
echo [1/3] Verification de securite...
for /f %%f in ('git ls-files --cached -- .env .env.txt') do goto leak
git grep -q --cached -I -E "gsk_[A-Za-z0-9]{20,}"
if not errorlevel 1 goto leak
echo       OK : aucune cle API dans les fichiers envoyes.

echo.
echo [2/3] Commit...
git commit -q -m "UniDoc : RAG naif, RAG avance et GraphRAG (Groupe 8, TALN)" || echo       (rien de nouveau a committer)
git branch -M main

echo.
echo [3/3] Envoi vers %REPO%
echo       Si une fenetre de connexion GitHub s'ouvre, connectez-vous.
git remote remove origin >nul 2>nul
git remote add origin %REPO%
git push -u origin main
if errorlevel 1 goto pushfail

echo.
echo ===== Termine : https://github.com/Yasserort/unidoc =====
pause
exit /b 0

:nogit
echo Git n'est pas installe. Installez-le depuis https://git-scm.com/download/win
echo puis relancez ce fichier.
pause
exit /b 1

:leak
echo.
echo !!! ARRET : une cle API ou un fichier .env allait etre envoye.
echo !!! Rien n'a ete publie. Prevenez Claude.
git reset -q
pause
exit /b 1

:pushfail
echo.
echo L'envoi a echoue. Copiez le message ci-dessus et envoyez-le a Claude.
pause
exit /b 1
