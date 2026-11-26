@echo off
title Leitor de PIX com IA
cd /d "%~dp0"

rem --- acha o Python (python ou py) ---
set "PY=python"
where python >nul 2>nul
if errorlevel 1 set "PY=py"
where %PY% >nul 2>nul
if errorlevel 1 (
    echo Python nao encontrado. Instale o Python e tente de novo.
    pause
    exit /b 1
)

rem --- chave do DeepSeek: pergunta so na primeira vez e grava no usuario do Windows ---
if not defined DEEPSEEK_API_KEY (
    echo A chave do DeepSeek ainda nao esta gravada neste computador.
    set /p "DEEPSEEK_API_KEY=Cole a chave do DeepSeek e tecle ENTER: "
)
if not defined DEEPSEEK_API_KEY (
    echo Nenhuma chave informada. O app abre, mas a leitura vai falhar.
) else (
    setx DEEPSEEK_API_KEY "%DEEPSEEK_API_KEY%" >nul
)

echo.
echo Abrindo o app no navegador... (para encerrar, feche esta janela)
echo.
%PY% -m streamlit run app.py --browser.gatherUsageStats false
if errorlevel 1 (
    echo.
    echo O app nao abriu. Se faltar pacote, rode: %PY% -m pip install -r requirements.txt
    pause
)
