@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo === LacevApp - Build Windows (64-bit) ===

if not exist ".venv_win\Scripts\python.exe" (
    echo Criando ambiente virtual .venv_win...
    python -m venv .venv_win
    if errorlevel 1 (
        echo Erro: Python 3 nao encontrado no PATH.
        pause
        exit /b 1
    )
)

call .venv_win\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt pyinstaller

where nvidia-smi >nul 2>nul
if %errorlevel%==0 (
    echo GPU NVIDIA detectada. Instalando suporte CUDA via CuPy...
    python -m pip install cupy-cuda12x nvidia-cuda-runtime-cu12 nvidia-cuda-nvrtc-cu12 nvidia-cufft-cu12 nvidia-cublas-cu12 nvidia-curand-cu12
) else (
    echo Nenhuma GPU NVIDIA detectada. Compilando em modo CPU Multi-Core (Numba JIT).
)

python build_exe.py
if errorlevel 1 (
    echo Falha na compilacao.
    pause
    exit /b 1
)

echo.
echo Build Windows concluido em: %cd%\dist\LacevApp\LacevApp.exe
pause
