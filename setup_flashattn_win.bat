@echo off
title VoxCPM Windows Setup (Flash Attention Enabled)
color 0A

echo ========================================================
echo    VoxCPM Automated Setup (Python 3.12 + Torch 2.9)
echo ========================================================
echo.
echo This script will create a new Conda environment named 'voxcpm'
echo and install all necessary dependencies for high-speed inference.
echo.
pause

echo.
echo [1/5] Creating a new Python 3.12 Conda environment...
call conda create -n voxcpm python=3.12 -y

echo.
echo [2/5] Activating the 'voxcpm' environment...
call conda activate voxcpm

echo.
echo [3/5] Installing PyTorch 2.9.0 (CUDA 12.8)...
call pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 --index-url https://download.pytorch.org/whl/cu128

echo.
echo [4/5] Installing pre-compiled Flash Attention 2...
:: Note: %%2B is required in batch scripts to escape the % symbol in the URL.
call pip install https://huggingface.co/Wildminder/AI-windows-whl/resolve/main/flash_attn-2.8.3%%2Bcu128torch2.9.0cxx11abiTRUE-cp312-cp312-win_amd64.whl

echo.
echo [5/5] Installing VoxCPM and additional dependencies...
call pip install voxcpm soundfile
:: Uncomment the line below if you have a requirements.txt file in your repo
:: call pip install -r requirements.txt

echo.
echo ========================================================
echo Setup Complete! 
echo Your GPU-accelerated environment is ready to use.
echo.
echo To run your project manually later, always remember to:
echo 1. Open your terminal
echo 2. Run: conda activate voxcpm
echo ========================================================
pause