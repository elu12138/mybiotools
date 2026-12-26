@echo off
chcp 65001 >nul
echo ==========================================
echo 正在启动工具箱...
echo ==========================================

:: 1. 激活环境 (确保环境名是 DLKcat)
call conda activate DLKcat

:: 2. 运行 Streamlit
streamlit run home.py

:: 3. 防止报错后直接闪退
pause