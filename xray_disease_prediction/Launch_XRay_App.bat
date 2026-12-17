@echo off
title Chest X-Ray Disease AI & Grad-CAM Web App
echo ============================================================
echo   Launching Chest X-Ray Disease AI & Grad-CAM Web Application
echo ============================================================
cd /d "%~dp0"
start "" "http://localhost:8501"
python -m streamlit run app.py
pause
