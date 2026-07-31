@echo off
title InterviewPrep AI - RAG Launcher
echo ===================================================
echo   InterviewPrep AI - RAG Dashboard Launcher
echo ===================================================
echo.
echo [1/2] Starting local web app server...
echo.
echo [2/2] Opening application in default browser...
start "" "http://127.0.0.1:5000"
echo.
echo Server is running. Close this window to stop the server.
echo.
python app.py
pause
