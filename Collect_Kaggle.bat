@echo off
title AI-101 - collect Kaggle outputs
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0collect_kaggle.ps1"
timeout /t 5
