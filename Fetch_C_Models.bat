@echo off
title AI-101 - install C models
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0prepare_data.ps1" > fetch_c_log.txt 2>&1
type fetch_c_log.txt
timeout /t 8
