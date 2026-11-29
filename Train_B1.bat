@echo off
title AI-101 - training B1
cd /d "%~dp0"
if exist "%USERPROFILE%\anaconda3\Scripts\activate.bat" call "%USERPROFILE%\anaconda3\Scripts\activate.bat" "%USERPROFILE%\anaconda3"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0prepare_data.ps1"
echo [run]  B1 started %time%> train_log_B1.txt
pushd B1_Fake_Job_Postings
jupyter nbconvert --to notebook --execute --inplace B1_notebook.ipynb --ExecutePreprocessor.timeout=7200 >> "..\train_log_B1.txt" 2>&1
popd
if exist "B1_Fake_Job_Postings\models\B1_bundle.joblib" (echo [ok]   B1 model saved %time%>> train_log_B1.txt) else (echo [FAIL] B1>> train_log_B1.txt)
echo B1 finished - see train_log_B1.txt
pause
