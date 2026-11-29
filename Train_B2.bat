@echo off
title AI-101 - training B2 (about 1.5 h)
cd /d "%~dp0"
if exist "%USERPROFILE%\anaconda3\Scripts\activate.bat" call "%USERPROFILE%\anaconda3\Scripts\activate.bat" "%USERPROFILE%\anaconda3"
echo [run]  B2 started %time%> train_log_B2.txt
pushd B2_Wine_Reviews
jupyter nbconvert --to notebook --execute --inplace B2_notebook.ipynb --ExecutePreprocessor.timeout=-1 >> "..\train_log_B2.txt" 2>&1
popd
if exist "B2_Wine_Reviews\models\B2_bundle.joblib" (echo [ok]   B2 model saved %time%>> train_log_B2.txt) else (echo [FAIL] B2>> train_log_B2.txt)
echo B2 finished - see train_log_B2.txt
pause
