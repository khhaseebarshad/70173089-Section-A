@echo off
title AI-101 - training models
cd /d "%~dp0"
if exist "%USERPROFILE%\anaconda3\Scripts\activate.bat" call "%USERPROFILE%\anaconda3\Scripts\activate.bat" "%USERPROFILE%\anaconda3"
python -c "import ucimlrepo, lightgbm, openpyxl, xlrd, nbconvert" 2>nul || pip install ucimlrepo lightgbm openpyxl xlrd nbconvert ipykernel
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0prepare_data.ps1"
echo ==== %date% %time% ==== > train_log.txt
for %%T in (A2_Concrete_Strength:A2 A3_Dry_Bean:A3 B1_Fake_Job_Postings:B1 B3_Clothing_Reviews:B3 B2_Wine_Reviews:B2) do call :train %%T
echo.
echo All done. Results are in train_log.txt - refresh the Model Studio page.
echo DONE >> train_log.txt
pause
exit /b

:train
for /f "tokens=1,2 delims=:" %%a in ("%~1") do (set DIR=%%a& set ID=%%b)
if exist "%DIR%\models\%ID%_bundle.joblib" (echo [skip] %ID% model already exists>> train_log.txt & exit /b)
echo Training %ID% ...
echo [run]  %ID% started %time%>> train_log.txt
pushd "%DIR%"
jupyter nbconvert --to notebook --execute --inplace %ID%_notebook.ipynb --ExecutePreprocessor.timeout=7200 >> "..\train_log.txt" 2>&1
popd
if exist "%DIR%\models\%ID%_bundle.joblib" (echo [ok]   %ID% model saved %time%>> train_log.txt) else (echo [FAIL] %ID% - see errors above>> train_log.txt)
exit /b
