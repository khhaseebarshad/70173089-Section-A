@echo off
title AI-101 Model Studio
cd /d "%~dp0"
rem Use Anaconda if present, otherwise the project venv, otherwise system Python
if exist "%USERPROFILE%\anaconda3\Scripts\activate.bat" (
  call "%USERPROFILE%\anaconda3\Scripts\activate.bat" "%USERPROFILE%\anaconda3"
) else if exist "venv\Scripts\activate.bat" (
  call "venv\Scripts\activate.bat"
)
python -c "import streamlit" 2>nul || pip install streamlit
python -c "import seaborn, sklearn, nbconvert" 2>nul || pip install seaborn scikit-learn nbconvert ipykernel
if not exist "A1_Breast_Cancer\models\A1_bundle.joblib" (
  echo Training the A1 model so the app has one working page - about 1 minute...
  pushd A1_Breast_Cancer
  jupyter nbconvert --to notebook --execute --inplace A1_notebook.ipynb --ExecutePreprocessor.timeout=1200
  popd
)
echo.
echo Starting AI-101 Model Studio at http://localhost:8501  (close this window to stop it)
streamlit run app\app.py --server.headless true
pause
