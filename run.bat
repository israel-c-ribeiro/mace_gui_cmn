@echo off
REM CMN-MACE Studio launcher (Windows). Double-click or run from a terminal.
setlocal
cd /d "%~dp0"
set ENV_NAME=mace

REM Find conda even when it is not on PATH (Miniforge / Anaconda default locations)
set "CONDA_BAT="
for %%P in (
  "%CONDA_EXE%"
  "%USERPROFILE%\miniforge3\condabin\conda.bat"
  "%USERPROFILE%\anaconda3\condabin\conda.bat"
  "%USERPROFILE%\miniconda3\condabin\conda.bat"
  "%LOCALAPPDATA%\miniforge3\condabin\conda.bat"
  "C:\ProgramData\miniforge3\condabin\conda.bat"
  "C:\ProgramData\anaconda3\condabin\conda.bat"
  "C:\ProgramData\miniconda3\condabin\conda.bat"
) do (
  if not defined CONDA_BAT if exist "%%~P" set "CONDA_BAT=%%~P"
)
if defined CONDA_BAT (
  for %%F in ("%CONDA_BAT%") do if /I "%%~xF"==".exe" set "CONDA_BAT=%%~dpF..\condabin\conda.bat"
)
if not defined CONDA_BAT (
  where conda >nul 2>nul && set "CONDA_BAT=conda"
)
if not defined CONDA_BAT (
  echo conda was not found. Install Miniforge: https://conda-forge.org/download/
  pause
  exit /b 1
)

call "%CONDA_BAT%" activate %ENV_NAME%
if errorlevel 1 (
  echo Could not activate the conda environment "%ENV_NAME%". Create it with:
  echo     conda env create -f environment.yml
  pause
  exit /b 1
)

python -m streamlit run app.py %*
