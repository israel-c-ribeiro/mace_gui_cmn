@echo off
REM CMN-MACE Studio launcher (Windows). Double-click or run from a terminal.
REM Extra arguments are passed to streamlit, e.g.  run.bat --server.port 8502
setlocal EnableDelayedExpansion
cd /d "%~dp0"
set ENV_NAME=mace

REM ---- Find conda even when it is not on PATH (Miniforge / Anaconda / Miniconda) ----
set "CONDA_BAT="
for %%P in (
  "%CONDA_EXE%"
  "%USERPROFILE%\miniforge3\condabin\conda.bat"
  "%USERPROFILE%\anaconda3\condabin\conda.bat"
  "%USERPROFILE%\miniconda3\condabin\conda.bat"
  "%LOCALAPPDATA%\miniforge3\condabin\conda.bat"
  "%LOCALAPPDATA%\anaconda3\condabin\conda.bat"
  "%LOCALAPPDATA%\miniconda3\condabin\conda.bat"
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

REM ---- Locate the environment's python.exe ----
REM 1) activate and trust CONDA_PREFIX when it really contains a python.exe
set "PY="
call "%CONDA_BAT%" activate %ENV_NAME% >nul 2>nul
if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" set "PY=%CONDA_PREFIX%\python.exe"

REM 2) otherwise look the name up in `conda env list` (handles envs under
REM    %%USERPROFILE%%\.conda\envs, and an empty folder with the same name shadowing them)
if not defined PY (
  for /f "tokens=1,*" %%A in ('call "%CONDA_BAT%" env list 2^>nul') do (
    if /I "%%A"=="%ENV_NAME%" (
      set "CAND=%%B"
      if "!CAND:~0,1!"=="*" set "CAND=!CAND:~1!"
      for /f "tokens=* delims= " %%C in ("!CAND!") do set "CAND=%%C"
      if exist "!CAND!\python.exe" set "PY=!CAND!\python.exe"
    )
  )
)

if not defined PY (
  echo Could not find a python.exe for the conda environment "%ENV_NAME%".
  echo Create it with:
  echo     conda env create -f environment.yml
  echo and make sure no empty folder named "%ENV_NAME%" exists in your conda envs directory.
  pause
  exit /b 1
)

echo Using %PY%
"%PY%" -m streamlit run app.py %*
if errorlevel 1 (
  echo.
  echo Streamlit exited with an error. If a module is missing, run:
  echo     "%PY%" -m pip install -r requirements.txt
  pause
)
