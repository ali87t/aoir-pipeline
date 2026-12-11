@echo off
rem -------------------------------------------------------------------------
rem  AO-IR pipeline - double-click to open the Home window.
rem  Uses the conda environment AOIR_ENV if set, otherwise the first of
rem  "aoir" (environment.yml) and "ifc" that can be activated. To force one:
rem      set AOIR_ENV=myenv   (before calling run.bat)
rem -------------------------------------------------------------------------
setlocal
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONDONTWRITEBYTECODE=1

rem --- find conda's activate.bat -------------------------------------------
set "ACT="
if defined CONDA_EXE for %%D in ("%CONDA_EXE%") do if exist "%%~dpDactivate.bat" set "ACT=%%~dpDactivate.bat"
for %%P in ("C:\ProgramData\anaconda3" "C:\ProgramData\miniconda3" "%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3") do (
    if not defined ACT if exist "%%~P\Scripts\activate.bat" set "ACT=%%~P\Scripts\activate.bat"
)

rem --- environment: AOIR_ENV, else aoir, else ifc (by name or per-user folder) --
if not defined ACT (
    echo [aoir] conda not found - using the python on PATH
    goto :run
)
set "CANDIDATES=%AOIR_ENV%"
if "%CANDIDATES%"=="" set "CANDIDATES=aoir ifc"
for %%E in (%CANDIDATES%) do (
    set "ENVARG=%%E"
    if exist "%USERPROFILE%\.conda\envs\%%E\python.exe" set "ENVARG=%USERPROFILE%\.conda\envs\%%E"
    call :try_env
    if not errorlevel 1 goto :run
)
echo [aoir] could not activate conda env "%CANDIDATES%" - see README "Install"
pause
exit /b 1

:try_env
call "%ACT%" "%ENVARG%" >nul 2>&1
exit /b %errorlevel%

:run

python -m aoir
if errorlevel 1 (
    echo.
    echo [aoir] exited with an error - see the messages above
    pause
)
