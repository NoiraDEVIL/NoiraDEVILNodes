@rem NoiraDEVILNodes installer for ComfyUI portable: installs everything that is missing, then checks it.
@echo off
setlocal
title NoiraDEVILNodes installer
cd /d "%~dp0"
if exist "python_embeded\python.exe" goto :root
if exist "..\..\..\python_embeded\python.exe" cd /d "%~dp0..\..\.."
if exist "python_embeded\python.exe" goto :root
echo ERROR: put this file in your ComfyUI_windows_portable folder
echo (the folder that has python_embeded and ComfyUI in it) and run it again.
goto :end
:root
set "PY=%CD%\python_embeded\python.exe"
set "NODE=%CD%\ComfyUI\custom_nodes\NoiraDEVILNodes"
if exist "%NODE%\tools\noiradevil_setup.py" goto :update
echo Downloading NoiraDEVILNodes ...
where git >nul 2>nul
if errorlevel 1 goto :zip
git clone -q https://github.com/NoiraDEVIL/NoiraDEVILNodes.git "%NODE%"
if errorlevel 1 goto :fail
goto :run
:zip
curl.exe -L --fail -s -o "%TEMP%\noiradevilnodes.zip" https://github.com/NoiraDEVIL/NoiraDEVILNodes/archive/refs/heads/main.zip
if errorlevel 1 goto :fail
tar -xf "%TEMP%\noiradevilnodes.zip" -C "ComfyUI\custom_nodes"
if errorlevel 1 goto :fail
del "%TEMP%\noiradevilnodes.zip" >nul 2>nul
ren "ComfyUI\custom_nodes\NoiraDEVILNodes-main" NoiraDEVILNodes
if errorlevel 1 goto :fail
goto :run
:update
if not exist "%NODE%\.git" goto :run
where git >nul 2>nul
if errorlevel 1 goto :run
echo Updating NoiraDEVILNodes ...
git -C "%NODE%" pull -q --ff-only
if errorlevel 1 echo (NoiraDEVILNodes has local changes, it was not updated)
:run
"%PY%" -s "%NODE%\tools\noiradevil_setup.py" --install
goto :end
:fail
echo ERROR: could not download NoiraDEVILNodes. Check the internet connection and run it again.
:end
echo.
pause
