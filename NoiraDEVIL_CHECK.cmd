@rem NoiraDEVILNodes check for ComfyUI portable: changes nothing, lists what is missing.
@echo off
setlocal
title NoiraDEVILNodes check
cd /d "%~dp0"
if exist "python_embeded\python.exe" goto :root
if exist "..\..\..\python_embeded\python.exe" cd /d "%~dp0..\..\.."
if exist "python_embeded\python.exe" goto :root
echo ERROR: put this file in your ComfyUI_windows_portable folder
echo (the folder that has python_embeded and ComfyUI in it) and run it again.
goto :end
:root
set "NODE=%CD%\ComfyUI\custom_nodes\NoiraDEVILNodes"
if exist "%NODE%\tools\noiradevil_setup.py" goto :run
echo NoiraDEVILNodes is not installed: run NoiraDEVIL_INSTALL.cmd first.
goto :end
:run
"%CD%\python_embeded\python.exe" -s "%NODE%\tools\noiradevil_setup.py"
:end
echo.
pause
