@rem Starts ComfyUI portable with the launch flags NoiraDEVILNodes was tested with.
@echo off
setlocal
title ComfyUI (NoiraDEVILNodes)
cd /d "%~dp0"
if exist "python_embeded\python.exe" goto :root
if exist "..\..\..\python_embeded\python.exe" cd /d "%~dp0..\..\.."
if exist "python_embeded\python.exe" goto :root
echo ERROR: put this file in your ComfyUI_windows_portable folder
echo (the folder that has python_embeded and ComfyUI in it) and run it again.
goto :end
:root
cd ComfyUI
"..\python_embeded\python.exe" -s main.py --windows-standalone-build --enable-manager --reserve-vram 0 --fast-disk --async-offload 2 --disable-comfy-compiler --disable-cuda-graphs
:end
echo.
pause
