@echo off
setlocal
rem Adds Python.h and pythonXY.lib to python_embeded so triton can compile
rem (fixes "include file 'Python.h' not found" / "[sol_attn] kernel failed").
rem Run it with ComfyUI closed, from ComfyUI_windows_portable or from custom_nodes\NoiraDEVILNodes\tools.
cd /d "%~dp0"
if not exist "python_embeded\python.exe" if exist "..\..\..\..\python_embeded\python.exe" cd /d "%~dp0..\..\..\.."
echo.
echo === NoiraDEVIL: Python.h / libs for triton ===
echo Folder: %CD%
echo.

if not exist "python_embeded\python.exe" goto :nopy

set "PYV="
for /f "usebackq delims=" %%v in (`python_embeded\python.exe -s -c "import sys; print(str(sys.version_info[0]) + '.' + str(sys.version_info[1]))"`) do set "PYV=%%v"
echo Python version: %PYV%

set "ZIPV="
if "%PYV%"=="3.10" set "ZIPV=3.10.11"
if "%PYV%"=="3.11" set "ZIPV=3.11.9"
if "%PYV%"=="3.12" set "ZIPV=3.12.7"
if "%PYV%"=="3.13" set "ZIPV=3.13.2"
if not defined ZIPV goto :nozip

set "ZIP=%TEMP%\python_%ZIPV%_include_libs.zip"
echo Downloading python_%ZIPV%_include_libs.zip ...
curl.exe -L --fail -o "%ZIP%" "https://github.com/woct0rdho/triton-windows/releases/download/v3.0.0-windows.post1/python_%ZIPV%_include_libs.zip"
if errorlevel 1 goto :nodl

echo Extracting into python_embeded ...
tar -xf "%ZIP%" -C python_embeded
if errorlevel 1 goto :notar
del "%ZIP%" >nul 2>nul

if not exist "python_embeded\include\Python.h" goto :notar
echo.
echo DONE. Python.h and libs are in python_embeded. Start ComfyUI again.
goto :end

:nopy
echo ERROR: python_embeded not found. Put this file in ComfyUI_windows_portable
echo or run it from custom_nodes\NoiraDEVILNodes\tools of a portable install.
goto :end

:nozip
echo ERROR: no include/libs package for Python "%PYV%" (needs 3.10 - 3.13).
goto :end

:nodl
echo ERROR: download failed. Check the connection and run it again.
goto :end

:notar
echo ERROR: extracting failed.
goto :end

:end
echo.
pause
endlocal
