@echo off
REM Adjust these three paths for your machine.
set SHARP_MODEL=C:\models\sharp-fp16.xml
set SHARP_DEVICE=GPU
set SHARP_PORT=8787
set SHARP_CACHE=C:\tracear-demo\cache
cd /d "%~dp0..\..\service"
python serve.py > "%~dp0service.log" 2>&1
