@echo off
cd /d "%~dp0"
caddy.exe run --config Caddyfile > caddy.log 2>&1
