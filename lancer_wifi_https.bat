@echo off
rem PisteVision : station en https sur le Wi-Fi local, sans tunnel (double-cliquer)
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0lancer_wifi_https.ps1"
pause
