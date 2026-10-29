@echo off
rem Reprend l'entrainement YOLOv8n après une coupure de courant (repart du dernier point de sauvegarde).
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
.venv\Scripts\python tools\train.py --resume >> runs_train.log 2>&1
echo Entrainement termine ou interrompu. Voir runs_train.log et runs\yolov8n_fod\results.csv
pause
