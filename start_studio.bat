@echo off
chcp 65001 >nul
echo Запуск локального сервиса «Студия ИИ-конвейера: Тренажёр за 15 минут»...
echo Откройте в браузере: http://127.0.0.1:8765
start "" "http://127.0.0.1:8765"
python "%~dp0studio_server.py"
pause
