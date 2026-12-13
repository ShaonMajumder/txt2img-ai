@echo off
setlocal EnableDelayedExpansion

title txt2img-ai Chat Studio Launcher
set "COMFY_DIR=E:\localAI\ComfyUI"
set "CHAT_DIR=E:\localAI\agents\txt2img-ai\chat_ui_txt2ing"
set "COMFY_HOST=127.0.0.1:8188"
set "CHAT_PORT=8083"

echo ========================================================
echo   txt2img-ai - Local Diffusion Chat Launcher (GPU)
echo ========================================================

:: 1. Check if ComfyUI is already listening on port 8188
netstat -ano | findstr ":8188 " | findstr "LISTENING" >nul
if errorlevel 1 (
    echo [1/3] Starting ComfyUI GPU server with latent2rgb previews...
    start "ComfyUI GPU Server" cmd /k "cd /d "%COMFY_DIR%" && call .venv\Scripts\activate.bat && python main.py --listen 0.0.0.0 --port 8188 --preview-method latent2rgb --enable-manager"
) else (
    echo [1/3] ComfyUI is already running on port 8188.
)

:: 2. Wait for ComfyUI HTTP API to respond
echo [2/3] Waiting for ComfyUI API (%COMFY_HOST%)...
:WAIT_COMFY
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -Uri 'http://%COMFY_HOST%/system_stats' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }"
if errorlevel 1 (
    timeout /t 2 /nobreak >nul
    goto WAIT_COMFY
)
echo       ComfyUI is online!

:: 3. Launch FastAPI Chat UI on port 8083
echo [3/3] Starting FastAPI Chat UI at http://127.0.0.1:%CHAT_PORT% ...
cd /d "%CHAT_DIR%"
call .venv\Scripts\activate.bat

:: Open browser automatically after 2 seconds
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:%CHAT_PORT%"

uvicorn app:app --host 0.0.0.0 --port %CHAT_PORT%
pause