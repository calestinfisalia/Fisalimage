@echo off
setlocal

rem Launch the Tauri desktop app from this project using its development environment.
set "PROJECT_ROOT=%~dp0"
set "FISALIA_DATA_DIR=%PROJECT_ROOT%data"
if not exist "%FISALIA_DATA_DIR%\" if exist "%PROJECT_ROOT%portable-data\" set "FISALIA_DATA_DIR=%PROJECT_ROOT%portable-data"
set "FISALIA_APP_DATA_DIR=%FISALIA_DATA_DIR%\app-data"
set "FISALIA_CONSOLE_LOGS=1"
set "FISALIA_USE_MANAGED_RUNTIME=1"

pushd "%PROJECT_ROOT%"
if errorlevel 1 (
    echo [ERROR] Could not open the project directory:
    echo         %PROJECT_ROOT%
    pause
    exit /b 1
)

where npm >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Node.js and npm are required and must be on PATH.
    echo         Install Node.js 20.19 or newer, then run this file again.
    popd
    pause
    exit /b 1
)

where cargo >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Rust stable and Cargo are required and must be on PATH.
    echo         Install Rust with rustup, then run this file again.
    popd
    pause
    exit /b 1
)

if not exist "node_modules\" (
    echo Installing frontend dependencies from package-lock.json...
    call npm ci
    if errorlevel 1 (
        echo [ERROR] Could not install frontend dependencies.
        popd
        pause
        exit /b 1
    )
)

echo Starting Fisalimage in development mode...
echo Application data: %FISALIA_DATA_DIR%
echo Managed Python runtime will be installed here if needed: %FISALIA_DATA_DIR%\runtime
echo Backend startup and generation progress will be shown below.
echo Full backend log: %FISALIA_APP_DATA_DIR%\logs\backend.log
echo Close this window to stop the development launcher.
echo.

call npm run tauri dev
set "APP_EXIT_CODE=%ERRORLEVEL%"
popd

if not "%APP_EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] The app exited with code %APP_EXIT_CODE%.
    pause
)

exit /b %APP_EXIT_CODE%
