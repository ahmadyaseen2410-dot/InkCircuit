@echo off
cd /d "%~dp0"
if not exist docker-compose.yml (
  echo Missing original docker-compose.yml. Extract this upgrade into your InkCircuit project.
  exit /b 1
)
docker info >nul 2>&1
if errorlevel 1 (
  echo Docker Engine is unavailable. Start Docker Desktop and retry.
  exit /b 1
)
echo Starting InkCircuit. Open http://localhost:8080 after the server starts.
docker compose -f docker-compose.yml -f docker-compose.web.yml up --build
