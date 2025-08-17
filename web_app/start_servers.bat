@echo off
echo Starting Credit Risk Assessment System...
echo.

REM Start FastAPI backend in a new window
start "FastAPI Backend" cmd /k "uvicorn main:app --host 0.0.0.0 --port 8002 --reload"

REM Wait 5 seconds for backend to start
timeout /t 5 /nobreak >nul

REM Start Streamlit frontend in a new window
start "Streamlit Frontend" cmd /k "streamlit run app.py --server.port 8501 --server.address 0.0.0.0"

echo.
echo Both servers are starting...
echo Backend: http://localhost:8002
echo Frontend: http://localhost:8501
echo.
echo Press any key to close this window...
pause >nul
