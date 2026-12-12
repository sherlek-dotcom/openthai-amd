@echo off
setlocal
set TORCH_BLAS_PREFER_HIPBLASLT=0
set PYTHONIOENCODING=utf-8

if defined OPENTHAI_PYTHON (
    set "PY=%OPENTHAI_PYTHON%"
) else if exist "%~dp0.venv_rocm\Scripts\python.exe" (
    set "PY=%~dp0.venv_rocm\Scripts\python.exe"
) else (
    set "PY=python"
)

"%PY%" "%~dp0transcribe_rocm.py" %*
