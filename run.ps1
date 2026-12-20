$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$python = '.\.venv\Scripts\python.exe'
if (!(Test-Path $python)) { throw 'Run setup.ps1 first.' }
& $python -m streamlit run app.py --server.port 8501
if ($LASTEXITCODE) { throw "Streamlit failed ($LASTEXITCODE)" }
