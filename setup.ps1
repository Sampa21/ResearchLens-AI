param([ValidateSet("qwen2.5:3b","qwen2.5:1.5b")][string]$Model="qwen2.5:3b")
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
function Assert-ResearchStep([string]$Name) {
    if ($LASTEXITCODE -ne 0) { throw "$Name failed with exit code $LASTEXITCODE" }
}
if (!(Get-Command python -ErrorAction SilentlyContinue)) { throw "Install 64-bit Python 3.14 and add it to PATH." }
python -c "import sys; assert sys.maxsize > 2**32 and (3,12) <= sys.version_info[:2] <= (3,14), 'Use x64 Python 3.12 to 3.14'"
Assert-ResearchStep 'Python check'
New-Item -ItemType Directory -Force evaluation, models | Out-Null
$python = '.\.venv\Scripts\python.exe'
if (!(Test-Path $python)) {
    python -m venv .venv
    Assert-ResearchStep 'Virtual environment creation'
}
& $python -m pip install --no-compile --only-binary=:all: -r requirements.txt
Assert-ResearchStep 'Dependency install'
& $python -m pip check
Assert-ResearchStep 'Compatibility check'
& $python download.py
Assert-ResearchStep 'MiniLM download'
& $python download_nli.py
Assert-ResearchStep 'Claim verification weights'
& $python -c "from retrieval import encoder; print(encoder().encode(['ready']).shape)"
Assert-ResearchStep 'MiniLM smoke test'
& $python -m pytest -q
Assert-ResearchStep 'Tests'
if (!(Get-Command ollama -ErrorAction SilentlyContinue)) { throw 'Install Ollama for Windows.' }
try { $tags = Invoke-RestMethod 'http://127.0.0.1:11434/api/tags' -TimeoutSec 8 }
catch { throw 'Start Ollama and run setup again.' }
if ($tags.models.name -notcontains $Model) { throw "Run ollama pull $Model then retry." }
Write-Host "Ready for $Model. Start with .\run.ps1 and select $Model."
