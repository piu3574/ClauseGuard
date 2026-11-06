$ErrorActionPreference = 'Stop'

$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    Write-Error 'Backend virtual environment Python was not found.'
    exit 1
}

# Refuse to touch any existing listener. This launcher is dedicated to 8002.
$client = [System.Net.Sockets.TcpClient]::new()
try {
    $connect = $client.ConnectAsync('127.0.0.1', 8002)
    if ($connect.Wait(1000) -and $client.Connected) {
        Write-Error 'Port 8002 is already occupied; no process was changed.'
        exit 2
    }
} catch {
    # A refused connection means the port is available.
} finally {
    $client.Dispose()
}

$env:LLM_PROVIDER_TYPE = 'ollama'
$env:OLLAMA_MODEL = 'qwen2.5:3b'

$launcher = @'
import asyncio, os
asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
os.environ["LLM_PROVIDER_TYPE"] = "ollama"
os.environ["OLLAMA_MODEL"] = "qwen2.5:3b"
print("event_loop_policy=" + type(asyncio.get_event_loop_policy()).__name__, flush=True)
import uvicorn
uvicorn.run("app.main:app", host="127.0.0.1", port=8002)
'@
$encodedLauncher = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($launcher))
$pythonCommand = "import base64;exec(base64.b64decode('$encodedLauncher').decode('utf-16le'))"

Push-Location $PSScriptRoot
try {
    & $python -c $pythonCommand
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
