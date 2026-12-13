$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    # Configure OPENAI_BASE_URL, OPENAI_API_KEY and OPENAI_MODEL through
    # environment variables or the repository-local ignored .env file.
    $python = Join-Path $PWD '.venv\Scripts\python.exe'
    if (!(Test-Path -LiteralPath $python)) {
        throw '请先创建 .venv 并安装 requirements.txt。'
    }
    & $python -X utf8 eval/run_eval.py --online
    if ($LASTEXITCODE) { throw '在线评测失败' }
} finally {
    Pop-Location
}
