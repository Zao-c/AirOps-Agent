param(
    [ValidateSet('Setup', 'Serve', 'Eval', 'All')]
    [string]$Action = 'All',
    [string]$Python = '3.11',
    [int]$Port = 8000,
    [switch]$Online
)

$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    $venvPython = Join-Path $PWD '.venv\Scripts\python.exe'
    $env:UV_CACHE_DIR = Join-Path $PWD '.venv-cache'
    $env:UV_LINK_MODE = 'copy'
    if ($Action -in ('Setup', 'All')) {
        if (!(Test-Path -LiteralPath $venvPython)) {
            uv venv --python $Python .venv
            if ($LASTEXITCODE) { throw '创建项目虚拟环境失败' }
        }
        uv pip install --python $venvPython --exclude-newer 2025-07-01 -r requirements.txt
        if ($LASTEXITCODE) { throw '安装项目依赖失败' }
        & $venvPython scripts/prepare_data.py
        if ($LASTEXITCODE) { throw '数据预处理失败' }
        & $venvPython scripts/train_models.py
        if ($LASTEXITCODE) { throw '模型训练失败' }
    }
    if ($Action -in ('Eval', 'All')) {
        $evalMode = if ($Online) { '--online' } else { '--offline-mock' }
        & $venvPython eval/run_eval.py $evalMode
        if ($LASTEXITCODE) { throw '留出评测失败' }
    }
    if ($Action -in ('Serve', 'All')) {
        if ($Online) { $env:AIROPS_OFFLINE_MOCK = 'false' }
        else { $env:AIROPS_OFFLINE_MOCK = 'true' }
        & $venvPython -m uvicorn backend.main:app --host 127.0.0.1 --port $Port
        if ($LASTEXITCODE) { throw '启动服务失败' }
    }
} finally {
    Pop-Location
}
