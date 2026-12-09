$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

Remove-Item Env:HTTP_PROXY,Env:HTTPS_PROXY,Env:ALL_PROXY,Env:http_proxy,Env:https_proxy,Env:all_proxy,Env:NO_PROXY,Env:no_proxy -ErrorAction SilentlyContinue
$credPath = Join-Path (Split-Path -Parent $root) 'PartResolver\API_KEY\credentials.json'
if (-not (Test-Path $credPath)) {
    throw "未找到凭据文件: $credPath"
}
$cred = Get-Content -Raw -Encoding UTF8 $credPath | ConvertFrom-Json
$env:OPENAI_BASE_URL = if ($cred.providers.deepseek.base_url) { $cred.providers.deepseek.base_url } else { 'https://api.deepseek.com/v1' }
$env:OPENAI_API_KEY = $cred.providers.deepseek.api_key
$env:OPENAI_MODEL = if ($env:OPENAI_MODEL) { $env:OPENAI_MODEL } else { 'deepseek-flash' }
$env:AIROPS_OFFLINE_MOCK = 'false'

Write-Host "Running AirOps-Agent online 3-arm evaluation with base_url=$($env:OPENAI_BASE_URL) model=$($env:OPENAI_MODEL) ..."
& .\.venv\Scripts\python.exe -X utf8 eval/run_eval.py --online
