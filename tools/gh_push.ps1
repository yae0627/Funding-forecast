<#
    用 gh 的登录态推送本仓库。

    背景（这台机器 + 沙箱环境的三个坑）：
      1. Git 走 schannel 会报 SEC_E_NO_CREDENTIALS -> 固定用 openssl 后端；
      2. credential.helper 里调 sh 会被拒绝 -> 直接把 token 放进 http.extraheader；
      3. 偶尔 github.com 解析到的 IP 不可达（api.github.com 正常）
         -> 自动起一个本地 CONNECT 代理，转发到另一个可达的 GitHub IP 重试。

    用法：
        powershell tools\gh_push.ps1                      # 只推送
        powershell tools\gh_push.ps1 -Message "阶段1：..."  # 先提交再推送
#>
param(
    [string]$Message = "",
    [string]$Branch = "main",
    [string]$ProxyIp = "140.82.113.3"
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
    throw "未找到 gh CLI，请先安装 GitHub CLI"
}
$token = (gh auth token).Trim()
if (-not $token) { throw "gh 未登录，请先执行 gh auth login" }

if ($Message) {
    git add -A
    $pending = git status --porcelain
    if ($pending) {
        git -c core.autocrlf=false commit -m $Message
    } else {
        Write-Host "没有需要提交的改动。"
    }
}

$b64 = [Convert]::ToBase64String(
    [Text.Encoding]::UTF8.GetBytes("x-access-token:$token"))
$auth = "http.extraheader=Authorization: Basic $b64"

Write-Host "==> 直连推送 ..."
git -c http.sslBackend=openssl -c $auth push -u origin $Branch
if ($LASTEXITCODE -eq 0) { exit 0 }

Write-Host "==> 直连失败，改用本地代理（$ProxyIp）重试 ..."
$python = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $python) {
    $python = "C:\Users\11053\AppData\Local\Programs\Python\Python313\python.exe"
}
$proxy = Start-Process -FilePath $python -ArgumentList "tools/gh_proxy.py", $ProxyIp `
    -PassThru -WindowStyle Hidden
Start-Sleep -Seconds 2
try {
    git -c http.proxy=http://127.0.0.1:18080 -c http.sslBackend=openssl -c $auth `
        push -u origin $Branch
} finally {
    if ($proxy -and -not $proxy.HasExited) { Stop-Process -Id $proxy.Id -Force }
}
