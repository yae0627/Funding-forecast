<#
    用 gh 的登录态推送 / 拉取本仓库。

    背景：这条机器的 Git 在沙箱里走 schannel 会报 SEC_E_NO_CREDENTIALS，
    而 credential.helper 里调 `sh` 会被拒绝（无法创建管道），
    所以这里改成：从 `gh auth token` 取 token -> 通过 http.extraheader 传给 git。

    用法：
        powershell tools\gh_push.ps1                      # 只推送
        powershell tools\gh_push.ps1 -Message "阶段1：..."  # 先提交再推送
#>
param(
    [string]$Message = "",
    [string]$Branch = "main"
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
git -c http.sslBackend=openssl -c "http.extraheader=Authorization: Basic $b64" `
    push -u origin $Branch
