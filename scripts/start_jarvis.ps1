# Starts Jarvis now, the same way Windows does at login.
# Going through Explorer means it doesn't stop when this window or program closes.
$shortcutPath = Join-Path ([Environment]::GetFolderPath('Startup')) 'Jarvis.lnk'
if (-not (Test-Path $shortcutPath)) {
    & (Join-Path $PSScriptRoot 'install_startup.ps1')
}
Start-Process explorer.exe -ArgumentList "`"$shortcutPath`""
Write-Output 'Jarvis is starting. It takes about 20 seconds to say hello.'
