# Stops Jarvis from starting when you log in to Windows.
$shortcutPath = Join-Path ([Environment]::GetFolderPath('Startup')) 'Jarvis.lnk'
if (Test-Path $shortcutPath) {
    Remove-Item $shortcutPath
    Write-Output 'Jarvis will no longer start at login.'
} else {
    Write-Output 'Jarvis was not set to start at login.'
}
