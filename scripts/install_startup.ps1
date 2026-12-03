# Makes Jarvis start when you log in to Windows.
$root = Split-Path -Parent $PSScriptRoot
$shortcutPath = Join-Path ([Environment]::GetFolderPath('Startup')) 'Jarvis.lnk'
$shortcut = (New-Object -ComObject WScript.Shell).CreateShortcut($shortcutPath)
$shortcut.TargetPath = Join-Path $root '.venv\Scripts\pythonw.exe'
$shortcut.Arguments = '-m jarvis.watchdog'
$shortcut.WorkingDirectory = $root
$shortcut.Description = 'Jarvis voice assistant'
$shortcut.Save()
Write-Output "Jarvis will start at login: $shortcutPath"
