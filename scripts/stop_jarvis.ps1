# Stops Jarvis and its watchdog. It starts again at your next login.
$logs = Join-Path (Split-Path -Parent $PSScriptRoot) 'logs'
$stopped = $false
# The watchdog goes first, or it would just restart Jarvis.
foreach ($name in 'watchdog.pid', 'jarvis.pid') {
    $pidFile = Join-Path $logs $name
    if (Test-Path $pidFile) {
        $process = Get-Process -Id (Get-Content $pidFile) -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -like 'python*' }
        if ($process) {
            Stop-Process -Id $process.Id
            $stopped = $true
        }
    }
}
if ($stopped) {
    Write-Output 'Jarvis stopped.'
} else {
    Write-Output 'Jarvis is not running.'
}
