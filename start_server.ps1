$port = 5000
Write-Host "Cleaning up __pycache__..." -ForegroundColor Gray
Get-ChildItem -Path . -Filter "__pycache__" -Recurse | Remove-Item -Force -Recurse

Write-Host "Checking port $port..." -ForegroundColor Gray
$connections = Get-NetTCPConnection -LocalPort $port -ErrorAction SilentlyContinue
if ($connections) {
    $pids = $connections.OwningProcess | Select-Object -Unique
    foreach ($p in $pids) {
        Write-Host "Killing process $p on port $port..." -ForegroundColor Yellow
        Stop-Process -Id $p -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Seconds 2
}
Write-Host "Starting Genesys Kronos Server..." -ForegroundColor Cyan
python server.py
