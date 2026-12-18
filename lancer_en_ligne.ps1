# PisteVision : lance la station au sol et un tunnel Cloudflare (adresse https publique temporaire).
# Le tunnel sert aux démonstrations à distance (téléphones en 4G, jury) ; la station elle-même fonctionne sans internet.
# Double-cliquer sur lancer_en_ligne.bat. Appuyer sur Entrée dans la fenêtre pour tout arrêter.

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $root ".venv-srv\Scripts\python.exe"
$cf = if ($env:PV_CLOUDFLARED) { $env:PV_CLOUDFLARED } else { "D:\Outils\cloudflared\cloudflared.exe" }
$port = 8000
$logs = Join-Path $root "runtime\logs"
New-Item -ItemType Directory -Force $logs | Out-Null

function Test-Station {
    try { Invoke-WebRequest "http://localhost:$port/api/health" -UseBasicParsing -TimeoutSec 2 | Out-Null; return $true } catch { return $false }
}

if (-not (Test-Path $cf)) { Write-Host "cloudflared introuvable : $cf" -ForegroundColor Red; exit 1 }

Write-Host ""
Write-Host "  PisteVision - station + acces en ligne" -ForegroundColor Cyan
Write-Host "  ---------------------------------------"

$server = $null
if (Test-Station) {
    Write-Host "  Station deja en marche sur le port $port : on la reutilise."
} else {
    Write-Host "  Demarrage de la station..."
    $server = Start-Process -FilePath $py -WorkingDirectory $root -PassThru -WindowStyle Hidden `
        -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "$port", "--timeout-graceful-shutdown", "2" `
        -RedirectStandardOutput (Join-Path $logs "station.log") -RedirectStandardError (Join-Path $logs "station_erreurs.log")
    $t = 0
    while (-not (Test-Station)) {
        Start-Sleep -Seconds 1; $t++
        if ($t -gt 60 -or $server.HasExited) { Write-Host "  La station ne demarre pas : voir runtime\logs\station_erreurs.log" -ForegroundColor Red; exit 1 }
    }
    Write-Host "  Station prete." -ForegroundColor Green
}

Write-Host "  Ouverture du tunnel Cloudflare..."
$tunnelLog = Join-Path $logs "tunnel.log"
Remove-Item $tunnelLog -ErrorAction SilentlyContinue
$tunnel = Start-Process -FilePath $cf -PassThru -WindowStyle Hidden `
    -ArgumentList "tunnel", "--url", "http://localhost:$port", "--no-autoupdate" `
    -RedirectStandardOutput (Join-Path $logs "tunnel_sortie.log") -RedirectStandardError $tunnelLog

$url = $null
for ($i = 0; $i -lt 60 -and -not $url; $i++) {
    Start-Sleep -Seconds 1
    if (Test-Path $tunnelLog) {
        $m = Select-String -Path $tunnelLog -Pattern "https://[a-z0-9-]+\.trycloudflare\.com" -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($m) { $url = $m.Matches[0].Value }
    }
    if ($tunnel.HasExited) { break }
}

if (-not $url) {
    Write-Host "  Le tunnel n'a pas donne d'adresse (internet coupe ?). Voir runtime\logs\tunnel.log" -ForegroundColor Red
    Write-Host "  La station reste accessible en local : http://localhost:$port"
} else {
    try { Set-Clipboard -Value $url } catch {}
    Write-Host ""
    Write-Host "  Adresse en ligne (copiee dans le presse-papiers) :" -ForegroundColor Green
    Write-Host "     Tableau de bord : $url" -ForegroundColor Yellow
    Write-Host "     Page Camera     : $url/camera.html" -ForegroundColor Yellow
    Write-Host "     Page Agent      : $url/agent.html" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "  L'adresse change a chaque lancement. Elle reste valable tant que cette fenetre est ouverte."
    Start-Process $url
}
$pw = Join-Path $root "runtime\admin_password.txt"
if (Test-Path $pw) { Write-Host "  Mot de passe administrateur initial : voir runtime\admin_password.txt" }

Write-Host ""
Read-Host "  Appuyez sur Entree pour arreter le tunnel et la station"
if ($tunnel -and -not $tunnel.HasExited) { Stop-Process -Id $tunnel.Id -Force }
if ($server -and -not $server.HasExited) { Stop-Process -Id $server.Id -Force }
Write-Host "  Arrete."
