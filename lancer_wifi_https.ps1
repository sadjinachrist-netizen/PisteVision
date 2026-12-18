# PisteVision : lance la station en https sur le réseau local (Wi-Fi), sans internet ni tunnel.
# Les téléphones (page Caméra, page Agent) doivent être sur le même Wi-Fi que ce PC.
# Le https est nécessaire pour que le téléphone donne accès à sa caméra et à sa position GPS.
# Le certificat est fabriqué ici (auto-signé) : au premier accès, le téléphone affiche un avertissement
# qu'il faut accepter une fois. Double-cliquer sur lancer_wifi_https.bat ; Ctrl+C pour arrêter.

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $root ".venv-srv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = Join-Path $root ".venv\Scripts\python.exe" }
$port = if ($env:PV_HTTPS_PORT) { $env:PV_HTTPS_PORT } else { 8443 }
$certs = if ($env:PV_CERTS) { $env:PV_CERTS } else { Join-Path $root "runtime\certs" }
$cert = Join-Path $certs "station.crt"
$key = Join-Path $certs "station.key"

Write-Host ""
Write-Host "  PisteVision - station en https sur le Wi-Fi" -ForegroundColor Cyan
Write-Host "  --------------------------------------------"

# Adresse du PC sur le réseau local (Wi-Fi ou câble), hors adresses virtuelles internes
$ips = Get-NetIPAddress -AddressFamily IPv4 | Where-Object {
    $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254*" -and $_.InterfaceAlias -notmatch "Default Switch|Loopback|WSL"
} | Sort-Object { if ($_.PrefixOrigin -eq "Dhcp") { 0 } else { 1 } }
$ip = ($ips | Select-Object -First 1).IPAddress
if (-not $ip) { Write-Host "  Aucune adresse réseau : le PC est-il connecté au Wi-Fi ?" -ForegroundColor Red; exit 1 }

# Certificat auto-signé (fabriqué une seule fois, refait si l'adresse du PC a changé)
$stamp = Join-Path $certs "adresse.txt"
$need = -not (Test-Path $cert) -or -not (Test-Path $key) -or -not (Test-Path $stamp) -or ((Get-Content $stamp -ErrorAction SilentlyContinue) -ne $ip)
if ($need) {
    $ssl = @("$env:ProgramFiles\Git\mingw64\bin\openssl.exe", "$env:ProgramFiles\Git\usr\bin\openssl.exe", "openssl.exe") |
        Where-Object { (Test-Path $_) -or (Get-Command $_ -ErrorAction SilentlyContinue) } | Select-Object -First 1
    if (-not $ssl) { Write-Host "  openssl introuvable (installé avec Git pour Windows)." -ForegroundColor Red; exit 1 }
    New-Item -ItemType Directory -Force $certs | Out-Null
    Write-Host "  Fabrication du certificat pour $ip..."
    $ErrorActionPreference = "Continue"  # openssl écrit sa progression sur la sortie d'erreur
    & $ssl req -x509 -newkey rsa:2048 -nodes -sha256 -days 825 -keyout $key -out $cert `
        -subj "/CN=PisteVision station" -addext "subjectAltName=IP:$ip,DNS:localhost,IP:127.0.0.1" 2>$null
    $ErrorActionPreference = "Stop"
    if (-not (Test-Path $cert)) { Write-Host "  Échec de la fabrication du certificat." -ForegroundColor Red; exit 1 }
    Set-Content -Path $stamp -Value $ip -Encoding ascii
}

$base = "https://${ip}:$port"
Write-Host ""
Write-Host "  Sur les téléphones (même Wi-Fi que ce PC) :" -ForegroundColor Green
Write-Host "     Page Agent      : $base/agent.html" -ForegroundColor Yellow
Write-Host "     Page Camera     : $base/camera.html" -ForegroundColor Yellow
Write-Host "     Tableau de bord : $base" -ForegroundColor Yellow
Write-Host ""
Write-Host "  Au premier accès, le téléphone avertit que la connexion n'est pas privée (certificat de la station) :"
Write-Host "     iPhone  : Afficher les détails > visiter ce site web"
Write-Host "     Android : Paramètres avancés > Continuer vers le site"
Write-Host "  Si le pare-feu Windows le demande, autoriser Python sur les réseaux privés."
Write-Host "  Ctrl+C pour arrêter la station."
Write-Host ""
try { Set-Clipboard -Value "$base/agent.html" } catch {}

& $py -m uvicorn app.main:app --app-dir $root --host 0.0.0.0 --port $port --ssl-keyfile $key --ssl-certfile $cert --timeout-graceful-shutdown 2
