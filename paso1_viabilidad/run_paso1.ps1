# run_paso1.ps1 — Ejecuta los 4 scripts del Paso 1 en secuencia
# Uso: .\run_paso1.ps1
# Uso con cuantización: .\run_paso1.ps1 -Load4bit
#
# Requisitos previos:
#   1. conda activate ecgqa  (o que el entorno esté activo)
#   2. $env:HF_TOKEN = "hf_xxxx"  (para descarga de pesos)

param(
    [switch]$Load4bit,
    [switch]$Load8bit,
    [switch]$SkipDownload   # Omitir descarga si ya existe
)

$ROOT = $PSScriptRoot
$SCRIPTS = "$ROOT\scripts"
$RESULTS = "$ROOT\resultados"
$LOG = "$RESULTS\run_paso1_$(Get-Date -Format 'yyyyMMdd_HHmmss').log"
New-Item -ItemType Directory -Force $RESULTS | Out-Null

function Log($msg) {
    $ts = Get-Date -Format "HH:mm:ss"
    $line = "[$ts] $msg"
    Write-Host $line
    Add-Content -Path $LOG -Value $line
}

function Run-Script($name, $args_extra = @()) {
    Log "--- $name ---"
    $t0 = Get-Date
    & python "$SCRIPTS\$name" @args_extra 2>&1 | Tee-Object -Append -FilePath $LOG
    $elapsed = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
    if ($LASTEXITCODE -ne 0) {
        Log "ERROR en $name (código $LASTEXITCODE) — abortando."
        exit $LASTEXITCODE
    }
    Log "OK: $name completado en ${elapsed}s"
    Write-Host ""
}

# Verificar entorno
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "ERROR: python no encontrado. Activa el entorno con: conda activate ecgqa" -ForegroundColor Red
    exit 1
}

$py_env = & python -c "import sys; print(sys.prefix)" 2>&1
Log "Entorno Python: $py_env"

# HF_TOKEN
if (-not $env:HF_TOKEN) {
    Write-Host "AVISO: HF_TOKEN no configurado. La descarga de Llama fallará." -ForegroundColor Yellow
    Write-Host "  Configura: `$env:HF_TOKEN = 'hf_xxxx'" -ForegroundColor Yellow
}

Log "=== INICIO PASO 1 ==="

# Script 01: verificar entorno
Run-Script "01_check_env.py"

# Script 02: descargar pesos
if (-not $SkipDownload) {
    Run-Script "02_download_weights.py"
} else {
    Log "SKIP: 02_download_weights.py (--SkipDownload activo)"
}

# Script 03: primera inferencia
$inf_args = @()
if ($Load4bit) { $inf_args += "--load-4bit" }
elseif ($Load8bit) { $inf_args += "--load-8bit" }
Run-Script "03_first_inference.py" $inf_args

# Script 04: prueba de hooks
Run-Script "04_test_hooks.py"

Log "=== PASO 1 COMPLETADO ==="
Write-Host ""
Write-Host "Resultados en: $RESULTS" -ForegroundColor Green
Write-Host "Log completo:  $LOG" -ForegroundColor Green
