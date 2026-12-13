# setup_env.ps1 — Crea el entorno conda 'ecgqa' para Paso 1
# Ejecutar desde la carpeta paso1_viabilidad/
# Requisito previo: Miniforge instalado y conda en PATH

param(
    [switch]$Force  # Pasa -Force para recrear si ya existe
)

$ENV_NAME = "ecgqa"
$YML = "$PSScriptRoot\environment.yml"

Write-Host "=== Configurando entorno: $ENV_NAME ===" -ForegroundColor Cyan

# Verificar que conda existe
if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
    Write-Host "ERROR: conda no encontrado. Instala Miniforge desde:" -ForegroundColor Red
    Write-Host "  https://conda-forge.org/miniforge/" -ForegroundColor Yellow
    exit 1
}

# Eliminar entorno previo si -Force
if ($Force) {
    Write-Host "Eliminando entorno anterior..." -ForegroundColor Yellow
    conda env remove -n $ENV_NAME --yes 2>$null
}

# Verificar si ya existe
$exists = conda env list | Select-String "^$ENV_NAME\s"
if ($exists -and -not $Force) {
    Write-Host "El entorno '$ENV_NAME' ya existe. Usa -Force para recrearlo." -ForegroundColor Yellow
    Write-Host "Activando..." -ForegroundColor Cyan
    conda activate $ENV_NAME
    exit 0
}

# Crear entorno
Write-Host "Creando entorno desde $YML ..." -ForegroundColor Cyan
conda env create -f $YML

if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR al crear el entorno. Revisa los mensajes anteriores." -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "=== Entorno creado exitosamente ===" -ForegroundColor Green
Write-Host ""
Write-Host "Para activarlo:" -ForegroundColor Cyan
Write-Host "  conda activate $ENV_NAME" -ForegroundColor White
Write-Host ""
Write-Host "Siguiente paso:" -ForegroundColor Cyan
Write-Host "  python scripts\01_check_env.py" -ForegroundColor White
