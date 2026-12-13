#!/usr/bin/env bash
# setup_wsl.sh — Prepara el entorno ecgqa dentro de WSL2 (Ubuntu)
#
# Uso (desde WSL2):
#   bash /mnt/e/UNSA/Tesis/'Tesis ahora si final final'/experimentos/paso1_viabilidad/setup/setup_wsl.sh
#
# Lo que hace:
#   1. Instala Miniforge3 si no existe
#   2. Crea entorno conda 'ecgqa' con Python 3.10
#   3. Instala PyTorch cu121 + transformers stack
#   4. Copia pytorch_model.bin al FS nativo de WSL2 (acceso rápido)

set -e  # Salir si cualquier comando falla

WIN_PROJECT="/mnt/e/UNSA/Tesis/Tesis ahora si final final"
WSL_HOME="$HOME"
WSL_WEIGHTS="$WSL_HOME/ecgqa_weights"
ENV_NAME="ecgqa"
CONDA_BASE="$WSL_HOME/miniforge3"
LOG="$WSL_HOME/setup_wsl.log"

# ─────────────────────────────────────────────
# Colores
# ─────────────────────────────────────────────
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

log() { echo -e "${GREEN}[$(date +%H:%M:%S)]${NC} $1" | tee -a "$LOG"; }
warn() { echo -e "${YELLOW}[AVISO]${NC} $1" | tee -a "$LOG"; }
err() { echo -e "${RED}[ERROR]${NC} $1" | tee -a "$LOG"; exit 1; }

log "=== SETUP ENTORNO WSL2 PARA TESIS ECG-QA ==="
log "Log en: $LOG"

# ─────────────────────────────────────────────
# 1. Verificar CUDA
# ─────────────────────────────────────────────
log "[1/5] Verificando CUDA..."
if ! command -v nvidia-smi &>/dev/null; then
    err "nvidia-smi no encontrado. ¿El driver NVIDIA de Windows está instalado?"
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a "$LOG"

# ─────────────────────────────────────────────
# 2. Instalar Miniforge si no existe
# ─────────────────────────────────────────────
log "[2/5] Verificando Miniforge..."
if [ -f "$CONDA_BASE/bin/conda" ]; then
    log "  Miniforge ya instalado en $CONDA_BASE"
else
    log "  Descargando Miniforge3..."
    INSTALLER="/tmp/miniforge3.sh"
    curl -fsSL "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh" \
         -o "$INSTALLER" 2>&1 | tee -a "$LOG"
    log "  Instalando (sin interacción)..."
    bash "$INSTALLER" -b -p "$CONDA_BASE" 2>&1 | tee -a "$LOG"
    rm -f "$INSTALLER"
    log "  Miniforge instalado."
fi

# Activar conda para esta sesión
source "$CONDA_BASE/etc/profile.d/conda.sh"

# ─────────────────────────────────────────────
# 3. Crear entorno conda ecgqa
# ─────────────────────────────────────────────
log "[3/5] Configurando entorno conda '$ENV_NAME'..."
if conda env list | grep -q "^$ENV_NAME "; then
    log "  Entorno '$ENV_NAME' ya existe — verificando PyTorch..."
    if conda run -n "$ENV_NAME" python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
        log "  PyTorch+CUDA OK — omitiendo recreación."
    else
        warn "  PyTorch sin CUDA en entorno existente — reinstalando..."
        conda env remove -n "$ENV_NAME" -y
    fi
fi

if ! conda env list | grep -q "^$ENV_NAME "; then
    log "  Creando entorno Python 3.10..."
    conda create -n "$ENV_NAME" python=3.10 numpy scipy pandas tqdm psutil -y 2>&1 | tee -a "$LOG"
fi

# Activar entorno
conda activate "$ENV_NAME"
PIP="$CONDA_BASE/envs/$ENV_NAME/bin/pip"
PYTHON="$CONDA_BASE/envs/$ENV_NAME/bin/python"

# Instalar PyTorch cu121 (Linux wheels)
# numpy<2 requerido: PyTorch 2.4.0 fue compilado contra ABI de numpy 1.x
log "  Instalando PyTorch 2.4.0+cu121..."
"$PIP" install \
    "numpy<2" \
    torch==2.4.0+cu121 \
    torchvision==0.19.0+cu121 \
    torchaudio==2.4.0+cu121 \
    --extra-index-url https://download.pytorch.org/whl/cu121 \
    --quiet 2>&1 | tee -a "$LOG"

# Verificar CUDA en PyTorch
"$PYTHON" -c "
import torch
assert torch.cuda.is_available(), 'CUDA no disponible en PyTorch'
print(f'  torch {torch.__version__}, CUDA {torch.version.cuda}, GPU: {torch.cuda.get_device_name(0)}')
" 2>&1 | tee -a "$LOG" || err "PyTorch no puede usar CUDA"

# Instalar resto de dependencias
log "  Instalando transformers stack..."
"$PIP" install \
    transformers==4.43.3 \
    peft==0.13.2 \
    accelerate==1.0.1 \
    "huggingface_hub>=0.24" \
    "tokenizers>=0.19" \
    sentencepiece \
    bitsandbytes \
    einops \
    wfdb \
    matplotlib seaborn scikit-learn \
    --quiet 2>&1 | tee -a "$LOG"

log "  Verificando dependencias..."
"$PYTHON" -c "
import transformers, peft, accelerate, bitsandbytes, einops, wfdb
print(f'  transformers={transformers.__version__}, peft={peft.__version__}')
print(f'  einops={einops.__version__}, wfdb={wfdb.__version__}')
" 2>&1 | tee -a "$LOG"

# ─────────────────────────────────────────────
# 4. Copiar pesos del modelo al FS nativo WSL2
# ─────────────────────────────────────────────
log "[4/5] Copiando pesos Q-HEART al FS nativo de WSL2..."
QHEART_WIN="$WIN_PROJECT/experimentos/paso1_viabilidad/data/models/qheart"
QHEART_WSL="$WSL_WEIGHTS/models/qheart"

mkdir -p "$QHEART_WSL"

for f in config.json configuration_qheart.py modeling_qheart.py; do
    if [ ! -f "$QHEART_WSL/$f" ]; then
        cp "$QHEART_WIN/$f" "$QHEART_WSL/"
        log "  Copiado: $f"
    else
        log "  Ya existe: $f"
    fi
done

BIN_SRC="$QHEART_WIN/pytorch_model.bin"
BIN_DST="$QHEART_WSL/pytorch_model.bin"
BIN_SIZE=$(stat -c%s "$BIN_SRC" 2>/dev/null || echo 0)

if [ -f "$BIN_DST" ] && [ "$(stat -c%s "$BIN_DST")" -ge "$BIN_SIZE" ]; then
    log "  pytorch_model.bin ya existe en WSL2 ($(du -sh "$BIN_DST" | cut -f1))"
else
    log "  Copiando pytorch_model.bin (~5.4 GB — puede tardar ~2-3 min)..."
    cp "$BIN_SRC" "$BIN_DST"
    log "  Copiado: $(du -sh "$BIN_DST" | cut -f1)"
fi

# Copiar muestra PTB-XL (archivos pequeños)
SAMPLE_WIN="$WIN_PROJECT/experimentos/paso1_viabilidad/data/sample"
SAMPLE_WSL="$WSL_WEIGHTS/sample"
mkdir -p "$SAMPLE_WSL"
if ls "$SAMPLE_WIN"/*.hea &>/dev/null; then
    cp "$SAMPLE_WIN"/*.hea "$SAMPLE_WIN"/*.dat "$SAMPLE_WSL/" 2>/dev/null || true
    log "  PTB-XL muestra copiada a: $SAMPLE_WSL"
fi

# ─────────────────────────────────────────────
# 5. Crear launcher WSL2
# ─────────────────────────────────────────────
log "[5/5] Creando launcher run_wsl.sh..."
LAUNCHER="$WSL_HOME/run_paso1_wsl.sh"

cat > "$LAUNCHER" << 'EOF'
#!/usr/bin/env bash
# Ejecuta los scripts del Paso 1 desde WSL2.
# Uso: bash ~/run_paso1_wsl.sh
#      HF_TOKEN=hf_xxx bash ~/run_paso1_wsl.sh

set -e
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate ecgqa

SCRIPTS="/mnt/e/UNSA/Tesis/Tesis ahora si final final/experimentos/paso1_viabilidad/scripts"
RESULTS="/mnt/e/UNSA/Tesis/Tesis ahora si final final/experimentos/paso1_viabilidad/resultados"
WEIGHTS="$HOME/ecgqa_weights"

# Sobrescribir rutas de datos para que apunten al FS nativo de WSL2
export ECGQA_QHEART_DIR="$WEIGHTS/models/qheart"
export ECGQA_SAMPLE_DIR="$WEIGHTS/sample"

cd "/mnt/e/UNSA/Tesis/Tesis ahora si final final/experimentos/paso1_viabilidad"

echo "=== 01_check_env ==="
python "$SCRIPTS/01_check_env.py"

echo "=== 03_first_inference ==="
python "$SCRIPTS/03_first_inference.py"

echo "=== 04_test_hooks ==="
python "$SCRIPTS/04_test_hooks.py"

echo "PASO 1 completado. Resultados en: $RESULTS"
EOF

chmod +x "$LAUNCHER"
log "  Launcher creado: $LAUNCHER"

# ─────────────────────────────────────────────
# Resumen
# ─────────────────────────────────────────────
echo ""
log "=== SETUP COMPLETADO ==="
log "  Entorno conda: $ENV_NAME"
log "  Pesos en:      $QHEART_WSL"
log "  Muestra en:    $SAMPLE_WSL"
echo ""
echo -e "${YELLOW}Para ejecutar el Paso 1:${NC}"
echo "  export HF_TOKEN='hf_xxxxxxxxxxxxxxxxxxxx'"
echo "  bash ~/run_paso1_wsl.sh"
echo ""
echo -e "${YELLOW}O manualmente:${NC}"
echo "  source ~/miniforge3/etc/profile.d/conda.sh && conda activate ecgqa"
echo "  cd '/mnt/e/UNSA/Tesis/Tesis ahora si final final/experimentos/paso1_viabilidad'"
echo "  ECGQA_QHEART_DIR=~/ecgqa_weights/models/qheart python scripts/03_first_inference.py"
