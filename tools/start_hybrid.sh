#!/bin/bash
# Inicializa serviços detectando perfil GPU/CPU automaticamente
set -e
PROFILE="cpu"
if python3 -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
  PROFILE="gpu"
  export USE_GPU_MODE=1
  export GPU_PROFILE=gpu
  export USE_YOLO_DETECTOR=${USE_YOLO_DETECTOR:-1}
  export USE_LAYOUTLM=${USE_LAYOUTLM:-1}
  export USE_DONUT=${USE_DONUT:-1}
else
  export USE_GPU_MODE=0
  export GPU_PROFILE=cpu
fi
echo "🔧 Perfil detectado: $PROFILE"
./start_pdfxy.sh
