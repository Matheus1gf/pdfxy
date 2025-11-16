## Preparando ambiente GPU para PDFXY

### 1. Dependências base
1. Provisionar máquina Linux com GPU NVIDIA (ex.: AWS g5, g4dn ou equivalente).
2. Instalar drivers NVIDIA e CUDA compatível (recomendado CUDA 11.8).
3. Instalar Python 3.9+ e criar venv:
   ```bash
   python3 -m venv pdfxy-gpu
   source pdfxy-gpu/bin/activate
   ```
4. Instalar PyTorch com CUDA:
   ```bash
   pip install torch==2.1.0+cu118 torchvision==0.16.0+cu118 --index-url https://download.pytorch.org/whl/cu118
   ```
5. Instalar libs extras:
   ```bash
   pip install transformers ultralytics opencv-python pillow scikit-image
   ```

### 2. Dependências do projeto
```bash
pip install -r requirements.txt
```

### 3. Variáveis de ambiente
```bash
export GPU_PROFILE=gpu
export USE_GPU_MODE=1
export USE_YOLO_DETECTOR=1
export USE_LAYOUTLM=1
export USE_DONUT=1
```

### 4. Dataset e labels
Implementar utilitário para converter todos os PDFs de `exemplos/` em imagens e
gerar os bounding boxes a partir dos JSONs ground truth.
Exemplo de pipeline (pseudo):
```python
for pdf, json in exemplos:
    for page in pdf:
        image = pdf_to_image(pdf, page)
        bboxes = json_to_bboxes(json, page)
        salvar em data/datasets/yolo/images / labels
```

### 5. Treino YOLO/DETR
1. Instalar `ultralytics` e preparar dataset YOLO (imagens + `.txt` labels).
2. Executar:
   ```bash
   yolo detect train data=./data/datasets/yolo/data.yaml model=yolov8n.pt epochs=50 imgsz=640
   ```
3. Salvar pesos em `data/models/yolo/pdfxy-yolov8.pt`.

Para DETR, usar `AutoModelForObjectDetection` e script de fine-tuning (HuggingFace Examples).

### 6. LayoutLM / Donut
1. Baixar os modelos base (`microsoft/layoutlmv3-base`, `naver-clova-ix/donut-base-finetuned-docvqa`).
2. Opcional: fine-tuning com dataset.
3. Persistir caches em `data/models/layoutlm/` e `data/models/donut/`.

### 7. Avaliação
1. Selecionar subset de PDFs complexos e rodar:
   ```bash
   GPU_PROFILE=gpu python run_eval.py --pipeline advanced
   GPU_PROFILE=cpu python run_eval.py --pipeline heuristic
   ```
2. Medir recall (campos detectados vs ground truth) e tempo por documento.

### 8. Automação
Criar scripts (Makefile ou bash) para:
- `make datasets` → gerar imagens/labels.
- `make train-yolo` → treinar yolo e salvar pesos.
- `make eval` → rodar suite de avaliação.

