"""
Configuração Kubernetes para PDFXY V2
Manifests Kubernetes para orquestração
"""

from pathlib import Path

# Criar diretório para manifests
k8s_dir = Path("microservices-v2/k8s")
k8s_dir.mkdir(exist_ok=True)

# Deployment para API Gateway
api_gateway_deployment = """apiVersion: apps/v1
kind: Deployment
metadata:
  name: pdfxy-api-gateway
  labels:
    app: pdfxy-api-gateway
spec:
  replicas: 3
  selector:
    matchLabels:
      app: pdfxy-api-gateway
  template:
    metadata:
      labels:
        app: pdfxy-api-gateway
    spec:
      containers:
      - name: api-gateway
        image: pdfxy/api-gateway:latest
        ports:
        - containerPort: 8000
        env:
        - name: ENVIRONMENT
          value: "production"
        - name: REDIS_URL
          value: "redis://pdfxy-redis:6379"
        resources:
          requests:
            memory: "512Mi"
            cpu: "500m"
          limits:
            memory: "1Gi"
            cpu: "1000m"
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 30
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 10
          periodSeconds: 5
---
apiVersion: v1
kind: Service
metadata:
  name: pdfxy-api-gateway
spec:
  type: LoadBalancer
  selector:
    app: pdfxy-api-gateway
  ports:
  - port: 8000
    targetPort: 8000
"""

# Deployment para Módulo I
module1_deployment = """apiVersion: apps/v1
kind: Deployment
metadata:
  name: pdfxy-module-1-preprocessing
  labels:
    app: pdfxy-module-1
spec:
  replicas: 2
  selector:
    matchLabels:
      app: pdfxy-module-1
  template:
    metadata:
      labels:
        app: pdfxy-module-1
    spec:
      containers:
      - name: preprocessing
        image: pdfxy/module-1-preprocessing:latest
        ports:
        - containerPort: 8001
        resources:
          requests:
            memory: "1Gi"
            cpu: "1000m"
          limits:
            memory: "2Gi"
            cpu: "2000m"
---
apiVersion: v1
kind: Service
metadata:
  name: pdfxy-module-1-preprocessing
spec:
  selector:
    app: pdfxy-module-1
  ports:
  - port: 8001
    targetPort: 8001
"""

# Deployment para Módulo II
module2_deployment = """apiVersion: apps/v1
kind: Deployment
metadata:
  name: pdfxy-module-2-extraction
  labels:
    app: pdfxy-module-2
spec:
  replicas: 2
  selector:
    matchLabels:
      app: pdfxy-module-2
  template:
    metadata:
      labels:
        app: pdfxy-module-2
    spec:
      containers:
      - name: extraction
        image: pdfxy/module-2-extraction:latest
        ports:
        - containerPort: 8002
        resources:
          requests:
            memory: "2Gi"
            cpu: "2000m"
          limits:
            memory: "4Gi"
            cpu: "4000m"
        volumeMounts:
        - name: models
          mountPath: /app/models
      volumes:
      - name: models
        persistentVolumeClaim:
          claimName: pdfxy-models-pvc
---
apiVersion: v1
kind: Service
metadata:
  name: pdfxy-module-2-extraction
spec:
  selector:
    app: pdfxy-module-2
  ports:
  - port: 8002
    targetPort: 8002
"""

# Deployment para Módulo III
module3_deployment = """apiVersion: apps/v1
kind: Deployment
metadata:
  name: pdfxy-module-3-semantic-mapping
  labels:
    app: pdfxy-module-3
spec:
  replicas: 2
  selector:
    matchLabels:
      app: pdfxy-module-3
  template:
    metadata:
      labels:
        app: pdfxy-module-3
    spec:
      containers:
      - name: semantic-mapping
        image: pdfxy/module-3-semantic-mapping:latest
        ports:
        - containerPort: 8003
        resources:
          requests:
            memory: "2Gi"
            cpu: "2000m"
          limits:
            memory: "4Gi"
            cpu: "4000m"
---
apiVersion: v1
kind: Service
metadata:
  name: pdfxy-module-3-semantic-mapping
spec:
  selector:
    app: pdfxy-module-3
  ports:
  - port: 8003
    targetPort: 8003
"""

# Deployment para Módulo IV
module4_deployment = """apiVersion: apps/v1
kind: Deployment
metadata:
  name: pdfxy-module-4-validation-curation
  labels:
    app: pdfxy-module-4
spec:
  replicas: 2
  selector:
    matchLabels:
      app: pdfxy-module-4
  template:
    metadata:
      labels:
        app: pdfxy-module-4
    spec:
      containers:
      - name: validation-curation
        image: pdfxy/module-4-validation-curation:latest
        ports:
        - containerPort: 8004
        resources:
          requests:
            memory: "1Gi"
            cpu: "1000m"
          limits:
            memory: "2Gi"
            cpu: "2000m"
---
apiVersion: v1
kind: Service
metadata:
  name: pdfxy-module-4-validation-curation
spec:
  selector:
    app: pdfxy-module-4
  ports:
  - port: 8004
    targetPort: 8004
"""

# Horizontal Pod Autoscaler
hpa = """apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: pdfxy-api-gateway-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: pdfxy-api-gateway
  minReplicas: 3
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
  - type: Resource
    resource:
      name: memory
      target:
        type: Utilization
        averageUtilization: 80
"""

# ConfigMap
configmap = """apiVersion: v1
kind: ConfigMap
metadata:
  name: pdfxy-config
data:
  environment: "production"
  redis_url: "redis://pdfxy-redis:6379"
  postgres_url: "postgresql://pdfxy:pdfxy123@pdfxy-postgres:5432/pdfxy"
"""

# Persistent Volume Claim para modelos
pvc = """apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: pdfxy-models-pvc
spec:
  accessModes:
    - ReadWriteMany
  resources:
    requests:
      storage: 50Gi
"""

# Salvar manifests
(k8s_dir / "api-gateway-deployment.yaml").write_text(api_gateway_deployment)
(k8s_dir / "module-1-deployment.yaml").write_text(module1_deployment)
(k8s_dir / "module-2-deployment.yaml").write_text(module2_deployment)
(k8s_dir / "module-3-deployment.yaml").write_text(module3_deployment)
(k8s_dir / "module-4-deployment.yaml").write_text(module4_deployment)
(k8s_dir / "hpa.yaml").write_text(hpa)
(k8s_dir / "configmap.yaml").write_text(configmap)
(k8s_dir / "pvc.yaml").write_text(pvc)

print("✅ Manifests Kubernetes criados")
