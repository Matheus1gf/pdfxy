"""
CI/CD Pipeline para PDFXY V2
GitHub Actions workflow para CI/CD
"""

github_actions_workflow = """name: PDFXY CI/CD Pipeline

on:
  push:
    branches: [ main, develop ]
  pull_request:
    branches: [ main ]

env:
  REGISTRY: ghcr.io
  IMAGE_NAME: ${{ github.repository }}

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: '3.9'
    
    - name: Install dependencies
      run: |
        python -m pip install --upgrade pip
        pip install -r microservices-v2/api-gateway-v2/requirements.txt
        pip install pytest pytest-asyncio
    
    - name: Run tests
      run: |
        pytest microservices-v2/tests/ -v
    
    - name: Run linting
      run: |
        pip install flake8 black
        flake8 microservices-v2/ --max-line-length=120
        black --check microservices-v2/

  build:
    needs: test
    runs-on: ubuntu-latest
    permissions:
      contents: read
      packages: write
    
    strategy:
      matrix:
        service:
          - api-gateway-v2
          - module-1-preprocessing
          - module-2-extraction
          - module-3-semantic-mapping
          - module-4-validation-curation
    
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Docker Buildx
      uses: docker/setup-buildx-action@v2
    
    - name: Log in to Container Registry
      uses: docker/login-action@v2
      with:
        registry: ${{ env.REGISTRY }}
        username: ${{ github.actor }}
        password: ${{ secrets.GITHUB_TOKEN }}
    
    - name: Extract metadata
      id: meta
      uses: docker/metadata-action@v4
      with:
        images: ${{ env.REGISTRY }}/${{ env.IMAGE_NAME }}/${{ matrix.service }}
        tags: |
          type=ref,event=branch
          type=sha,prefix={{branch}}-
          type=semver,pattern={{version}}
          type=semver,pattern={{major}}.{{minor}}
    
    - name: Build and push
      uses: docker/build-push-action@v4
      with:
        context: ./microservices-v2/${{ matrix.service }}
        push: true
        tags: ${{ steps.meta.outputs.tags }}
        labels: ${{ steps.meta.outputs.labels }}
        cache-from: type=gha
        cache-to: type=gha,mode=max

  deploy:
    needs: build
    runs-on: ubuntu-latest
    if: github.ref == 'refs/heads/main'
    steps:
    - uses: actions/checkout@v3
    
    - name: Deploy to Kubernetes
      uses: azure/k8s-deploy@v4
      with:
        manifests: |
          microservices-v2/k8s/*.yaml
        images: |
          ${{ env.REGISTRY }}/${{ env.IMAGE_NAME }}/api-gateway-v2:${{ github.sha }}
          ${{ env.REGISTRY }}/${{ env.IMAGE_NAME }}/module-1-preprocessing:${{ github.sha }}
          ${{ env.REGISTRY }}/${{ env.IMAGE_NAME }}/module-2-extraction:${{ github.sha }}
          ${{ env.REGISTRY }}/${{ env.IMAGE_NAME }}/module-3-semantic-mapping:${{ github.sha }}
          ${{ env.REGISTRY }}/${{ env.IMAGE_NAME }}/module-4-validation-curation:${{ github.sha }}
"""

"""
CI/CD Pipeline para PDFXY V2
GitHub Actions workflow para CI/CD
"""

from pathlib import Path

github_actions_workflow = """name: PDFXY CI/CD Pipeline

on:
  push:
    branches: [ main, develop ]
  pull_request:
    branches: [ main ]

env:
  REGISTRY: ghcr.io
  IMAGE_NAME: ${{ github.repository }}

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: '3.9'
    
    - name: Install dependencies
      run: |
        python -m pip install --upgrade pip
        pip install -r microservices-v2/api-gateway-v2/requirements.txt
        pip install pytest pytest-asyncio
    
    - name: Run tests
      run: |
        pytest microservices-v2/tests/ -v
    
    - name: Run linting
      run: |
        pip install flake8 black
        flake8 microservices-v2/ --max-line-length=120
        black --check microservices-v2/

  build:
    needs: test
    runs-on: ubuntu-latest
    permissions:
      contents: read
      packages: write
    
    strategy:
      matrix:
        service:
          - api-gateway-v2
          - module-1-preprocessing
          - module-2-extraction
          - module-3-semantic-mapping
          - module-4-validation-curation
    
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Docker Buildx
      uses: docker/setup-buildx-action@v2
    
    - name: Log in to Container Registry
      uses: docker/login-action@v2
      with:
        registry: ${{ env.REGISTRY }}
        username: ${{ github.actor }}
        password: ${{ secrets.GITHUB_TOKEN }}
    
    - name: Extract metadata
      id: meta
      uses: docker/metadata-action@v4
      with:
        images: ${{ env.REGISTRY }}/${{ env.IMAGE_NAME }}/${{ matrix.service }}
        tags: |
          type=ref,event=branch
          type=sha,prefix={{branch}}-
          type=semver,pattern={{version}}
          type=semver,pattern={{major}}.{{minor}}
    
    - name: Build and push
      uses: docker/build-push-action@v4
      with:
        context: ./microservices-v2/${{ matrix.service }}
        push: true
        tags: ${{ steps.meta.outputs.tags }}
        labels: ${{ steps.meta.outputs.labels }}
        cache-from: type=gha
        cache-to: type=gha,mode=max

  deploy:
    needs: build
    runs-on: ubuntu-latest
    if: github.ref == 'refs/heads/main'
    steps:
    - uses: actions/checkout@v3
    
    - name: Deploy to Kubernetes
      uses: azure/k8s-deploy@v4
      with:
        manifests: |
          microservices-v2/k8s/*.yaml
        images: |
          ${{ env.REGISTRY }}/${{ env.IMAGE_NAME }}/api-gateway-v2:${{ github.sha }}
          ${{ env.REGISTRY }}/${{ env.IMAGE_NAME }}/module-1-preprocessing:${{ github.sha }}
          ${{ env.REGISTRY }}/${{ env.IMAGE_NAME }}/module-2-extraction:${{ github.sha }}
          ${{ env.REGISTRY }}/${{ env.IMAGE_NAME }}/module-3-semantic-mapping:${{ github.sha }}
          ${{ env.REGISTRY }}/${{ env.IMAGE_NAME }}/module-4-validation-curation:${{ github.sha }}
"""

# Criar diretório .github/workflows
workflows_dir = Path(".github/workflows")
workflows_dir.mkdir(parents=True, exist_ok=True)

# Salvar workflow
(workflows_dir / "ci-cd.yml").write_text(github_actions_workflow)

print("✅ CI/CD pipeline criado")
