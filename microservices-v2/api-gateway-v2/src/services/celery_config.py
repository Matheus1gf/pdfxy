"""
Configuração Celery para PDFXY V2
Processamento assíncrono mais robusto com Celery
"""

from celery import Celery
import os
from kombu import Queue

# Configuração do Celery
CELERY_BROKER_URL = os.getenv('CELERY_BROKER_URL', 'redis://localhost:6379/0')
CELERY_RESULT_BACKEND = os.getenv('CELERY_RESULT_BACKEND', 'redis://localhost:6379/0')

# Criar aplicação Celery
celery_app = Celery('pdfxy_v2')

# Configuração
celery_app.conf.update(
    broker_url=CELERY_BROKER_URL,
    result_backend=CELERY_RESULT_BACKEND,
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',
    timezone='UTC',
    enable_utc=True,
    task_track_started=True,
    task_time_limit=300,  # 5 minutos
    task_soft_time_limit=240,  # 4 minutos
    worker_prefetch_multiplier=1,
    task_acks_late=True,
    worker_disable_rate_limits=False,
    task_routes={
        'pdfxy_v2.tasks.process_pdf': {'queue': 'pdfxy_processing'},
        'pdfxy_v2.tasks.preprocess_pdf': {'queue': 'pdfxy_preprocessing'},
        'pdfxy_v2.tasks.extract_fields': {'queue': 'pdfxy_extraction'},
        'pdfxy_v2.tasks.map_semantic': {'queue': 'pdfxy_semantic'},
        'pdfxy_v2.tasks.validate_curate': {'queue': 'pdfxy_validation'},
    },
    task_default_queue='pdfxy_default',
    task_queues=(
        Queue('pdfxy_default'),
        Queue('pdfxy_processing'),
        Queue('pdfxy_preprocessing'),
        Queue('pdfxy_extraction'),
        Queue('pdfxy_semantic'),
        Queue('pdfxy_validation'),
    ),
    beat_schedule={
        'cleanup-old-results': {
            'task': 'pdfxy_v2.tasks.cleanup_old_results',
            'schedule': 3600.0,  # A cada hora
        },
        'health-check': {
            'task': 'pdfxy_v2.tasks.health_check_services',
            'schedule': 60.0,  # A cada minuto
        },
    },
)

# Configuração de logging
celery_app.conf.update(
    worker_log_format='[%(asctime)s: %(levelname)s/%(processName)s] %(message)s',
    worker_task_log_format='[%(asctime)s: %(levelname)s/%(processName)s][%(task_name)s(%(task_id)s)] %(message)s',
)

# Importar tarefas
from .tasks import (
    process_pdf,
    preprocess_pdf,
    extract_fields,
    map_semantic,
    validate_curate,
    cleanup_old_results,
    health_check_services
)
