from celery import Celery
import os
from dotenv import load_dotenv

load_dotenv()


def make_celery():
    redis_url = os.getenv('REDIS_URL', 'redis://localhost:6379/0')

    celery = Celery(
        'upscale_service',
        broker=redis_url,
        backend=redis_url,
        include=['app.tasks']
    )

    celery.conf.update(
        task_serializer='json',
        accept_content=['json'],
        result_serializer='json',
        timezone='Europe/Moscow',
        enable_utc=True,
        task_track_started=True,
        task_time_limit=30 * 60,
        worker_prefetch_multiplier=1,
        task_always_eager=False,
    )

    return celery


celery_app = make_celery()