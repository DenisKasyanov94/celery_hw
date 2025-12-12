from app.celery_app import celery_app
from app.upscale_service import UpscaleService
import logging
import hashlib
import time

logger = logging.getLogger(__name__)

# Инициализируем сервис один раз
upscale_service = UpscaleService()


@celery_app.task(bind=True, name='upscale_task')
def upscale_task(self, image_bytes: bytes, filename: str):
    """
    Celery задача для апскейлинга изображения
    """
    try:
        logger.info(f"Начало обработки файла: {filename}")
        self.update_state(state='PROCESSING')

        # Выполняем апскейлинг
        result_bytes = upscale_service.upscale_image(image_bytes)

        # Генерируем уникальное имя файла
        timestamp = int(time.time())
        hash_name = hashlib.md5(filename.encode() + str(timestamp).encode()).hexdigest()[:8]
        result_filename = f"processed_{hash_name}.png"

        logger.info(f"Файл обработан: {filename} -> {result_filename}")

        return {
            'status': 'SUCCESS',
            'filename': result_filename,
            'data': result_bytes.hex()  # Сохраняем как hex строку
        }

    except Exception as e:
        logger.error(f"Ошибка в задаче апскейлинга: {e}")
        return {
            'status': 'FAILURE',
            'error': str(e)
        }