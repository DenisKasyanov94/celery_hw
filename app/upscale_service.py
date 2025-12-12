import cv2
import numpy as np
import os
import logging
from cv2 import dnn_superres

logger = logging.getLogger(__name__)


class UpscaleService:
    """
    Сервис для апскейлинга изображений с однократной загрузкой модели
    """
    _instance = None
    _scaler = None
    _model_loaded = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(UpscaleService, cls).__new__(cls)
        return cls._instance

    def __init__(self, model_path=None):
        if not self._model_loaded:
            if model_path is None:
                # Путь к модели из папки upscale
                current_dir = os.path.dirname(os.path.abspath(__file__))
                root_dir = os.path.dirname(current_dir)
                model_path = os.path.join(root_dir, 'upscale', 'EDSR_x2.pb')

            try:
                logger.info(f"Загрузка модели из: {model_path}")

                if not os.path.exists(model_path):
                    raise FileNotFoundError(f"Модель не найдена по пути: {model_path}")

                self._scaler = dnn_superres.DnnSuperResImpl_create()
                self._scaler.readModel(model_path)
                self._scaler.setModel("edsr", 2)
                self._model_loaded = True
                logger.info("Модель загружена успешно")
            except Exception as e:
                logger.error(f"Ошибка загрузки модели: {e}")
                raise

    def upscale_image(self, image_bytes: bytes) -> bytes:
        """
        Апскейлинг изображения из байтов в байты
        """
        if not self._model_loaded:
            raise RuntimeError("Модель не загружена")

        try:
            # Конвертируем байты в numpy array
            nparr = np.frombuffer(image_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if image is None:
                raise ValueError("Не удалось декодировать изображение")

            # Апскейлинг
            result = self._scaler.upsample(image)

            # Кодируем результат в байты
            success, encoded_image = cv2.imencode('.png', result)
            if not success:
                raise ValueError("Не удалось закодировать изображение")

            return encoded_image.tobytes()

        except Exception as e:
            logger.error(f"Ошибка при апскейлинге: {e}")
            raise