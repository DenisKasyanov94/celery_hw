import cv2
import numpy as np
import os
import sys


def check_dnn_superres():
    """Проверяем наличие dnn_superres разными способами"""
    print("Поиск модуля dnn_superres...")

    # Способ 1: Прямой импорт
    try:
        from cv2 import dnn_superres
        print("✅ Найден: from cv2 import dnn_superres")
        return dnn_superres
    except ImportError:
        print("❌ Не найден: from cv2 import dnn_superres")

    # Способ 2: Через cv2.dnn_superres
    try:
        from cv2.dnn_superres import dnn_superres
        print("✅ Найден: from cv2.dnn_superres import dnn_superres")
        return dnn_superres
    except ImportError:
        print("❌ Не найден: from cv2.dnn_superres import dnn_superres")

    # Способ 3: Через cv2.dnn
    try:
        from cv2.dnn import dnn_superres
        print("✅ Найден: from cv2.dnn import dnn_superres")
        return dnn_superres
    except ImportError:
        print("❌ Не найден: from cv2.dnn import dnn_superres")

    # Способ 4: Ищем вручную
    try:
        dnn_superres = cv2.dnn_superres
        print("✅ Найден: cv2.dnn_superres")
        return dnn_superres
    except AttributeError:
        print("❌ Не найден: cv2.dnn_superres")

    return None


def test_opencv():
    """Тестирование OpenCV"""
    print("=" * 50)
    print("ТЕСТИРОВАНИЕ OPENCV И МОДЕЛИ")
    print("=" * 50)

    # 1. Проверяем версию OpenCV
    try:
        print(f"1. OpenCV версия: {cv2.__version__}")
        print("   ✅ OpenCV импортирован успешно")
    except Exception as e:
        print(f"   ❌ Ошибка OpenCV: {e}")
        return False

    # 2. Проверяем наличие dnn_superres
    print("2. Поиск модуля dnn_superres...")
    dnn_superres_module = check_dnn_superres()

    if dnn_superres_module is None:
        print("\n   ❌ dnn_superres не найден!")
        print("   💡 Решения:")
        print("   1. pip install opencv-contrib-python==4.10.0.84")
        print("   2. pip install opencv-contrib-python-headless==4.10.0.84")
        print("   3. Использовать Python 3.10-3.11 с opencv-contrib-python==4.6.0.66")
        return False
    else:
        print("   ✅ dnn_superres доступен")
        dnn_superres = dnn_superres_module

    # 3. Проверяем путь к модели
    model_path = "upscale/EDSR_x2.pb"
    print(f"3. Проверка модели:")
    print(f"   Путь: {model_path}")

    if not os.path.exists(model_path):
        print("   ❌ Модель не найдена!")
        print("   Текущая рабочая директория:", os.getcwd())
        print("   Содержимое папки upscale/:")
        if os.path.exists("upscale"):
            for f in os.listdir("upscale"):
                print(f"     - {f}")
        else:
            print("     папка не существует")
        return False
    else:
        print(f"   ✅ Модель найдена ({os.path.getsize(model_path) / 1024 / 1024:.2f} MB)")

    # 4. Проверяем тестовое изображение
    test_image = "upscale/lama_300px.png"
    print(f"4. Проверка тестового изображения:")
    print(f"   Путь: {test_image}")

    if not os.path.exists(test_image):
        print("   ❌ Изображение не найдено!")
        return False
    else:
        print(f"   ✅ Изображение найдено ({os.path.getsize(test_image) / 1024:.2f} KB)")

    # 5. Пробуем загрузить и обработать
    print("5. Тестирование загрузки модели...")
    try:
        scaler = dnn_superres.DnnSuperResImpl_create()
        scaler.readModel(model_path)
        scaler.setModel("edsr", 2)
        print("   ✅ Модель загружена в память")

        # Читаем изображение
        image = cv2.imread(test_image)
        if image is None:
            print("   ❌ Не удалось прочитать изображение")
            return False

        print(f"   ✅ Изображение прочитано: {image.shape}")

        # Апскейлинг
        print("   Выполняем апскейлинг...")
        result = scaler.upsample(image)
        print(f"   ✅ Апскейлинг выполнен: {image.shape} -> {result.shape}")

        # Проверяем результат
        if result.shape[0] == image.shape[0] * 2 and result.shape[1] == image.shape[1] * 2:
            print("   ✅ Размеры верны (x2 увеличение)")
        else:
            print(f"   ⚠️  Неожиданные размеры: ожидалось x2, получили: {result.shape[0] / image.shape[0]:.1f}x")

        # Сохраняем результат для проверки
        output_path = "test_output.png"
        cv2.imwrite(output_path, result)
        if os.path.exists(output_path):
            print(f"   ✅ Результат сохранен: {output_path}")
            print(f"   Размер файла: {os.path.getsize(output_path) / 1024:.2f} KB")
        else:
            print("   ❌ Не удалось сохранить результат")

        return True

    except Exception as e:
        print(f"   ❌ Ошибка при обработке: {e}")
        import traceback
        print("   Трассировка:")
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print(f"Python версия: {sys.version.split()[0]}")
    print(f"Текущая директория: {os.getcwd()}")
    print()

    # Тестируем OpenCV и модель
    opencv_ok = test_opencv()

    print("\n" + "=" * 50)
    print("ИТОГ:")
    if opencv_ok:
        print("✅ ВСЕ ТЕСТЫ ПРОЙДЕНЫ УСПЕШНО!")
        print("   Система готова к работе.")
    else:
        print("❌ ЕСТЬ ПРОБЛЕМЫ")
        print("   - Проблемы с OpenCV/моделью")

    print("=" * 50)

    # Ждем нажатия Enter перед выходом
    if sys.platform == "win32":
        input("\nНажмите Enter для выхода...")