from flask import Flask, request, jsonify, send_file
from app.celery_app import celery_app
from app.tasks import upscale_task
import io
import logging
from functools import lru_cache

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# Простое in-memory хранилище
_image_cache = {}
logger = logging.getLogger(__name__)


@app.route('/upscale', methods=['POST'])
def upscale_image():
    """
    Принимает изображение, запускает задачу Celery
    """
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    allowed_extensions = {'png', 'jpg', 'jpeg', 'bmp'}
    if '.' not in file.filename or file.filename.rsplit('.', 1)[1].lower() not in allowed_extensions:
        return jsonify({'error': 'Invalid file format'}), 400

    try:
        image_bytes = file.read()
        if len(image_bytes) == 0:
            return jsonify({'error': 'Empty file'}), 400

        task = upscale_task.delay(image_bytes, file.filename)

        return jsonify({
            'task_id': task.id,
            'message': 'Task started successfully'
        }), 202

    except Exception as e:
        logger.error(f"Error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/tasks/<task_id>', methods=['GET'])
def get_task_status(task_id):
    """
    Возвращает статус задачи
    """
    try:
        task = celery_app.AsyncResult(task_id)

        response = {
            'task_id': task_id,
            'state': task.state,
        }

        if task.state == 'SUCCESS':
            result = task.result
            if result['status'] == 'SUCCESS':
                filename = result['filename']
                image_bytes = bytes.fromhex(result['data'])
                _image_cache[filename] = image_bytes

                response.update({
                    'result': {
                        'filename': filename,
                        'download_url': f'/processed/{filename}'
                    }
                })
            else:
                response['error'] = result.get('error', 'Unknown error')
        elif task.state == 'FAILURE':
            response['error'] = str(task.info)

        return jsonify(response)

    except Exception as e:
        logger.error(f"Error getting task status: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/processed/<filename>', methods=['GET'])
def get_processed_image(filename):
    """
    Возвращает обработанное изображение
    """
    try:
        if filename not in _image_cache:
            return jsonify({'error': 'File not found or expired'}), 404

        image_bytes = _image_cache[filename]

        return send_file(
            io.BytesIO(image_bytes),
            mimetype='image/png',
            as_attachment=True,
            download_name=filename
        )

    except Exception as e:
        logger.error(f"Error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy'}), 200