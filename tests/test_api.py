import pytest
import requests
import time

BASE_URL = "http://localhost:5000"


def test_health():
    response = requests.get(f"{BASE_URL}/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_upload_and_process():
    with open("upscale/lama_300px.png", "rb") as f:
        files = {"image": f}
        response = requests.post(f"{BASE_URL}/upscale", files=files)

    assert response.status_code == 202
    task_id = response.json()["task_id"]

    # Wait for task completion
    for _ in range(10):
        response = requests.get(f"{BASE_URL}/tasks/{task_id}")
        data = response.json()

        if data["state"] == "SUCCESS":
            filename = data["result"]["filename"]
            download_url = data["result"]["download_url"]

            # Download file
            response = requests.get(f"{BASE_URL}{download_url}")
            assert response.status_code == 200
            assert "image/png" in response.headers["Content-Type"]
            return

        time.sleep(2)

    assert False, "Task didn't complete in time"


if __name__ == "__main__":
    test_health()
    print("Health test passed!")
    test_upload_and_process()
    print("Upload and process test passed!")