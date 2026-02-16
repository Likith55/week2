from fastapi.testclient import TestClient
from main import app
import numpy as np
import pytest

client = TestClient(app)

def test_train_predict_flow():
    # 1. Test Model Not Trained
    response = client.post("/predict", json={"X": [1.0]})
    assert response.status_code == 400
    assert response.json()["detail"] == "Model is not trained yet. Call /train first."

    # 2. Train Model
    X = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [2.0, 4.0, 6.0, 8.0, 10.0] # y = 2x
    response = client.post("/train", json={"X": X, "y": y})
    assert response.status_code == 200
    data = response.json()
    assert data["message"] == "Model trained successfully"
    # Allow small floating point error
    assert abs(data["coef"] - 2.0) < 0.001
    assert abs(data["intercept"] - 0.0) < 0.001

    # 3. Predict
    response = client.post("/predict", json={"X": [6.0]})
    assert response.status_code == 200
    assert abs(response.json()["predictions"][0] - 12.0) < 0.001

    # 4. Visualize
    response = client.get("/visualize")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert len(response.content) > 0

if __name__ == "__main__":
    # Manually run if pytest is not used directly
    try:
        test_train_predict_flow()
        print("All tests passed!")
    except AssertionError as e:
        print(f"Test failed: {e}")
    except Exception as e:
        print(f"An error occurred: {e}")
