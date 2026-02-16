import requests
import json

BASE_URL = "http://127.0.0.1:8001"

def test_endpoints():
    print(f"Testing API at {BASE_URL}...\n")

    # 1. Root Endpoint
    try:
        response = requests.get(f"{BASE_URL}/")
        print(f"GET /: {response.status_code}")
        print(f"Response: {response.json()}\n")
    except Exception as e:
        print(f"Failed to connect to {BASE_URL}: {e}")
        return

    # 2. Train Endpoint
    train_data = {
        "X": [1.0, 2.0, 3.0, 4.0, 5.0],
        "y": [2.0, 4.0, 6.0, 8.0, 10.0]
    }
    print(f"POST /train with data: {train_data}")
    response = requests.post(f"{BASE_URL}/train", json=train_data)
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}\n")

    # 3. Predict Endpoint
    predict_data = {"X": [6.0, 7.0]}
    print(f"POST /predict with data: {predict_data}")
    response = requests.post(f"{BASE_URL}/predict", json=predict_data)
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}\n")

    # 4. Visualize Endpoint
    print("GET /visualize")
    response = requests.get(f"{BASE_URL}/visualize")
    print(f"Status: {response.status_code}")
    if response.status_code == 200:
        print("Response: <Binary Image Data received>")
        with open("plot.png", "wb") as f:
            f.write(response.content)
        print("Saved visualization to 'plot.png'\n")
    else:
        print(f"Response: {response.text}\n")

if __name__ == "__main__":
    test_endpoints()
