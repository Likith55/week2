from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sklearn.linear_model import LinearRegression
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import io
from fastapi.responses import StreamingResponse

# Use non-interactive backend for matplotlib
matplotlib.use('Agg')

app = FastAPI(title="Linear Regression API")

@app.get("/")
def read_root():
    return {
        "message": "Welcome to the Linear Regression API",
        "instructions": "Go to /docs to use the Swagger UI for training and prediction.",
        "endpoints": [
            "/train (POST)",
            "/predict (POST)",
            "/visualize (GET)"
        ]
    }

# Global model storage
model = LinearRegression()
is_trained = False
X_train = np.array([])
y_train = np.array([])

# Pydantic Models
class TrainRequest(BaseModel):
    X: list[float]
    y: list[float]

class TrainResponse(BaseModel):
    message: str
    coef: float
    intercept: float

class PredictionRequest(BaseModel):
    X: list[float]

class PredictionResponse(BaseModel):
    predictions: list[float]

@app.post("/train", response_model=TrainResponse)
def train_model(data: TrainRequest):
    global model, is_trained, X_train, y_train
    
    if len(data.X) != len(data.y):
        raise HTTPException(status_code=400, detail="X and y must have the same length")
    
    # Reshape for sklearn (needs 2D array for features)
    X_input = np.array(data.X).reshape(-1, 1)
    y_input = np.array(data.y)
    
    model.fit(X_input, y_input)
    is_trained = True
    X_train = X_input
    y_train = y_input
    
    return {
        "message": "Model trained successfully",
        "coef": float(model.coef_[0]),
        "intercept": float(model.intercept_)
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(data: PredictionRequest):
    global model, is_trained
    
    if not is_trained:
        raise HTTPException(status_code=400, detail="Model is not trained yet. Call /train first.")
    
    X_input = np.array(data.X).reshape(-1, 1)
    predictions = model.predict(X_input)
    
    return {"predictions": predictions.tolist()}

@app.get("/visualize")
def visualize():
    global is_trained, X_train, y_train, model
    
    if not is_trained:
        raise HTTPException(status_code=400, detail="Model is not trained yet. Call /train first.")
    
    
    # Use Object-Oriented API for thread safety
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111)
    
    ax.scatter(X_train, y_train, color='blue', label='Data Points')
    
    # Plot regression line
    X_range = np.linspace(X_train.min(), X_train.max(), 100).reshape(-1, 1)
    y_pred = model.predict(X_range)
    ax.plot(X_range, y_pred, color='red', linewidth=2, label='Regression Line')
    
    ax.set_title('Linear Regression Model')
    ax.set_xlabel('X')
    ax.set_ylabel('y')
    ax.legend()
    ax.grid(True)
    
    # Save plot to a bytes buffer
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    buf.seek(0)
    plt.close(fig)
    
    return StreamingResponse(buf, media_type="image/png")
