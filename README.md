# FastAPI Linear Regression App

A simple machine learning API built with FastAPI, Scikit-Learn, and Docker.

## Features
- **Train**: Train a linear regression model with your own data.
- **Predict**: Make predictions using the trained model.
- **Visualize**: Generate a plot of the regression line.

## Quick Start (Docker)
The easiest way to run this application is using Docker:

```bash
docker run -p 8000:8000 likith117/fast-api:latest
```

Then visit [http://localhost:8000/docs](http://localhost:8000/docs) to use the interaction API documentation.

## Local Installation

1.  Clone the repository:
    ```bash
    git clone <your-repo-url>
    cd <repo-folder>
    ```

2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

3.  Run the app:
    ```bash
    uvicorn main:app --reload
    ```

## API Endpoints

### `POST /train`
Trains the model.
**Body:**
```json
{
  "X": [1.0, 2.0, 3.0],
  "y": [2.0, 4.0, 6.0]
}
```

### `POST /predict`
Predicts values.
**Body:**
```json
{
  "X": [10.0, 20.0]
}
```

### `GET /visualize`
Returns a PNG image of the regression plot.
