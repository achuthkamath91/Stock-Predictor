# Google Stock Prediction Service

This repository contains a simple AI/ML-based Python service that predicts the next-day closing price for Google (GOOG) stock.  

The project demonstrates:

- Downloading historical stock data via `yfinance`.
- Training a basic machine learning model (Linear Regression) using `scikit-learn`.
- Packaging the trained model and exposing predictions through a FastAPI web service.

> ⚠️ This is a toy example intended for educational purposes only. Stock prices are inherently unpredictable and this model should **not** be used for real trading.

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## Usage

1. **Download data & train model**
   ```bash
   python data/download_data.py   # fetches GOOG data into data/
   python train_model.py          # trains and saves model to models/
   ```
2. **Run prediction service**
   ```bash
   uvicorn predict_service:app --reload
   ```
   Then open `http://localhost:8000/docs` for interactive Swagger UI.

3. **Example prediction**
   ```bash
   curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"recent_closes": [1400, 1420, 1410, 1435, 1440]}'
   ```

## Running tests

This repository includes a couple of simple `pytest` tests to verify the training pipeline and the API.

### Running the automated tests

```bash
# make sure your virtualenv is active
pip install pytest scikit-learn fastapi[all]  # these are already listed in requirements.txt
python -m pytest tests/        # or simply `pytest` from project root if pytest is on PATH
```

The `test_training` file will automatically download data and train a model; `test_service` exercises the `/health` and `/predict` endpoints using a dummy model.

### Manual endpoint testing

Once you've started the server with `uvicorn predict_service:app --reload`, you can check the REST API in a few ways:

- **Health check:**
  ```bash
  curl http://localhost:8000/health
  ```
  should return `{"status":"ok"}`.

- **Prediction request:**
  ```bash
  curl -X POST http://localhost:8000/predict \
       -H "Content-Type: application/json" \
       -d '{"recent_closes":[1400,1420,1410,1435,1440]}'
  ```
  returns a JSON object with `predicted_close`.

- **Interactive UI:** open http://localhost:8000/docs in your browser and use the Swagger interface.

These manual steps mirror what `tests/test_service.py` performs programmatically.

## Project Structure

```
├── data/                  # helper for downloading stock data
├── models/                # trained model artifacts
├── train_model.py         # training entrypoint
├── predict_service.py     # FastAPI application
├── requirements.txt
└── README.md
```

## Extensions

- Replace the linear regression with more complex models (LSTM, XGBoost, etc.)
- Add feature engineering (moving averages, volume, etc.)
- Deploy the service with Docker or a cloud provider

---
Created as a simple AI/ML example for Google stock prediction.
