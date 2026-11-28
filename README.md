# Store Sales Time Series Forecasting

## Project Overview

This project forecasts daily sales for different stores and product families using historical sales data from the Kaggle Store Sales - Time Series Forecasting competition.

A seasonal naive forecasting model is used as the baseline. A LightGBM machine learning model is developed using historical sales, lag features, rolling averages and calendar features.

The project also provides a FastAPI prediction service that runs locally using Docker.

## Technology Stack

- Python 3.14
- Pandas and NumPy
- LightGBM
- Scikit-learn
- FastAPI
- Docker and Docker Compose
- Pytest
- GitHub Actions

## Model Performance

The model was evaluated using the final 16 days of the training dataset.

| Metric | Baseline | LightGBM |
|---|---:|---:|
| RMSLE | 0.6170 | 0.4333 |
| Top 10 Family WAPE | 19.68% | 15.03% |

The LightGBM model improves both evaluation metrics compared with the baseline.

## Project Structure

```text
salecode.ai/
│
├── api/
│   └── main.py
│
├── src/
│   ├── train.py
│   ├── predict.py
│   └── validation.py
│
├── models/
│   ├── model_v1/
│   └── model_v2/
│
├── data/
│   └── Kaggle dataset files
│
├── tests/
│   ├── test_api.py
│   └── test_features.py
│
├── .github/workflows/
│   └── ci.yml
│
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── requirements.txt
├── .env.example
└── README.md
```

## Running the API with Docker

Docker is the recommended way to run the prediction API.

1. Clone the repository:

```bash
git clone https://github.com/aditigoyal2k4/Demand-Forecasting-with-Local-Deployment.git
cd salecode.ai
```

2. Build and start the API:

```bash
docker compose up --build -d
```

The API will be available at:

- API: http://localhost:8000
- API documentation: http://localhost:8000/docs
- Health check: http://localhost:8000/health

The default model version is `model_v1`.

## Selecting a Model Version

To use another trained model, specify its version:

```bash
docker compose down
MODEL_VERSION=model_v2 docker compose up --build -d
```

Check the loaded version:

```bash
curl http://localhost:8000/health
```

The API response includes the active model version.

## Prediction API

### GET /health

Checks whether the API and model are running.

### POST /predict

Accepts the following inputs:

- `date`: Forecast date
- `store_nbr`: Store number
- `family`: Product family
- `onpromotion`: Number of products on promotion
- `previous_sales`: Exactly 28 previous daily sales values, ordered from oldest to newest

Example request:

```json
{
  "date": "2017-08-16",
  "store_nbr": 1,
  "family": "GROCERY I",
  "onpromotion": 0,
  "previous_sales": [
    100, 110, 105, 120, 115, 125, 130,
    100, 110, 105, 120, 115, 125, 130,
    100, 110, 105, 120, 115, 125, 130,
    100, 110, 105, 120, 115, 125, 130
  ]
}
```

Example response:

```json
{
  "predicted_sales": 105.68,
  "model_version": "model_v2",
  "latency_ms": 2.48
}
```

## Model Training and Retraining

Download the Kaggle dataset first. Kaggle CLI credentials must be configured.

```bash
make data
```

Train the model:

```bash
make train
```

Evaluate the saved model:

```bash
make evaluate
```

Retrain using a specified cutoff date:

```bash
make retrain CUTOFF=2017-07-30
```

Each retraining operation creates a new versioned model directory containing the trained model, metadata, feature importance and validation predictions.

After retraining, select the new version using `MODEL_VERSION` and restart the Docker container.

## Testing

Run the automated tests:

```bash
make test
```

The tests cover:

- API health endpoint
- Successful predictions
- Invalid store numbers
- Unknown product families
- Prevention of future data leakage in historical features

## Continuous Integration

GitHub Actions automatically installs dependencies and runs the pytest test suite on pushes and pull requests targeting the `main` or `master` branches.

## Logging

The API logs prediction request inputs, prediction latency and the model version used for each request.

## Dataset

Dataset: [Kaggle - Store Sales: Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)

The dataset is not included in the repository. Download it using the Kaggle CLI before retraining.

## AI Assistance

AI tools were used for coding assistance, debugging, explanations and documentation preparation. The implementation and testing were carried out locally.
