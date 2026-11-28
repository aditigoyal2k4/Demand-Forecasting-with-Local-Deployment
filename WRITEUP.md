# Store Sales Forecasting – Technical Write-up

## 1. Problem Statement

The objective of this project is to forecast daily sales for each store and product family using historical retail sales data. The solution predicts future sales and provides a locally deployable prediction API.

The project uses the Kaggle Store Sales - Time Series Forecasting dataset, which contains historical sales information from stores in Ecuador.

## 2. Exploratory Data Analysis

The dataset contains approximately 3 million records, covering 54 stores and 33 product families.

The following patterns were observed:

- **Weekly seasonality:** Sunday and Saturday generally have the highest sales, while Thursday has comparatively lower sales.
- **Promotional impact:** Rows with promotions have substantially higher average sales than rows without promotions.
- **Family-wise differences:** Grocery I, Beverages and Produce contribute significantly to total sales.
- **Low-selling families:** Categories such as Books and Home Appliances have very low sales, making their forecasts more difficult.
- **Demand variation:** Sales fluctuate across dates and product families, indicating that historical patterns alone may not explain every demand change.

## 3. Modelling Approach

### Baseline Model

A seasonal naive forecasting method was implemented.

The prediction for a given day is the actual sales from the same day of the previous week:

\[
\hat{y}_t = y_{t-7}
\]

### LightGBM Model

A LightGBM regression model was trained using the following features:

- Store number and product family
- Promotion count
- Day, month, year and day of the week
- Sales lag features: 7, 14 and 28 days
- Rolling average sales over 7 and 28 days

The target variable was transformed using `log1p` to handle the skewed sales distribution.

### Validation Strategy

A chronological validation split was used instead of random splitting.

- Training cutoff: 30 July 2017
- Validation period: 31 July 2017 to 15 August 2017
- Validation duration: 16 days

During validation, predictions were generated recursively. Actual sales from the validation period were not used to generate subsequent predictions.

## 4. Evaluation Results

The baseline and LightGBM models were evaluated using RMSLE and WAPE for the top 10 product families.

| Metric | Baseline | LightGBM |
|---|---:|---:|
| RMSLE | 0.6170 | 0.4333 |
| Top 10 Family WAPE | 19.68% | 15.03% |

The LightGBM model reduced RMSLE by approximately 29.8% compared with the baseline. It also reduced WAPE by approximately 4.65 percentage points.

### Feature Importance

The most influential features were:

1. Rolling mean over 7 days
2. Day of the month
3. Product family
4. Day of the week
5. Month

These results indicate that recent sales trends and calendar patterns are important for forecasting.

### Model Limitations

Two observed failure cases were:

1. **Unusual demand fluctuations:** The highest daily WAPE was approximately 30.32% on 12 August 2017. The model struggled on some dates with larger differences between actual and predicted sales.
2. **Low-selling families:** Books had a WAPE of approximately 1900.09%. Very small actual sales values can cause percentage-based errors to become extremely large.

## 5. DevOps and Deployment

The application was packaged for local CPU-based deployment using Docker and Docker Compose.

The implementation includes:

- A reproducible Python environment with pinned dependencies.
- Separate scripts for model training and prediction.
- A Makefile for setup, data download, training, evaluation, testing and retraining.
- Versioned model artifacts containing model files, metadata, evaluation metrics and feature importance.
- A FastAPI service with `/health` and `/predict` endpoints.
- Input validation and useful error responses.
- Pytest tests for API behaviour and prevention of future data leakage.
- GitHub Actions workflow for automated testing.
- Request logging containing inputs, latency and model version.

### Model Retraining and Versioning

The command:

```bash
make retrain CUTOFF=2017-07-30
```

creates a new model version instead of overwriting the previous one.

The API supports model selection through the `MODEL_VERSION` environment variable. A newly trained model can be loaded by restarting the Docker container with the selected version.

## 6. Conclusion

The LightGBM model outperformed the seasonal naive baseline on both evaluation metrics. Historical sales, rolling averages and calendar features provided useful forecasting information.

The project also demonstrates a complete local machine learning deployment workflow, including model versioning, API serving, automated testing, request logging and retraining.

The solution is designed to run on a CPU-based laptop without requiring cloud infrastructure or paid services.

## 7. AI Assistance

AI tools were used for coding assistance, debugging, explanations and documentation. The project was implemented and tested locally.
