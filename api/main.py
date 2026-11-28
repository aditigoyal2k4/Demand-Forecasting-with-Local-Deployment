
import logging
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.predict import load_model, predict_sales


# ------------------------------------------
# 1. LOGGING CONFIGURATION
# ------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# ------------------------------------------
# 2. CREATE FASTAPI APPLICATION
# ------------------------------------------

app = FastAPI(
    title="Store Sales Prediction API",
    description="Predict store sales using LightGBM.",
    version="1.0.0"
)


# ------------------------------------------
# 3. LOAD MODEL
# ------------------------------------------

model, metadata = load_model()

MODEL_VERSION = metadata["model_version"]


# ------------------------------------------
# 4. REQUEST VALIDATION
# ------------------------------------------

class PredictionRequest(BaseModel):

    date: str

    store_nbr: int = Field(ge=1, le=54)

    family: str

    onpromotion: int = Field(ge=0)

    previous_sales: list[float] = Field(
        min_length=28,
        max_length=28
    )


# ------------------------------------------
# 5. HEALTH CHECK
# ------------------------------------------

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_version": MODEL_VERSION,
        "model_loaded": True
    }


# ------------------------------------------
# 6. SALES PREDICTION
# ------------------------------------------

@app.post("/predict")
def predict(request: PredictionRequest):

    start_time = time.perf_counter()

    try:

        # Generate prediction.
        result = predict_sales(
            model=model,
            metadata=metadata,
            date=request.date,
            store_nbr=request.store_nbr,
            family=request.family,
            onpromotion=request.onpromotion,
            previous_sales=request.previous_sales
        )

        latency = (
            time.perf_counter() - start_time
        ) * 1000

        # Log request information.
        logger.info(
            "Prediction request: input=%s latency_ms=%.2f model_version=%s",
            request.model_dump(),
            latency,
            MODEL_VERSION
        )

        return {
            "predicted_sales": round(result, 2),
            "model_version": MODEL_VERSION,
            "latency_ms": round(latency, 2)
        }

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except Exception:

        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal error."
        )
