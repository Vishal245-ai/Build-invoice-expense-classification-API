from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, HTTPException

from app.model import InvoiceClassifier, ModelLoadError, PredictionError
from app.schemas import ErrorResponse, PredictRequest, PredictResponse

logger = logging.getLogger(__name__)

classifier = InvoiceClassifier()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        classifier.load()
    except ModelLoadError:
        logger.exception("Model could not be loaded during startup.")
    yield


app = FastAPI(
    title="Invoice Expense Classification API",
    description="Classifies invoice text into expense categories.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post(
    "/predict",
    response_model=PredictResponse,
    responses={
        422: {"model": ErrorResponse, "description": "Invalid request body"},
        503: {"model": ErrorResponse, "description": "Model is unavailable"},
        500: {"model": ErrorResponse, "description": "Prediction failed"},
    },
)
def predict(request: PredictRequest) -> PredictResponse:
    try:
        category, confidence = classifier.predict(request.text)
        return PredictResponse(category=category, confidence=confidence)
    except ModelLoadError as exc:
        logger.exception("Prediction requested while model is unavailable.")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except PredictionError as exc:
        logger.exception("Prediction failed.")
        raise HTTPException(status_code=500, detail="Prediction failed.") from exc
