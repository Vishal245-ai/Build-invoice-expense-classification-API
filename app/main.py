from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.model import InvoiceClassifier
from app.schemas import PredictRequest, PredictResponse

classifier = InvoiceClassifier()


@asynccontextmanager
async def lifespan(app: FastAPI):
    classifier.load()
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


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    category, confidence = classifier.predict(request.text)
    return PredictResponse(category=category, confidence=confidence)
