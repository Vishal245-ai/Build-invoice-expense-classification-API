from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, examples=["AWS monthly cloud hosting bill"])


class PredictResponse(BaseModel):
    category: str
    confidence: float
