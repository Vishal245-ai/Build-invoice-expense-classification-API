# Invoice Expense Classification API

Simple FastAPI service that classifies invoice text into expense categories using a TF-IDF + Logistic Regression model.

## Supported Categories

- Logistics
- Office Supplies
- Cloud/Software
- Utilities
- Travel
- Inventory

## Project Structure

```text
app/
  main.py             # FastAPI app and routes
  model.py            # Model loading and prediction helper
  preprocessing.py    # Text cleaning
  schemas.py          # Request/response schemas
data/
  invoices.csv            # Small sample training data
  invoices_augmented.csv  # Expanded training data used by train.py
models/               # Generated model files
tests/
  test_api.py         # API tests
train.py              # Training script
Dockerfile            # Container setup
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python train.py
```

## Run API

```bash
uvicorn app.main:app --reload
```

The API will run at `http://127.0.0.1:8000`.

## Prediction Endpoint

`POST /predict`

Request:

```json
{
  "text": "AWS monthly cloud hosting bill"
}
```

Response:

```json
{
  "category": "Cloud/Software",
  "confidence": 0.62
}
```

Possible error responses:

- `422` for invalid input, such as missing, blank, or too-long `text`
- `503` when the trained model is unavailable
- `500` when an unexpected prediction error occurs

Example using curl:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d "{\"text\":\"Blue Dart courier charges for warehouse delivery\"}"
```

## Run Tests

```bash
pytest
```

## Docker

```bash
docker build -t invoice-classifier .
docker run -p 8000:8000 invoice-classifier
```

Then call:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d "{\"text\":\"AWS monthly cloud hosting bill\"}"
```

## Model

The training script reads `data/invoices_augmented.csv`, applies simple text normalization, trains a TF-IDF + Logistic Regression pipeline, prints a validation report, and saves the model to `models/invoice_classifier.joblib`.
