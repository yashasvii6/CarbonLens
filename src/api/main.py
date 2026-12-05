"""CarbonLens API.  Run locally:  uvicorn src.api.main:app --reload"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.api.predictor import load_artifact, predict_line

app = FastAPI(
    title="CarbonLens API",
    description="Estimate emissions (kg CO2e) of an SAP-style purchase-order line. "
    "Trained on SYNTHETIC data; for demonstration only.",
    version="0.1.0",
)


class POLine(BaseModel):
    MATKL: str = Field(examples=["STEEL"], description="Material group")
    MEINS: str = Field(examples=["KG"], description="Unit of measure")
    MENGE: float = Field(gt=0, examples=[500], description="Quantity")
    NETPR: float = Field(gt=0, examples=[75.0], description="Net price per unit (INR)")
    LAND1: str = Field(examples=["IN"], description="Vendor country code")
    WERKS: str = Field(examples=["1000"], description="Plant")
    month: int = Field(ge=1, le=12, examples=[6], description="Month of the PO")


@app.get("/health")
def health():
    try:
        artifact = load_artifact()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return {"status": "ok", "model": artifact["model_name"]}


@app.post("/predict")
def predict(line: POLine):
    try:
        return predict_line(line.model_dump())
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
