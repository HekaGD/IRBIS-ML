"""Surrogate térmico didáctico. No es un controlador ni un instrumento calibrado."""
import json
import math
from pathlib import Path
from typing import Annotated
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict

MODEL = json.loads(Path(__file__).with_name("modelo.json").read_text(encoding="utf-8"))
app = FastAPI(title="IRBIS ML - modelo termico", version=MODEL["version"])

class Entrada(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    power_w: Annotated[float, Field(ge=0, le=10)]
    ambient_c: Annotated[float, Field(ge=0, le=40)]

class Salida(BaseModel):
    temperature_k: float
    model_version: str

@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL["version"]}

@app.post("/v1/predict", response_model=Salida)
def predict(request: Entrada):
    x = [request.power_w, request.ambient_c]
    if not all(math.isfinite(v) for v in x):
        raise HTTPException(status_code=422, detail="Valores no finitos")
    z = [(v-m)/s for v,m,s in zip(x,MODEL["mean"],MODEL["scale"])]
    prediction = MODEL["intercept_k"] + sum(w*v for w,v in zip(MODEL["weights_k"],z))
    return Salida(temperature_k=prediction, model_version=MODEL["version"])
