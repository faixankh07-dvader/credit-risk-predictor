"""FastAPI service.

    uvicorn api.main:app --reload        (from the repository root)
    interactive docs: http://127.0.0.1:8000/docs
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse

from api.schemas import PredictRequest, PredictResponse
from api.service import ModelService


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = ModelService.from_env()      # the model is loaded once, at startup
    yield


APP_KWARGS = dict(
    title="Credit Default Risk API",
    description="Estimates the probability that a credit card customer defaults next month. "
                "Learning project, not a lending tool.",
    version="0.1.0",
    lifespan=lifespan,
)

# FastAPI 0.142 and newer record OpenTelemetry traces, metrics and logs by default. This project does
# not use them, so they are switched off (this also avoids version clashes with opentelemetry packages).
TELEMETRY_OFF = {"tracing": False, "metrics": False, "logs": False,
                 "operation_spans": False, "auto_configure": False}
try:
    app = FastAPI(**APP_KWARGS, telemetry=TELEMETRY_OFF)
except TypeError:            # older FastAPI versions have no `telemetry` argument
    app = FastAPI(**APP_KWARGS)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": app.state.service is not None}


@app.get("/model-info")
def model_info():
    return app.state.service.info()


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    try:
        return app.state.service.predict_one(req.to_features(), explain=req.explain)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
