"""
api_unified.py  —  single FastAPI service for both Model B and Model C
========================================================================

Run ONE command, get BOTH models:
    uvicorn api_unified:app --reload --port 8001

Model B endpoints (NH3-free recipe, Dominguez Bucio 2017):
    GET  /b/health
    POST /b/predict
    POST /b/predict/batch
    GET  /b/model-info

Model C endpoints (Zhai et al. 2026 recipe):
    GET  /c/health
    POST /c/predict
    POST /c/predict/batch
    GET  /c/model-info

Shared:
    GET  /health       checks BOTH models in one call
    GET  /             redirects to /docs
    GET  /docs         interactive Swagger UI for ALL endpoints

For Unity — recipe toggle just switches the URL prefix:
    Model B  ->  http://localhost:8001/b/predict
    Model C  ->  http://localhost:8001/c/predict

Everything else (JSON shape, response keys) stays the same.
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from typing import List
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse, JSONResponse
from pydantic import BaseModel, Field

from model_b import VFABModelB
from model_c import VFABModelC

# ----------------------------------------------------------------------------
#  Load both models once at startup
# ----------------------------------------------------------------------------
try:
    MODEL_B = VFABModelB()
    MODEL_B_OK = True
    MODEL_B_ERR = None
except Exception as e:
    MODEL_B = None
    MODEL_B_OK = False
    MODEL_B_ERR = str(e)

try:
    MODEL_C = VFABModelC()
    MODEL_C_OK = True
    MODEL_C_ERR = None
except Exception as e:
    MODEL_C = None
    MODEL_C_OK = False
    MODEL_C_ERR = str(e)


# ----------------------------------------------------------------------------
#  Schemas — Model B
# ----------------------------------------------------------------------------
class RecipeB(BaseModel):
    """NH3-free PECVD recipe — 5 inputs (Dominguez Bucio 2017)."""
    SiH4_flow_sccm: float = Field(..., example=2.5,  description="silane flow (sccm), 1.5-3.6")
    N2_flow_sccm:   float = Field(..., example=800,  description="nitrogen flow (sccm), 650-980")
    rf_power_W:     float = Field(..., example=60,   description="RF power (W), 20-100")
    pressure_mTorr: float = Field(..., example=800,  description="chamber pressure (mTorr), 650-1000")
    dep_time_s:     float = Field(..., example=300,  description="deposition time (s), 30-1800")


class UnitsB(BaseModel):
    dep_rate_nm_per_min:     str
    film_thickness_nm:       str
    non_uniformity_pct:      str
    surface_roughness_Ra_nm: str
    surface_roughness_Rq_nm: str
    surface_roughness_Rz_nm: str


class PredictionB(BaseModel):
    dep_rate_nm_per_min:     float
    film_thickness_nm:       float
    non_uniformity_pct:      float
    surface_roughness_Ra_nm: float
    surface_roughness_Rq_nm: float
    surface_roughness_Rz_nm: float
    roughness_note:          str
    units:                   UnitsB
    in_range:                bool
    warnings:                List[str]
    model_version:           str


class BatchRequestB(BaseModel):
    recipes: List[RecipeB]


# ----------------------------------------------------------------------------
#  Schemas — Model C
# ----------------------------------------------------------------------------
class RecipeC(BaseModel):
    """Standard PECVD recipe — 8 inputs (Zhai et al. 2026)."""
    Pressure:  float = Field(..., example=1352, description="chamber pressure (mTorr), 1000-1705")
    Power:     float = Field(..., example=1361, description="RF power (W), 1100-1650")
    Spacing:   float = Field(..., example=880,  description="electrode spacing (mil), 700-1060")
    Depo_time: float = Field(..., example=220,  description="deposition time (s), 120-220")
    SiH4:      float = Field(..., example=318,  description="silane flow (sccm), 225-600")
    NH3:       float = Field(..., example=438,  description="ammonia flow (sccm), 240-600")
    N2:        float = Field(..., example=5919, description="nitrogen flow (sccm), 3500-5919")
    H2:        float = Field(..., example=3333, description="hydrogen flow (sccm), 3000-4000")


class UnitsC(BaseModel):
    dep_rate_nm_per_min:     str
    film_thickness_nm:       str
    surface_roughness_Ra_nm: str
    surface_roughness_Rq_nm: str
    surface_roughness_Rz_nm: str


class PredictionC(BaseModel):
    dep_rate_nm_per_min:     float
    film_thickness_nm:       float
    surface_roughness_Ra_nm: float
    surface_roughness_Rq_nm: float
    surface_roughness_Rz_nm: float
    roughness_note:          str
    units:                   UnitsC
    in_range:                bool
    warnings:                List[str]
    model_version:           str


class BatchRequestC(BaseModel):
    recipes: List[RecipeC]


# ----------------------------------------------------------------------------
#  App
# ----------------------------------------------------------------------------
app = FastAPI(
    title="V-FAB Unified PECVD Surrogate API",
    description=(
        "Single API serving two PECVD models:\n\n"
        "- **/b/** — Model B: NH3-free recipe (Dominguez Bucio 2017), 5 inputs, "
        "outputs: dep_rate, thickness, non_uniformity, Ra/Rq/Rz\n\n"
        "- **/c/** — Model C: standard PECVD recipe (Zhai et al. 2026), 8 inputs, "
        "outputs: dep_rate, thickness, Ra/Rq/Rz\n\n"
        "Unity recipe toggle just switches the URL prefix: /b/predict vs /c/predict."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ----------------------------------------------------------------------------
#  Friendly validation errors for both model paths
# ----------------------------------------------------------------------------
@app.exception_handler(RequestValidationError)
async def friendly_validation_error(request: Request, exc: RequestValidationError):
    problems = []
    for err in exc.errors():
        loc = " -> ".join(str(p) for p in err.get("loc", []) if p != "body")
        msg = err.get("msg", "invalid")
        if err.get("type") == "missing":
            problems.append(f"'{loc}' is required but was not provided")
        else:
            problems.append(f"'{loc}': {msg}")
    # Hint depends on which path was called
    path = str(request.url.path)
    if "/b/" in path:
        hint = "Model B needs: SiH4_flow_sccm, N2_flow_sccm, rf_power_W, pressure_mTorr, dep_time_s"
    elif "/c/" in path:
        hint = "Model C needs: Pressure, Power, Spacing, Depo_time, SiH4, NH3, N2, H2"
    else:
        hint = "Check /docs for the correct fields for each model."
    return JSONResponse(
        status_code=422,
        content={"error": "Invalid request body", "problems": problems, "hint": hint},
    )


# ----------------------------------------------------------------------------
#  Shared
# ----------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["Shared"])
def health_both():
    """Check both models in one call."""
    return {
        "model_b": {"status": "ok" if MODEL_B_OK else "not_loaded", "error": MODEL_B_ERR},
        "model_c": {"status": "ok" if MODEL_C_OK else "not_loaded", "error": MODEL_C_ERR},
    }


# ----------------------------------------------------------------------------
#  Model B routes  (/b/...)
# ----------------------------------------------------------------------------
@app.get("/b/health", tags=["Model B — NH3-free (Dominguez Bucio 2017)"])
def b_health():
    return {"status": "ok" if MODEL_B_OK else "not_loaded", "error": MODEL_B_ERR}


@app.get("/b/model-info", tags=["Model B — NH3-free (Dominguez Bucio 2017)"])
def b_model_info():
    if not MODEL_B_OK:
        raise HTTPException(503, f"Model B not loaded: {MODEL_B_ERR}")
    return MODEL_B.info()


@app.post("/b/predict", response_model=PredictionB,
          tags=["Model B — NH3-free (Dominguez Bucio 2017)"])
def b_predict(recipe: RecipeB):
    """NH3-free recipe: 5 inputs -> dep_rate, thickness, non_uniformity, Ra/Rq/Rz."""
    if not MODEL_B_OK:
        raise HTTPException(503, f"Model B not loaded: {MODEL_B_ERR}")
    try:
        return MODEL_B.predict(recipe.model_dump())
    except Exception as e:
        raise HTTPException(400, f"Model B prediction failed: {e}")


@app.post("/b/predict/batch", tags=["Model B — NH3-free (Dominguez Bucio 2017)"])
def b_predict_batch(req: BatchRequestB):
    """Batch predictions for Model B."""
    if not MODEL_B_OK:
        raise HTTPException(503, f"Model B not loaded: {MODEL_B_ERR}")
    if not req.recipes:
        raise HTTPException(400, "`recipes` list is empty.")
    try:
        rows = [r.model_dump() for r in req.recipes]
        return {"count": len(rows), "predictions": MODEL_B.predict_batch(rows)}
    except Exception as e:
        raise HTTPException(400, f"Model B batch prediction failed: {e}")


# ----------------------------------------------------------------------------
#  Model C routes  (/c/...)
# ----------------------------------------------------------------------------
@app.get("/c/health", tags=["Model C — Standard PECVD (Zhai et al. 2026)"])
def c_health():
    return {"status": "ok" if MODEL_C_OK else "not_loaded", "error": MODEL_C_ERR}


@app.get("/c/model-info", tags=["Model C — Standard PECVD (Zhai et al. 2026)"])
def c_model_info():
    if not MODEL_C_OK:
        raise HTTPException(503, f"Model C not loaded: {MODEL_C_ERR}")
    return MODEL_C.info()


@app.post("/c/predict", response_model=PredictionC,
          tags=["Model C — Standard PECVD (Zhai et al. 2026)"])
def c_predict(recipe: RecipeC):
    """Standard PECVD recipe: 8 inputs -> dep_rate, thickness, Ra/Rq/Rz."""
    if not MODEL_C_OK:
        raise HTTPException(503, f"Model C not loaded: {MODEL_C_ERR}")
    try:
        return MODEL_C.predict(recipe.model_dump())
    except Exception as e:
        raise HTTPException(400, f"Model C prediction failed: {e}")


@app.post("/c/predict/batch", tags=["Model C — Standard PECVD (Zhai et al. 2026)"])
def c_predict_batch(req: BatchRequestC):
    """Batch predictions for Model C."""
    if not MODEL_C_OK:
        raise HTTPException(503, f"Model C not loaded: {MODEL_C_ERR}")
    if not req.recipes:
        raise HTTPException(400, "`recipes` list is empty.")
    try:
        rows = [r.model_dump() for r in req.recipes]
        return {"count": len(rows), "predictions": MODEL_C.predict_batch(rows)}
    except Exception as e:
        raise HTTPException(400, f"Model C batch prediction failed: {e}")
