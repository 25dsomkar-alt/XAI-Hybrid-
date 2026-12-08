"""
main.py - FastAPI service that serves live predictions and explanations
(official SHAP TreeExplainer + official LIME) for the trained Random Forest.

Run locally:   uvicorn main:app --reload --port 8000
Docs page:     http://localhost:8000/docs
"""
import json
import os
import warnings
from contextlib import asynccontextmanager
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import xai_core as core

warnings.filterwarnings("ignore", category=UserWarning)

ART = os.environ.get("ARTIFACT_DIR", "artifacts")
LIME_SAMPLES = int(os.environ.get("LIME_SAMPLES", "500"))
ORIGINS = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",")]

S = {}  # loaded state


@asynccontextmanager
async def lifespan(app: FastAPI):
    S["model"] = joblib.load(os.path.join(ART, "rf_model.joblib"))
    S["features"] = np.array(json.load(open(os.path.join(ART, "feature_names.json"))))
    S["schema"] = json.load(open(os.path.join(ART, "schema.json")))
    S["pre"] = json.load(open(os.path.join(ART, "precomputed.json")))
    S["lime_train"] = np.load(os.path.join(ART, "lime_training_data.npy")).astype(np.float64)
    S["shap"] = shap.TreeExplainer(S["model"])
    S["shap_base"] = core.positive_expected_value(S["shap"])
    yield


app = FastAPI(title="Hybrid XAI Intrusion Detection API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=ORIGINS, allow_methods=["*"], allow_headers=["*"]
)


class SessionInput(BaseModel):
    values: Dict[str, Any]


def _prepare(values):
    schema, feats = S["schema"], S["features"]
    clean = {}
    for f in schema:
        v = values.get(f["name"], f["default"])
        if f["kind"] == "category":
            if str(v) not in f["options"]:
                raise HTTPException(422, f"'{f['name']}' must be one of {f['options']}")
            v = str(v)
        else:
            try:
                v = float(v)
            except (TypeError, ValueError):
                raise HTTPException(422, f"'{f['name']}' must be a number")
        clean[f["name"]] = v
    x = core.encode_row(clean, schema, feats)
    return x, pd.DataFrame([x], columns=feats)


@app.get("/")
def health():
    return {"status": "ok", "features": len(S["features"])}


@app.get("/schema")
def schema():
    return {"fields": S["schema"],
            "training_set_attack_rate": S["pre"]["training_set_attack_rate"]}


@app.post("/predict")
def predict(body: SessionInput):
    _, df = _prepare(body.values)
    p = float(S["model"].predict_proba(df)[0, 1])
    return {"attack_probability": p, "label": "Attack" if p >= 0.5 else "Normal",
            "training_set_attack_rate": S["pre"]["training_set_attack_rate"]}


@app.post("/explain")
def explain(body: SessionInput):
    x, df = _prepare(body.values)
    feats = S["features"]
    p = float(S["model"].predict_proba(df)[0, 1])
    label = "Attack" if p >= 0.5 else "Normal"

    # Official TreeSHAP (class 1 = Attack)
    raw = S["shap"].shap_values(df, check_additivity=False)
    sv = core.extract_positive_class_shap(raw, 1, len(feats))[0]

    # Official LIME (fresh explainer per request -> reproducible, seed 42)
    lime_exp = core.build_lime_explainer(S["lime_train"], feats)
    w = core.lime_weights(lime_exp, x, S["model"], feats, top_k=4, num_samples=LIME_SAMPLES)

    sf, lf, overlap, jac, status = core.agreement(sv, w, feats, top_n=3)

    order = np.argsort(np.abs(sv))[::-1]
    contributions = [{"feature": str(feats[j]), "value": float(x[j]), "shap": float(sv[j])}
                     for j in order]
    lime_list = [{"feature": str(feats[j]), "weight": float(w[j])}
                 for j in np.argsort(np.abs(w))[::-1] if abs(w[j]) > 1e-12]

    return {
        "attack_probability": p, "label": label,
        "training_set_attack_rate": S["pre"]["training_set_attack_rate"],
        "shap_base_value": S["shap_base"],
        "shap_contributions": contributions,
        "lime_weights": lime_list,
        "treeshap_top3": sf, "lime_top3": lf,
        "overlap_count": overlap, "jaccard_similarity": round(jac, 4),
        "agreement": status,
        "summary": core.plain_english_summary(p, label, contributions),
    }


@app.get("/global-importance")
def global_importance(alpha: float = 0.7):
    if not 0.0 <= alpha <= 1.0:
        raise HTTPException(422, "alpha must be between 0 and 1")
    pre = S["pre"]
    hybrid, s, l = core.hybrid_importance(
        np.array(pre["raw_shap_global"]), np.array(pre["raw_lime_global"]), alpha
    )
    rows = [{"feature": str(S["features"][j]), "shap": float(s[j]),
             "lime": float(l[j]), "hybrid": float(hybrid[j])}
            for j in np.argsort(hybrid)[::-1]]
    return {"alpha": alpha, "features": rows}


@app.get("/selected-instances")
def selected_instances():
    pre = S["pre"]
    return {"method": "TreeSHAP-guided redundancy-aware SP-LIME",
            "budget": pre["budget"], "lambda_penalty": pre["lambda_penalty"],
            "alpha": pre["alpha_default"], "n_candidates": pre["n_candidates"],
            "training_set_attack_rate": pre["training_set_attack_rate"],
            "instances": pre["selected_instances"]}


@app.get("/examples")
def examples():
    return {"examples": S["pre"].get("examples", [])}


@app.get("/metrics")
def metrics():
    return S["pre"]["metrics"]
