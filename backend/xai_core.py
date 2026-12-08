"""
xai_core.py - shared logic for the hybrid XAI intrusion-detection project.

Used by both train.py (offline workflow) and main.py (FastAPI service), so
the exact same preprocessing / explanation code runs in both places.
"""
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer

SEED = 42
TARGET_COL = "attack_detected"
ID_COL = "session_id"
CLASS_NAMES = ["Normal", "Attack"]


# ---------------------------------------------------------------------
# Data loading (handles real .xlsx, old .xls, or CSV saved as Excel)
# ---------------------------------------------------------------------
def read_dataset(filepath):
    with open(filepath, "rb") as f:
        head = f.read(8)
    if head.startswith(b"PK"):
        return pd.read_excel(filepath, engine="openpyxl")
    if head.startswith(b"\xd0\xcf\x11\xe0"):
        return pd.read_excel(filepath, engine="xlrd")
    try:
        return pd.read_csv(filepath)
    except Exception:
        return pd.read_csv(filepath, sep=None, engine="python", encoding="latin-1")


# ---------------------------------------------------------------------
# Schema: describes each raw input column so the UI can build a form and
# the API can one-hot encode a single row exactly like training did.
# ---------------------------------------------------------------------
def build_schema(X_raw):
    schema = []
    for col in X_raw.columns:
        s = X_raw[col]
        if pd.api.types.is_numeric_dtype(s):
            uniq = sorted(pd.unique(s.dropna()))
            is_int = bool(np.all(np.equal(np.mod(uniq, 1), 0)))
            if len(uniq) <= 2:
                schema.append({
                    "name": col, "kind": "binary",
                    "options": [float(u) if not is_int else int(u) for u in uniq],
                    "default": float(s.median()) if not is_int else int(round(s.median())),
                })
            else:
                schema.append({
                    "name": col, "kind": "number", "integer": is_int,
                    "min": float(s.min()), "max": float(s.max()),
                    "default": float(s.median()),
                })
        else:
            opts = sorted(s.astype(str).unique().tolist())
            schema.append({
                "name": col, "kind": "category", "options": opts,
                "default": str(s.astype(str).mode().iloc[0]),
            })
    return schema


def encode_row(values, schema, feature_names):
    """Turn {raw_column: value} into a 1 x n_features float vector that
    matches pd.get_dummies(X_raw, drop_first=True) used in training."""
    idx = {n: i for i, n in enumerate(feature_names)}
    vec = np.zeros(len(feature_names), dtype=np.float64)
    for field in schema:
        name = field["name"]
        val = values.get(name, field["default"])
        if field["kind"] == "category":
            key = f"{name}_{val}"
            if key in idx:          # first (dropped) category -> all zeros
                vec[idx[key]] = 1.0
        else:
            vec[idx[name]] = float(val)
    return vec


# ---------------------------------------------------------------------
# SHAP helpers
# ---------------------------------------------------------------------
def extract_positive_class_shap(shap_values, n_samples, n_features):
    """Return (n_samples, n_features) SHAP values for class 1 (Attack),
    whichever output format the installed SHAP version uses."""
    if isinstance(shap_values, list):
        sv = np.asarray(shap_values[1])
    else:
        sv = np.asarray(shap_values)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
    return sv.reshape(n_samples, n_features)


def positive_expected_value(explainer):
    ev = np.asarray(explainer.expected_value).ravel()
    return float(ev[1] if ev.size > 1 else ev[0])


# ---------------------------------------------------------------------
# LIME helpers
# ---------------------------------------------------------------------
def build_lime_explainer(train_matrix, feature_names):
    return LimeTabularExplainer(
        training_data=np.asarray(train_matrix, dtype=np.float64),
        feature_names=list(feature_names),
        class_names=CLASS_NAMES,
        mode="classification",
        discretize_continuous=False,   # one weight per original feature
        random_state=SEED,
    )


def lime_weights(explainer, x, model, feature_names, top_k=4, num_samples=1000):
    """Return a length-d vector with the top_k LIME weights (Attack class)."""
    predict_fn = lambda arr: model.predict_proba(pd.DataFrame(arr, columns=feature_names))
    exp = explainer.explain_instance(
        x, predict_fn, labels=(1,), num_features=top_k, num_samples=num_samples
    )
    name_to_idx = {n: j for j, n in enumerate(feature_names)}
    w = np.zeros(len(feature_names))
    for feat, weight in exp.as_list(label=1):
        w[name_to_idx[feat]] = weight
    return w


# ---------------------------------------------------------------------
# Hybrid importance, agreement, SP-LIME
# ---------------------------------------------------------------------
def normalize(v):
    return v / (np.sum(v) + 1e-12)


def hybrid_importance(shap_global, lime_global, alpha):
    s, l = normalize(shap_global), normalize(lime_global)
    return alpha * s + (1 - alpha) * l, s, l


def agreement(shap_vals, lime_w, feature_names, top_n=3):
    shap_idx = np.argsort(np.abs(shap_vals))[::-1][:top_n]
    lime_idx = np.argsort(np.abs(lime_w))[::-1][:top_n]
    sf = [str(feature_names[i]) for i in shap_idx]
    lf = [str(feature_names[i]) for i in lime_idx]
    inter, union = set(sf) & set(lf), set(sf) | set(lf)
    overlap = len(inter)
    jac = overlap / len(union) if union else 0.0
    label = ("Strong Agreement" if overlap == top_n
             else "Partial Agreement" if overlap > 0 else "Discordant")
    return sf, lf, overlap, jac, label


def submodular_pick_splime(W, importance, budget=5, lambda_penalty=0.5):
    """TreeSHAP-guided redundancy-aware SP-LIME (greedy):
    Score(x) = importance-weighted coverage - lambda * max Jaccard(x, selected)."""
    n = W.shape[0]
    selected = []
    active = [set(np.where(np.abs(W[i]) > 1e-8)[0]) for i in range(n)]
    for _ in range(min(budget, n)):
        best, best_score = -1, -np.inf
        for c in range(n):
            if c in selected:
                continue
            covered = np.any(np.abs(W[selected + [c]]) > 1e-8, axis=0)
            coverage = float(np.sum(covered * importance))
            red = 0.0
            if selected and lambda_penalty > 0:
                sims = []
                for s in selected:
                    u = len(active[c] | active[s])
                    sims.append(len(active[c] & active[s]) / u if u else 0.0)
                red = lambda_penalty * max(sims)
            score = coverage - red
            if score > best_score:
                best, best_score = c, score
        if best == -1:
            break
        selected.append(best)
    return selected


def plain_english_summary(prob, label, contributions, top=3):
    """Short human-readable reason built from the largest SHAP contributions."""
    parts = []
    for c in contributions[:top]:
        direction = "raised" if c["shap"] > 0 else "lowered"
        parts.append(f"{c['feature']} = {c['value']:g} {direction} the attack risk by {abs(c['shap']):.1%}")
    reasons = "; ".join(parts)
    return f"Predicted {label} ({prob:.1%} attack probability). Main reasons: {reasons}."
