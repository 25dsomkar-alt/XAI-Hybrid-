"""
train.py - runs the full hybrid XAI workflow locally and saves artifacts
for the API.

Usage:
    python train.py --data path/to/cybersecurity_intrusion_data.xlsx

Workflow (same as the research notebook):
  1. Preprocess  2. Random Forest  3. TreeSHAP global importance
  4. LIME local explanations (matrix W)  5. Hybrid importance
  6. TreeSHAP-guided redundancy-aware SP-LIME (Jaccard penalty)
  7. TreeSHAP vs LIME agreement  8. Save CSV + artifacts
"""
import argparse
import json
import os
import random
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

import xai_core as core

warnings.filterwarnings("ignore", category=UserWarning)


def py(o):
    """Make numpy / pandas values JSON-serialisable."""
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to the dataset (.xlsx/.csv)")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--candidates", type=int, default=100)
    ap.add_argument("--alpha", type=float, default=0.7)
    ap.add_argument("--budget", type=int, default=5)
    ap.add_argument("--lambda_penalty", type=float, default=0.5)
    ap.add_argument("--lime_samples", type=int, default=1000)
    args = ap.parse_args()

    np.random.seed(core.SEED)
    random.seed(core.SEED)
    os.makedirs(args.out, exist_ok=True)

    # ---------------- Step 1: preprocess ----------------
    df = core.read_dataset(args.data)
    if "encryption_used" in df.columns:
        df["encryption_used"] = df["encryption_used"].fillna("None")
    X_raw = df.drop(columns=[c for c in (core.ID_COL, core.TARGET_COL) if c in df.columns])
    y = df[core.TARGET_COL]
    # fill remaining gaps so SHAP / LIME never see NaN
    for c in X_raw.columns:
        if pd.api.types.is_numeric_dtype(X_raw[c]):
            X_raw[c] = X_raw[c].fillna(X_raw[c].median())
        else:
            X_raw[c] = X_raw[c].fillna("None").astype(str)

    schema = core.build_schema(X_raw)
    X = pd.get_dummies(X_raw, drop_first=True).astype(np.float64)
    feature_names = np.array(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=core.SEED, stratify=y
    )

    # ---------------- Step 2: Random Forest ----------------
    print("[1/6] Training Random Forest...")
    model = RandomForestClassifier(
        n_estimators=100, max_depth=8, random_state=core.SEED, n_jobs=-1
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, digits=3, output_dict=True)
    print(classification_report(y_test, y_pred, digits=3))
    cm = confusion_matrix(y_test, y_pred).tolist()
    base_rate = float(np.mean(y_train))  # Training Set Attack Rate

    # ---------------- Candidate pool (stratified sample) ----------------
    n_cand = min(args.candidates, len(X_test))
    if n_cand < len(X_test):
        _, Xc_df, _, yc = train_test_split(
            X_test, y_test, test_size=n_cand, random_state=core.SEED, stratify=y_test
        )
    else:
        Xc_df, yc = X_test, y_test
    X_cand = Xc_df.values.astype(np.float64)

    # ---------------- Step 3: TreeSHAP ----------------
    print("[2/6] Computing TreeSHAP...")
    explainer = shap.TreeExplainer(model)
    raw = explainer.shap_values(Xc_df, check_additivity=False)
    cand_shap = core.extract_positive_class_shap(raw, *X_cand.shape)
    I_shap = np.mean(np.abs(cand_shap), axis=0)

    # ---------------- Step 4: LIME matrix W ----------------
    print("[3/6] Generating LIME explanations (this takes a while)...")
    lime_exp = core.build_lime_explainer(X_train.values, feature_names)
    W = np.zeros_like(cand_shap)
    for i in range(len(X_cand)):
        W[i] = core.lime_weights(lime_exp, X_cand[i], model, feature_names,
                                 top_k=4, num_samples=args.lime_samples)
    I_lime = np.mean(np.abs(W), axis=0)

    # ---------------- Step 5: hybrid importance ----------------
    I_hybrid, shap_n, lime_n = core.hybrid_importance(I_shap, I_lime, args.alpha)

    # ---------------- Step 6: SP-LIME ----------------
    print("[4/6] TreeSHAP-guided redundancy-aware SP-LIME...")
    selected = core.submodular_pick_splime(
        W, I_hybrid, budget=args.budget, lambda_penalty=args.lambda_penalty
    )

    # ---------------- Step 7: agreement ----------------
    print("[5/6] Agreement analysis...")
    rows, picks = [], []
    yc = yc.reset_index(drop=True)
    raw_rows = X_raw.loc[Xc_df.index].reset_index(drop=True)
    for rank, idx in enumerate(selected, 1):
        prob = float(model.predict_proba(pd.DataFrame([X_cand[idx]], columns=feature_names))[0, 1])
        sf, lf, ov, jac, lab = core.agreement(cand_shap[idx], W[idx], feature_names)
        actual = "Attack" if yc.iloc[idx] == 1 else "Normal"
        order = np.argsort(np.abs(cand_shap[idx]))[::-1][:5]
        picks.append({
            "pick": rank, "candidate_idx": int(idx), "prediction": round(prob, 4),
            "actual": actual, "treeshap_top": sf, "lime_top": lf,
            "overlap_count": ov, "jaccard": round(jac, 4), "agreement": lab,
            "inputs": {k: py(v) for k, v in raw_rows.iloc[idx].to_dict().items()},
            "shap_contributions": [
                {"feature": str(feature_names[j]), "value": float(X_cand[idx][j]),
                 "shap": float(cand_shap[idx][j])} for j in order
            ],
        })
        rows.append({
            "Pick": rank, "Candidate_Idx": idx, "Prediction": round(prob, 4),
            "Actual": actual, "TreeSHAP_Top": sf, "LIME_Top": lf,
            "Overlap_Count": ov, "Jaccard_Similarity": round(jac, 4),
            "Agreement": lab, "Training_Set_Attack_Rate": round(base_rate, 4),
        })
        print(f"Pick #{rank} cand {idx}: {prob:.1%} | SHAP {sf} | LIME {lf} | {lab}")

    # Example sessions for the UI (clear attack, borderline, clear normal)
    all_p = model.predict_proba(Xc_df)[:, 1]
    ex_idx = [("Clear attack", int(np.argmax(all_p))),
              ("Borderline case", int(np.argmin(np.abs(all_p - 0.5)))),
              ("Clear normal", int(np.argmin(all_p)))]
    examples = [{"title": t_, "probability": round(float(all_p[i]), 4),
                 "inputs": {k: py(v) for k, v in raw_rows.iloc[i].to_dict().items()}}
                for t_, i in ex_idx]

    pd.DataFrame(rows).to_csv("xai_workflow_selected_instances.csv", index=False)

    # ---------------- Step 8: save artifacts ----------------
    print("[6/6] Saving artifacts...")
    joblib.dump(model, os.path.join(args.out, "rf_model.joblib"), compress=3)
    json.dump(list(feature_names), open(os.path.join(args.out, "feature_names.json"), "w"))
    json.dump(schema, open(os.path.join(args.out, "schema.json"), "w"), indent=2)

    rng = np.random.RandomState(core.SEED)
    take = min(3000, len(X_train))
    sample = X_train.values[rng.choice(len(X_train), take, replace=False)]
    np.save(os.path.join(args.out, "lime_training_data.npy"), sample.astype(np.float32))

    pre = {
        "training_set_attack_rate": base_rate,
        "shap_base_value": core.positive_expected_value(explainer),
        "alpha_default": args.alpha, "budget": args.budget,
        "lambda_penalty": args.lambda_penalty, "n_candidates": int(n_cand),
        "features": [
            {"feature": str(feature_names[j]), "shap": float(shap_n[j]),
             "lime": float(lime_n[j]), "hybrid": float(I_hybrid[j])}
            for j in range(len(feature_names))
        ],
        "raw_shap_global": [float(v) for v in I_shap],
        "raw_lime_global": [float(v) for v in I_lime],
        "selected_instances": picks,
        "examples": examples,
        "metrics": {"report": report, "confusion_matrix": cm,
                    "labels": core.CLASS_NAMES},
    }
    json.dump(pre, open(os.path.join(args.out, "precomputed.json"), "w"), indent=2, default=py)
    print(f"Done. Artifacts in ./{args.out}  (+ xai_workflow_selected_instances.csv)")


if __name__ == "__main__":
    main()
