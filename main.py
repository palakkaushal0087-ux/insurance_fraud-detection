"""
Insurance Fraud Detection - Main Pipeline Runner
Run this file to execute the full ML pipeline end-to-end
"""

import os
import sys
import time

# Ensure src/ is on path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def banner(text):
    print(f"\n{'='*60}")
    print(f"  {text}")
    print(f"{'='*60}")


def run_pipeline():
    start = time.time()
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    # ── Step 1: Generate Data ────────────────────────────────
    banner("STEP 1: GENERATING SYNTHETIC DATA")
    from src.generate_data import generate_insurance_data
    df = generate_insurance_data(n_samples=5000)
    df.to_csv("data/insurance_claims.csv", index=False)
    print(f"  Records  : {len(df):,}")
    print(f"  Fraud    : {df['is_fraud'].sum():,} ({df['is_fraud'].mean()*100:.1f}%)")
    print(f"  Features : {df.shape[1] - 2}")

    # ── Step 2: Train Models ─────────────────────────────────
    banner("STEP 2: TRAINING & EVALUATING MODELS")
    from src.train import run_training
    best_model, results, features = run_training("data/insurance_claims.csv")

    # ── Step 3: Visualizations ───────────────────────────────
    banner("STEP 3: GENERATING VISUALIZATIONS")
    import pandas as pd
    import joblib
    import json

    from src.preprocess import prepare_train_test
    from src.visualize import (
        plot_data_overview, plot_model_comparison,
        plot_model_performance, plot_feature_importances
    )

    plot_data_overview(df)

    results_df = pd.read_csv("outputs/model_comparison.csv")
    plot_model_comparison(results_df)

    _, X_test, _, y_test, _, _ = prepare_train_test("data/insurance_claims.csv")
    with open("outputs/best_model_metrics.json") as f:
        meta = json.load(f)
    plot_model_performance(best_model, X_test, y_test, meta.get("model_name", "Best Model"))

    fi_df = pd.read_csv("outputs/feature_importances.csv")
    plot_feature_importances(fi_df)

    # ── Step 4: Predictions Demo ─────────────────────────────
    banner("STEP 4: RUNNING PREDICTIONS")
    from src.predict import batch_score_csv, predict_single, SAMPLE_CLAIMS

    print("\nSample claim predictions:")
    for claim in SAMPLE_CLAIMS:
        result = predict_single(claim)
        label = "FRAUD" if result['fraud_prediction'] == 1 else "LEGIT"
        print(f"  {claim['claim_id']} → {label} (prob={result['fraud_probability']:.2%}, risk={result['risk_level']})")

    batch_score_csv("data/insurance_claims.csv", "outputs/predictions.csv")

    # ── Summary ──────────────────────────────────────────────
    elapsed = time.time() - start
    banner("PIPELINE COMPLETE")
    print(f"  Best Model : {meta.get('model_name')}")
    print(f"  ROC-AUC    : {meta.get('roc_auc'):.4f}")
    print(f"  F1 (Fraud) : {meta.get('f1_fraud'):.4f}")
    print(f"  Recall     : {meta.get('recall_fraud'):.4f}")
    print(f"  Time       : {elapsed:.1f}s")
    print(f"\n  Output files:")
    for f in sorted(os.listdir("outputs")):
        size = os.path.getsize(f"outputs/{f}")
        print(f"    outputs/{f}  ({size/1024:.1f} KB)")


if __name__ == "__main__":
    run_pipeline()
