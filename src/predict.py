"""
Insurance Fraud Detection - Inference / Prediction
Use the trained model to predict fraud on new claims
"""

import pandas as pd
import numpy as np
import joblib
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from preprocess import preprocess, engineer_features


def load_artifacts(model_dir="models"):
    """Load trained model, encoders, and scaler."""
    model   = joblib.load(os.path.join(model_dir, "best_model.pkl"))
    encoders = joblib.load(os.path.join(model_dir, "encoders.pkl"))
    scaler   = joblib.load(os.path.join(model_dir, "scaler.pkl"))
    return model, encoders, scaler


def predict_claims(df_input, threshold=0.5, model_dir="models"):
    """
    Predict fraud for a DataFrame of claims.

    Args:
        df_input: DataFrame with claim features (can include 'claim_id')
        threshold: Decision threshold (default 0.5; lower = more sensitive)
        model_dir: Path to saved model artifacts

    Returns:
        DataFrame with predictions appended
    """
    model, encoders, scaler = load_artifacts(model_dir)

    claim_ids = df_input['claim_id'].values if 'claim_id' in df_input.columns else None

    # Temporarily remove target if present (batch scoring of labeled data)
    labels = None
    if 'is_fraud' in df_input.columns:
        labels = df_input['is_fraud'].copy()
        df_input = df_input.drop(columns=['is_fraud'])

    X, _, _, _ = preprocess(df_input, fit_encoders=False, encoders=encoders, scaler=scaler)

    fraud_prob = model.predict_proba(X)[:, 1]
    fraud_pred = (fraud_prob >= threshold).astype(int)

    results = pd.DataFrame({
        'claim_id': claim_ids if claim_ids is not None else range(len(df_input)),
        'fraud_probability': fraud_prob.round(4),
        'fraud_prediction': fraud_pred,
        'risk_level': pd.cut(fraud_prob,
                              bins=[0, 0.3, 0.6, 0.8, 1.0],
                              labels=['Low', 'Medium', 'High', 'Critical'],
                              include_lowest=True),
    })

    if labels is not None:
        results['actual_label'] = labels.values

    return results


def predict_single(claim_dict, threshold=0.5, model_dir="models"):
    """
    Predict fraud for a single claim provided as a dictionary.

    Example:
        claim = {
            'claim_id': 'CLM999999',
            'age': 35,
            'policy_years': 1.5,
            'num_claims_history': 4,
            'claim_amount': 45000,
            ...
        }
    """
    df = pd.DataFrame([claim_dict])
    results = predict_claims(df, threshold=threshold, model_dir=model_dir)
    return results.iloc[0].to_dict()


def batch_score_csv(input_path, output_path, threshold=0.5, model_dir="models"):
    """Score all claims in a CSV file and save results."""
    df = pd.read_csv(input_path)
    print(f"Scoring {len(df):,} claims from {input_path}...")
    results = predict_claims(df, threshold=threshold, model_dir=model_dir)
    results.to_csv(output_path, index=False)
    print(f"Results saved to {output_path}")

    flagged = (results['fraud_prediction'] == 1).sum()
    print(f"\nFraud detected : {flagged:,} ({flagged/len(results)*100:.1f}%)")
    print(f"Risk breakdown :")
    print(results['risk_level'].value_counts().to_string())
    return results


# ──────────────────────────────────────────────
# Demo: Predict on a few sample claims
# ──────────────────────────────────────────────
SAMPLE_CLAIMS = [
    {   # Suspicious claim
        'claim_id': 'CLM_DEMO_001',
        'age': 29, 'policy_years': 0.5, 'num_claims_history': 5,
        'claim_amount': 95000, 'injury_severity': 5, 'num_witnesses': 0,
        'police_report_filed': 0, 'days_to_report': 21, 'vehicle_age': 15,
        'num_policy_changes': 4, 'premium_amount': 800, 'deductible': 500,
        'insured_income': 32000, 'claim_to_premium_ratio': 118.75,
        'accident_hour': 2, 'weekend_accident': 1, 'multiple_claimants': 1,
        'attorney_involved': 1, 'previous_fraud_flag': 1, 'vehicle_type': 'Sports',
    },
    {   # Normal claim
        'claim_id': 'CLM_DEMO_002',
        'age': 52, 'policy_years': 9.0, 'num_claims_history': 1,
        'claim_amount': 3800, 'injury_severity': 2, 'num_witnesses': 3,
        'police_report_filed': 1, 'days_to_report': 1, 'vehicle_age': 4,
        'num_policy_changes': 0, 'premium_amount': 1200, 'deductible': 1000,
        'insured_income': 85000, 'claim_to_premium_ratio': 3.17,
        'accident_hour': 14, 'weekend_accident': 0, 'multiple_claimants': 0,
        'attorney_involved': 0, 'previous_fraud_flag': 0, 'vehicle_type': 'Sedan',
    },
    {   # Medium-risk claim
        'claim_id': 'CLM_DEMO_003',
        'age': 41, 'policy_years': 3.2, 'num_claims_history': 2,
        'claim_amount': 22000, 'injury_severity': 3, 'num_witnesses': 1,
        'police_report_filed': 1, 'days_to_report': 5, 'vehicle_age': 8,
        'num_policy_changes': 2, 'premium_amount': 950, 'deductible': 1000,
        'insured_income': 55000, 'claim_to_premium_ratio': 23.16,
        'accident_hour': 11, 'weekend_accident': 1, 'multiple_claimants': 0,
        'attorney_involved': 1, 'previous_fraud_flag': 0, 'vehicle_type': 'SUV',
    },
]


if __name__ == "__main__":
    print("="*55)
    print("INSURANCE FRAUD DETECTION - DEMO PREDICTIONS")
    print("="*55)

    for claim in SAMPLE_CLAIMS:
        result = predict_single(claim)
        label = "🚨 FRAUD" if result['fraud_prediction'] == 1 else "✅ LEGIT"
        print(f"\nClaim ID  : {result['claim_id']}")
        print(f"Verdict   : {label}")
        print(f"Fraud Prob: {result['fraud_probability']:.2%}")
        print(f"Risk Level: {result['risk_level']}")

    print("\n" + "="*55)
    print("Batch scoring full dataset...")
    results = batch_score_csv(
        "data/insurance_claims.csv",
        "outputs/predictions.csv",
        threshold=0.5
    )
