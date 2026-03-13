"""
Insurance Fraud Detection - Data Preprocessing
Handles feature engineering, encoding, and scaling
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
import os


def load_data(filepath="data/insurance_claims.csv"):
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df):,} records with {df.shape[1]} columns")
    return df


def engineer_features(df):
    """Add derived features to improve model performance."""
    df = df.copy()

    # Risk score based on suspicious patterns
    df['suspicion_score'] = (
        (df['days_to_report'] > 7).astype(int) +
        (df['claim_to_premium_ratio'] > 10).astype(int) +
        (df['attorney_involved'] == 1).astype(int) +
        (df['multiple_claimants'] == 1).astype(int) +
        (df['police_report_filed'] == 0).astype(int) +
        (df['num_witnesses'] == 0).astype(int) +
        (df['previous_fraud_flag'] == 1).astype(int) * 3
    )

    # Claim amount relative to income
    df['claim_to_income_ratio'] = (df['claim_amount'] / df['insured_income']).round(4)

    # High-risk time flag (late night / early morning)
    df['late_night_accident'] = df['accident_hour'].apply(
        lambda h: 1 if (h >= 22 or h <= 5) else 0
    )

    # Policy age bucket
    df['policy_age_bucket'] = pd.cut(
        df['policy_years'],
        bins=[0, 1, 3, 7, 100],
        labels=['new', 'recent', 'established', 'long_term']
    ).astype(str)

    # High claim flag
    df['high_claim'] = (df['claim_amount'] > df['claim_amount'].quantile(0.85)).astype(int)

    return df


def preprocess(df, fit_encoders=True, encoders=None, scaler=None):
    """
    Preprocess data for ML model training or inference.
    
    Args:
        df: Input DataFrame
        fit_encoders: True for training, False for inference
        encoders: Pre-fitted encoders (for inference)
        scaler: Pre-fitted scaler (for inference)
    
    Returns:
        X, y, encoders, scaler
    """
    df = engineer_features(df)

    # Drop ID column
    drop_cols = ['claim_id']
    target_col = 'is_fraud'

    feature_df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # Separate target
    y = feature_df.pop(target_col) if target_col in feature_df.columns else None

    # Categorical columns to encode
    cat_cols = ['vehicle_type', 'policy_age_bucket']

    if fit_encoders:
        encoders = {}
        for col in cat_cols:
            le = LabelEncoder()
            feature_df[col] = le.fit_transform(feature_df[col].astype(str))
            encoders[col] = le
    else:
        for col in cat_cols:
            feature_df[col] = encoders[col].transform(feature_df[col].astype(str))

    # Numerical columns to scale
    num_cols = [c for c in feature_df.columns if c not in cat_cols]

    if fit_encoders:
        scaler = StandardScaler()
        feature_df[num_cols] = scaler.fit_transform(feature_df[num_cols])
    else:
        feature_df[num_cols] = scaler.transform(feature_df[num_cols])

    return feature_df, y, encoders, scaler


def prepare_train_test(filepath="data/insurance_claims.csv", test_size=0.2, random_state=42):
    df = load_data(filepath)

    # Split before preprocessing to prevent data leakage
    train_df, test_df = train_test_split(df, test_size=test_size,
                                          random_state=random_state,
                                          stratify=df['is_fraud'])

    X_train, y_train, encoders, scaler = preprocess(train_df, fit_encoders=True)
    X_test, y_test, _, _ = preprocess(test_df, fit_encoders=False,
                                       encoders=encoders, scaler=scaler)

    print(f"\nTrain set: {len(X_train):,} samples | Fraud rate: {y_train.mean()*100:.1f}%")
    print(f"Test set : {len(X_test):,} samples  | Fraud rate: {y_test.mean()*100:.1f}%")
    print(f"Features : {X_train.shape[1]}")

    # Save preprocessors
    os.makedirs("models", exist_ok=True)
    joblib.dump(encoders, "models/encoders.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    print("\nPreprocessors saved to models/")

    return X_train, X_test, y_train, y_test, encoders, scaler


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, _, _ = prepare_train_test()
    print(f"\nFeature columns:\n{list(X_train.columns)}")
