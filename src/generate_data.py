"""
Insurance Fraud Detection - Data Generator
Generates realistic synthetic insurance claims data
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
import os

def generate_insurance_data(n_samples=5000, random_state=42):
    """
    Generate synthetic insurance claims dataset with realistic features.
    Fraud rate: ~15% (realistic for insurance industry)
    """
    np.random.seed(random_state)

    n_fraud = int(n_samples * 0.15)
    n_legit = n_samples - n_fraud

    def sample(n, fraud=False):
        multiplier = 1.0 if not fraud else 1.0

        age = np.random.normal(45 if not fraud else 38, 12, n).clip(18, 85).astype(int)
        policy_years = np.random.exponential(5 if not fraud else 2, n).clip(0.1, 30).round(1)
        num_claims_history = np.random.poisson(0.8 if not fraud else 2.5, n).clip(0, 10)
        claim_amount = np.random.lognormal(8.5 if not fraud else 9.5, 1.2, n).clip(500, 500000).round(2)
        injury_severity = np.random.choice([1, 2, 3, 4, 5], n,
                                           p=[0.3, 0.3, 0.2, 0.1, 0.1] if not fraud else [0.05, 0.1, 0.2, 0.3, 0.35])
        num_witnesses = np.random.poisson(1.5 if not fraud else 0.3, n).clip(0, 8)
        police_report = np.random.binomial(1, 0.85 if not fraud else 0.4, n)
        days_to_report = np.random.exponential(2 if not fraud else 12, n).clip(0, 60).astype(int)
        vehicle_age = np.random.normal(6 if not fraud else 10, 4, n).clip(0, 25).astype(int)
        num_policy_changes = np.random.poisson(0.5 if not fraud else 2.0, n).clip(0, 8)
        premium_amount = np.random.lognormal(6.5, 0.5, n).clip(500, 10000).round(2)
        deductible = np.random.choice([500, 1000, 1500, 2000, 2500], n)
        insured_income = np.random.lognormal(10.8 if not fraud else 10.2, 0.6, n).clip(20000, 500000).round(0)
        claim_to_premium_ratio = (claim_amount / premium_amount).round(3)
        legit_p_raw = [0.02]*6 + [0.03, 0.04, 0.05, 0.06, 0.07, 0.07,
                                   0.06, 0.06, 0.06, 0.06, 0.06, 0.06,
                                   0.05, 0.04, 0.04, 0.04, 0.03, 0.03]
        legit_p = [p / sum(legit_p_raw) for p in legit_p_raw]
        fraud_p_raw = [0.05]*8 + [0.04]*8 + [0.055]*8
        fraud_p = [p / sum(fraud_p_raw) for p in fraud_p_raw]
        accident_hour = np.random.choice(range(24), n,
                                         p=legit_p if not fraud else fraud_p)
        weekend_accident = np.random.binomial(1, 0.28 if not fraud else 0.45, n)
        multiple_claimants = np.random.binomial(1, 0.15 if not fraud else 0.55, n)
        attorney_involved = np.random.binomial(1, 0.1 if not fraud else 0.6, n)
        previous_fraud_flag = np.random.binomial(1, 0.01 if not fraud else 0.15, n)
        vehicle_type = np.random.choice(['Sedan', 'SUV', 'Truck', 'Sports', 'Van'], n,
                                         p=[0.4, 0.25, 0.15, 0.12, 0.08])

        return pd.DataFrame({
            'age': age,
            'policy_years': policy_years,
            'num_claims_history': num_claims_history,
            'claim_amount': claim_amount,
            'injury_severity': injury_severity,
            'num_witnesses': num_witnesses,
            'police_report_filed': police_report,
            'days_to_report': days_to_report,
            'vehicle_age': vehicle_age,
            'num_policy_changes': num_policy_changes,
            'premium_amount': premium_amount,
            'deductible': deductible,
            'insured_income': insured_income,
            'claim_to_premium_ratio': claim_to_premium_ratio,
            'accident_hour': accident_hour,
            'weekend_accident': weekend_accident,
            'multiple_claimants': multiple_claimants,
            'attorney_involved': attorney_involved,
            'previous_fraud_flag': previous_fraud_flag,
            'vehicle_type': vehicle_type,
            'is_fraud': int(fraud),
        })

    legit_df = sample(n_legit, fraud=False)
    fraud_df = sample(n_fraud, fraud=True)

    df = pd.concat([legit_df, fraud_df], ignore_index=True)
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    df.insert(0, 'claim_id', [f'CLM{str(i).zfill(6)}' for i in range(1, len(df) + 1)])

    return df


if __name__ == "__main__":
    print("Generating insurance claims dataset...")
    df = generate_insurance_data(n_samples=5000)
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/insurance_claims.csv", index=False)
    print(f"Dataset saved: data/insurance_claims.csv")
    print(f"Total records : {len(df):,}")
    print(f"Fraud cases   : {df['is_fraud'].sum():,} ({df['is_fraud'].mean()*100:.1f}%)")
    print(f"Legit cases   : {(df['is_fraud']==0).sum():,} ({(df['is_fraud']==0).mean()*100:.1f}%)")
    print(f"\nFeatures: {list(df.columns)}")
