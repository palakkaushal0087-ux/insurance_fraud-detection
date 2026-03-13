# 🛡️ Insurance Fraud Detection — Machine Learning Project

A complete ML pipeline to detect fraudulent insurance claims using Python and scikit-learn.

---

## 📁 Project Structure

```
insurance_fraud_detection/
├── main.py                    ← Run the full pipeline end-to-end
├── requirements.txt
├── data/
│   └── insurance_claims.csv   ← Generated synthetic dataset
├── models/
│   ├── best_model.pkl         ← Trained model
│   ├── encoders.pkl           ← Label encoders
│   └── scaler.pkl             ← Feature scaler
├── outputs/
│   ├── predictions.csv        ← Batch predictions
│   ├── model_comparison.csv   ← All model scores
│   ├── feature_importances.csv
│   ├── best_model_metrics.json
│   ├── data_overview.png      ← Dataset visualizations
│   ├── model_comparison.png   ← Model comparison chart
│   ├── model_performance.png  ← ROC, PR, confusion matrix
│   └── feature_importances.png
└── src/
    ├── generate_data.py       ← Synthetic data generation
    ├── preprocess.py          ← Feature engineering & preprocessing
    ├── train.py               ← Model training & evaluation
    ├── visualize.py           ← Charts and plots
    └── predict.py             ← Inference / scoring
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline
```bash
python main.py
```

This will:
- Generate 5,000 synthetic insurance claims (~15% fraud rate)
- Engineer features and preprocess data
- Train 4 models (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting)
- Select the best model by ROC-AUC
- Generate all charts and reports
- Run batch predictions on the full dataset

---

## 🔍 Predict New Claims

```python
from src.predict import predict_single

claim = {
    'claim_id': 'CLM123456',
    'age': 35,
    'policy_years': 1.5,
    'num_claims_history': 4,
    'claim_amount': 45000,
    'injury_severity': 5,
    'num_witnesses': 0,
    'police_report_filed': 0,
    'days_to_report': 18,
    'vehicle_age': 14,
    'num_policy_changes': 3,
    'premium_amount': 850,
    'deductible': 500,
    'insured_income': 30000,
    'claim_to_premium_ratio': 52.9,
    'accident_hour': 3,
    'weekend_accident': 1,
    'multiple_claimants': 1,
    'attorney_involved': 1,
    'previous_fraud_flag': 1,
    'vehicle_type': 'Sports',
}

result = predict_single(claim)
print(result)
# → {'fraud_prediction': 1, 'fraud_probability': 0.92, 'risk_level': 'Critical', ...}
```

---

## 📊 Features Used

| Feature | Description |
|---|---|
| `age` | Insured person's age |
| `policy_years` | How long they've held the policy |
| `num_claims_history` | Prior claims count |
| `claim_amount` | Amount claimed ($) |
| `injury_severity` | Severity rating 1–5 |
| `num_witnesses` | Number of witnesses |
| `police_report_filed` | Was a police report filed? |
| `days_to_report` | Days between accident and claim |
| `attorney_involved` | Did they hire an attorney? |
| `multiple_claimants` | Multiple people claiming? |
| `previous_fraud_flag` | Prior fraud history |
| `claim_to_premium_ratio` | Claim amount / annual premium |
| `vehicle_age` | Age of vehicle |
| `vehicle_type` | Sedan / SUV / Truck / Sports / Van |
| `insured_income` | Annual income |
| + engineered features | suspicion_score, late_night_accident, etc. |

---

## 📈 Model Performance (typical)

| Model | ROC-AUC | F1 (Fraud) | Recall |
|---|---|---|---|
| Gradient Boosting | ~0.95 | ~0.78 | ~0.80 |
| Random Forest | ~0.94 | ~0.76 | ~0.79 |
| Logistic Regression | ~0.88 | ~0.64 | ~0.75 |
| Decision Tree | ~0.85 | ~0.68 | ~0.70 |

---

## ⚙️ Adjusting the Detection Threshold

Lower the threshold to catch more fraud (at the cost of more false positives):

```python
# More sensitive — flags more claims as suspicious
results = batch_score_csv("data/insurance_claims.csv", "outputs/predictions.csv", threshold=0.3)
```
