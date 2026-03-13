"""
Insurance Fraud Detection - Model Training
Trains and evaluates multiple ML models, selects the best one
"""

import pandas as pd
import numpy as np
import joblib
import os
import json
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    f1_score, precision_score, recall_score, average_precision_score
)
from sklearn.utils.class_weight import compute_class_weight

from preprocess import prepare_train_test


def get_models():
    """Return candidate models to evaluate."""
    return {
        "Logistic Regression": LogisticRegression(
            class_weight='balanced', max_iter=1000, random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8, class_weight='balanced', random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=12, class_weight='balanced',
            min_samples_leaf=5, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.05,
            subsample=0.8, random_state=42
        ),
    }


def evaluate_model(model, X_test, y_test, model_name="Model"):
    """Compute comprehensive evaluation metrics."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": model_name,
        "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
        "avg_precision": round(average_precision_score(y_test, y_prob), 4),
        "f1_fraud": round(f1_score(y_test, y_pred, pos_label=1), 4),
        "precision_fraud": round(precision_score(y_test, y_pred, pos_label=1, zero_division=0), 4),
        "recall_fraud": round(recall_score(y_test, y_pred, pos_label=1), 4),
        "f1_macro": round(f1_score(y_test, y_pred, average='macro'), 4),
    }

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    metrics['true_negatives']  = int(tn)
    metrics['false_positives'] = int(fp)
    metrics['false_negatives'] = int(fn)
    metrics['true_positives']  = int(tp)

    return metrics, y_pred, y_prob


def train_all_models(X_train, X_test, y_train, y_test):
    """Train all candidate models and return results."""
    models = get_models()
    results = []
    trained_models = {}

    print("\n" + "="*60)
    print("TRAINING MODELS")
    print("="*60)

    for name, model in models.items():
        print(f"\nTraining: {name}...")
        model.fit(X_train, y_train)
        metrics, y_pred, y_prob = evaluate_model(model, X_test, y_test, name)
        results.append(metrics)
        trained_models[name] = model

        print(f"  ROC-AUC        : {metrics['roc_auc']:.4f}")
        print(f"  Avg Precision  : {metrics['avg_precision']:.4f}")
        print(f"  F1 (Fraud)     : {metrics['f1_fraud']:.4f}")
        print(f"  Precision      : {metrics['precision_fraud']:.4f}")
        print(f"  Recall         : {metrics['recall_fraud']:.4f}")

    return results, trained_models


def select_best_model(results, trained_models):
    """Select the best model based on ROC-AUC score."""
    best = max(results, key=lambda x: x['roc_auc'])
    best_name = best['model']
    best_model = trained_models[best_name]
    print(f"\n{'='*60}")
    print(f"BEST MODEL: {best_name}")
    print(f"  ROC-AUC   : {best['roc_auc']:.4f}")
    print(f"  F1 (Fraud): {best['f1_fraud']:.4f}")
    print(f"  Recall    : {best['recall_fraud']:.4f}")
    print("="*60)
    return best_model, best_name, best


def get_feature_importance(model, feature_names, model_name):
    """Extract feature importances where available."""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0])
    else:
        return None

    fi_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False).reset_index(drop=True)

    return fi_df


def run_training(data_path="data/insurance_claims.csv"):
    """Full training pipeline."""
    # Prepare data
    X_train, X_test, y_train, y_test, encoders, scaler = prepare_train_test(data_path)

    # Train models
    results, trained_models = train_all_models(X_train, X_test, y_train, y_test)

    # Select best
    best_model, best_name, best_metrics = select_best_model(results, trained_models)

    # Save best model
    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, "models/best_model.pkl")
    print(f"\nBest model saved: models/best_model.pkl")

    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv("outputs/model_comparison.csv", index=False)

    # Save metrics
    with open("outputs/best_model_metrics.json", "w") as f:
        json.dump({**best_metrics, "model_name": best_name}, f, indent=2)

    # Feature importances
    fi = get_feature_importance(best_model, list(X_train.columns), best_name)
    if fi is not None:
        fi.to_csv("outputs/feature_importances.csv", index=False)
        print("\nTop 10 Most Important Features:")
        print(fi.head(10).to_string(index=False))

    # Full classification report
    y_pred = best_model.predict(X_test)
    print("\nClassification Report (Best Model):")
    print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Fraud']))

    return best_model, results, X_train.columns.tolist()


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    best_model, results, features = run_training()
