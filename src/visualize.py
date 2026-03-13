"""
Insurance Fraud Detection - Visualization & Reporting
Generates plots and visual analysis of model performance
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score
)

# Style config
plt.rcParams['figure.dpi'] = 120
plt.rcParams['font.family'] = 'DejaVu Sans'
sns.set_style("whitegrid")
COLORS = {'fraud': '#E74C3C', 'legit': '#2ECC71', 'primary': '#3498DB', 'dark': '#2C3E50'}


def plot_data_overview(df, save_dir="outputs"):
    """Plot dataset statistics and distributions."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle('Insurance Claims Dataset Overview', fontsize=16, fontweight='bold', y=1.01)

    # 1. Fraud distribution
    ax = axes[0, 0]
    counts = df['is_fraud'].value_counts()
    bars = ax.bar(['Legitimate', 'Fraud'], counts.values,
                  color=[COLORS['legit'], COLORS['fraud']], edgecolor='white', linewidth=1.5)
    ax.set_title('Class Distribution', fontweight='bold')
    ax.set_ylabel('Count')
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                f'{val:,}\n({val/len(df)*100:.1f}%)', ha='center', va='bottom', fontsize=10)
    ax.set_ylim(0, counts.max() * 1.2)

    # 2. Claim amount by fraud
    ax = axes[0, 1]
    for label, color, name in [(0, COLORS['legit'], 'Legitimate'), (1, COLORS['fraud'], 'Fraud')]:
        data = df[df['is_fraud'] == label]['claim_amount']
        ax.hist(data, bins=40, alpha=0.6, color=color, label=name, density=True)
    ax.set_title('Claim Amount Distribution', fontweight='bold')
    ax.set_xlabel('Claim Amount ($)')
    ax.set_ylabel('Density')
    ax.legend()
    ax.set_xlim(0, 200000)

    # 3. Days to report
    ax = axes[0, 2]
    for label, color, name in [(0, COLORS['legit'], 'Legitimate'), (1, COLORS['fraud'], 'Fraud')]:
        data = df[df['is_fraud'] == label]['days_to_report'].clip(0, 30)
        ax.hist(data, bins=20, alpha=0.6, color=color, label=name, density=True)
    ax.set_title('Days to Report Claim', fontweight='bold')
    ax.set_xlabel('Days')
    ax.set_ylabel('Density')
    ax.legend()

    # 4. Attorney involvement
    ax = axes[1, 0]
    attorney_fraud = df.groupby(['attorney_involved', 'is_fraud']).size().unstack()
    attorney_fraud.plot(kind='bar', ax=ax, color=[COLORS['legit'], COLORS['fraud']],
                       edgecolor='white', rot=0)
    ax.set_title('Attorney Involvement vs Fraud', fontweight='bold')
    ax.set_xticklabels(['No Attorney', 'Attorney Involved'])
    ax.set_ylabel('Count')
    ax.legend(['Legitimate', 'Fraud'])

    # 5. Claims history
    ax = axes[1, 1]
    fraud_rate = df.groupby('num_claims_history')['is_fraud'].mean() * 100
    fraud_rate = fraud_rate[fraud_rate.index <= 8]
    ax.bar(fraud_rate.index, fraud_rate.values, color=COLORS['primary'], edgecolor='white')
    ax.set_title('Fraud Rate by Claims History', fontweight='bold')
    ax.set_xlabel('Number of Previous Claims')
    ax.set_ylabel('Fraud Rate (%)')

    # 6. Correlation heatmap (numeric only)
    ax = axes[1, 2]
    num_cols = ['claim_amount', 'days_to_report', 'num_witnesses',
                'attorney_involved', 'multiple_claimants', 'previous_fraud_flag', 'is_fraud']
    corr = df[num_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, ax=ax, mask=mask, annot=True, fmt='.2f', cmap='RdYlGn',
                center=0, square=True, linewidths=0.5, annot_kws={'size': 7},
                cbar_kws={'shrink': 0.8})
    ax.set_title('Feature Correlations', fontweight='bold')
    ax.tick_params(labelsize=7)

    plt.tight_layout()
    path = os.path.join(save_dir, "data_overview.png")
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


def plot_model_comparison(results_df, save_dir="outputs"):
    """Bar chart comparing model metrics."""
    metrics = ['roc_auc', 'avg_precision', 'f1_fraud', 'recall_fraud', 'precision_fraud']
    metric_labels = ['ROC-AUC', 'Avg Precision', 'F1 (Fraud)', 'Recall', 'Precision']

    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(len(metrics))
    n_models = len(results_df)
    width = 0.18
    palette = ['#3498DB', '#E74C3C', '#2ECC71', '#9B59B6']

    for i, (_, row) in enumerate(results_df.iterrows()):
        vals = [row[m] for m in metrics]
        bars = ax.bar(x + i * width, vals, width, label=row['model'],
                      color=palette[i % len(palette)], edgecolor='white', linewidth=0.8)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=7.5, rotation=45)

    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(x + width * (n_models - 1) / 2)
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.set_ylabel('Score', fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.legend(loc='upper right', framealpha=0.9)
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.4, linewidth=0.8)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, "model_comparison.png")
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


def plot_model_performance(model, X_test, y_test, model_name, save_dir="outputs"):
    """Confusion matrix, ROC curve, PR curve, and score distribution."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    fig = plt.figure(figsize=(16, 12))
    fig.suptitle(f'Model Performance: {model_name}', fontsize=15, fontweight='bold')
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)

    # 1. Confusion Matrix
    ax1 = fig.add_subplot(gs[0, 0])
    cm = confusion_matrix(y_test, y_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1)[:, np.newaxis] * 100
    annot = np.array([[f'{v}\n({p:.1f}%)' for v, p in zip(row_v, row_p)]
                      for row_v, row_p in zip(cm, cm_pct)])
    sns.heatmap(cm, annot=annot, fmt='', cmap='Blues', ax=ax1,
                xticklabels=['Legitimate', 'Fraud'], yticklabels=['Legitimate', 'Fraud'],
                linewidths=1, linecolor='white', cbar=False, annot_kws={'size': 11})
    ax1.set_title('Confusion Matrix', fontweight='bold', fontsize=12)
    ax1.set_ylabel('Actual', fontsize=11)
    ax1.set_xlabel('Predicted', fontsize=11)

    # 2. ROC Curve
    ax2 = fig.add_subplot(gs[0, 1])
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    ax2.plot(fpr, tpr, color=COLORS['primary'], lw=2.5, label=f'ROC (AUC = {roc_auc:.3f})')
    ax2.fill_between(fpr, tpr, alpha=0.1, color=COLORS['primary'])
    ax2.plot([0, 1], [0, 1], 'k--', lw=1.2, label='Random Classifier')
    ax2.set_title('ROC Curve', fontweight='bold', fontsize=12)
    ax2.set_xlabel('False Positive Rate', fontsize=11)
    ax2.set_ylabel('True Positive Rate', fontsize=11)
    ax2.legend(loc='lower right')
    ax2.grid(alpha=0.3)

    # 3. Precision-Recall Curve
    ax3 = fig.add_subplot(gs[1, 0])
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    ap = average_precision_score(y_test, y_prob)
    ax3.plot(recall, precision, color=COLORS['fraud'], lw=2.5, label=f'PR (AP = {ap:.3f})')
    ax3.fill_between(recall, precision, alpha=0.1, color=COLORS['fraud'])
    baseline = y_test.mean()
    ax3.axhline(y=baseline, color='gray', linestyle='--', lw=1.2, label=f'Baseline ({baseline:.2f})')
    ax3.set_title('Precision-Recall Curve', fontweight='bold', fontsize=12)
    ax3.set_xlabel('Recall', fontsize=11)
    ax3.set_ylabel('Precision', fontsize=11)
    ax3.legend()
    ax3.grid(alpha=0.3)

    # 4. Score Distribution
    ax4 = fig.add_subplot(gs[1, 1])
    legit_scores = y_prob[y_test == 0]
    fraud_scores = y_prob[y_test == 1]
    ax4.hist(legit_scores, bins=40, alpha=0.6, color=COLORS['legit'],
             label='Legitimate', density=True)
    ax4.hist(fraud_scores, bins=40, alpha=0.6, color=COLORS['fraud'],
             label='Fraud', density=True)
    ax4.axvline(x=0.5, color='black', linestyle='--', lw=1.5, label='Threshold (0.5)')
    ax4.set_title('Fraud Probability Distribution', fontweight='bold', fontsize=12)
    ax4.set_xlabel('Predicted Fraud Probability', fontsize=11)
    ax4.set_ylabel('Density', fontsize=11)
    ax4.legend()
    ax4.grid(alpha=0.3)

    path = os.path.join(save_dir, "model_performance.png")
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


def plot_feature_importances(fi_df, top_n=15, save_dir="outputs"):
    """Horizontal bar chart of top feature importances."""
    top = fi_df.head(top_n).copy()
    top = top.sort_values('importance')

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = [COLORS['fraud'] if top['importance'].max() == v else COLORS['primary']
              for v in top['importance'].values]
    bars = ax.barh(top['feature'], top['importance'], color=colors, edgecolor='white', height=0.7)

    for bar, val in zip(bars, top['importance'].values):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                f'{val:.4f}', va='center', ha='left', fontsize=9)

    ax.set_title(f'Top {top_n} Feature Importances', fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel('Importance Score', fontsize=11)
    ax.grid(axis='x', alpha=0.3)
    ax.set_xlim(0, top['importance'].max() * 1.18)

    plt.tight_layout()
    path = os.path.join(save_dir, "feature_importances.png")
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from preprocess import prepare_train_test

    os.makedirs("outputs", exist_ok=True)

    print("Generating visualizations...")

    df = pd.read_csv("data/insurance_claims.csv")
    plot_data_overview(df)

    results_df = pd.read_csv("outputs/model_comparison.csv")
    plot_model_comparison(results_df)

    model = joblib.load("models/best_model.pkl")
    X_train, X_test, y_train, y_test, _, _ = prepare_train_test()
    import json
    with open("outputs/best_model_metrics.json") as f:
        meta = json.load(f)
    plot_model_performance(model, X_test, y_test, meta.get("model_name", "Best Model"))

    fi_df = pd.read_csv("outputs/feature_importances.csv")
    plot_feature_importances(fi_df)

    print("\nAll visualizations generated!")
