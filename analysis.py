"""
Customer Churn Analysis - Core analysis pipeline
Produces: cleaned data, EDA charts, statistical test results, model outputs
Run: python analysis.py
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, roc_curve, accuracy_score,
                              precision_score, recall_score, f1_score)
from sklearn.cluster import KMeans
import json, warnings
warnings.filterwarnings('ignore')

plt.rcParams['figure.dpi'] = 150
sns.set_style("whitegrid")
PALETTE = {"stay": "#2E86AB", "churn": "#E63946", "accent": "#F4A261", "neutral": "#264653"}

IMG = "/home/claude/capstone/images/"
DATA = "/home/claude/capstone/data/"

# ---------------- 1. LOAD & CLEAN ----------------
df = pd.read_csv(DATA + "raw_data.csv")

quality_report = {
    'initial_rows': len(df),
    'initial_cols': df.shape[1],
    'missing_values': df.isnull().sum().to_dict(),
    'duplicate_rows': int(df.duplicated().sum()),
    'duplicate_customer_ids': int(df['CustomerID'].duplicated().sum()),
    'negative_tenure': int((df['Tenure'] < 0).sum()),
    'negative_charges': int((df['MonthlyCharges'] < 0).sum()),
}

df = df.drop_duplicates(subset='CustomerID').dropna()

df['AvgMonthlySpend'] = (df['TotalCharges'] / df['Tenure'].replace(0, 1)).round(2)

def tenure_bucket(t):
    if t <= 12: return '0-1 yr'
    elif t <= 24: return '1-2 yr'
    elif t <= 48: return '2-4 yr'
    return '4+ yr'
df['TenureGroup'] = df['Tenure'].apply(tenure_bucket)

def charge_bucket(c):
    if c < 60: return 'Low (<$60)'
    elif c < 120: return 'Medium ($60-120)'
    return 'High ($120+)'
df['ChargeGroup'] = df['MonthlyCharges'].apply(charge_bucket)

quality_report['final_rows'] = len(df)
quality_report['engineered_features'] = ['AvgMonthlySpend', 'TenureGroup', 'ChargeGroup']

with open(DATA + "data_quality_report.json", "w") as f:
    json.dump(quality_report, f, indent=2)
print("=== DATA QUALITY REPORT ===")
print(json.dumps(quality_report, indent=2))

df['ChurnLabel'] = df['Churn'].map({0: 'Retained', 1: 'Churned'})

# ---------------- 2. EDA VISUALIZATIONS ----------------
# Fig 1: churn rate donut
fig, ax = plt.subplots(figsize=(6, 6))
counts = df['ChurnLabel'].value_counts()
ax.pie(counts, labels=counts.index, autopct='%1.1f%%',
       colors=[PALETTE['stay'], PALETTE['churn']], startangle=90,
       pctdistance=0.8, wedgeprops=dict(width=0.4, edgecolor='white'))
ax.set_title('Overall Customer Churn Rate (n=500)', fontsize=14, fontweight='bold')
plt.tight_layout(); plt.savefig(IMG + "01_churn_rate.png", bbox_inches='tight'); plt.close()

# Fig 2: churn by contract
fig, ax = plt.subplots(figsize=(8, 5))
ct = (pd.crosstab(df['Contract'], df['Churn'], normalize='index') * 100).reindex(
    ['Month-to-month', 'One year', 'Two year'])
ct[1].plot(kind='bar', ax=ax, color=PALETTE['churn'], width=0.6)
ax.set_ylabel('Churn Rate (%)'); ax.set_xlabel('Contract Type')
ax.set_title('Churn Rate by Contract Type', fontsize=14, fontweight='bold')
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
for i, v in enumerate(ct[1]):
    ax.text(i, v + 0.5, f'{v:.1f}%', ha='center', fontweight='bold')
plt.tight_layout(); plt.savefig(IMG + "02_churn_by_contract.png", bbox_inches='tight'); plt.close()

# Fig 3: tenure boxplot
fig, ax = plt.subplots(figsize=(8, 5))
sns.boxplot(data=df, x='ChurnLabel', y='Tenure', ax=ax,
            palette=[PALETTE['stay'], PALETTE['churn']])
ax.set_title('Customer Tenure Distribution: Retained vs Churned', fontsize=14, fontweight='bold')
ax.set_xlabel(''); ax.set_ylabel('Tenure (months)')
plt.tight_layout(); plt.savefig(IMG + "03_tenure_boxplot.png", bbox_inches='tight'); plt.close()

# Fig 4: churn by payment method
fig, ax = plt.subplots(figsize=(8, 5))
pm = (pd.crosstab(df['PaymentMethod'], df['Churn'], normalize='index')[1]
      .sort_values(ascending=False) * 100)
pm.plot(kind='barh', ax=ax, color=PALETTE['neutral'])
ax.set_xlabel('Churn Rate (%)')
ax.set_title('Churn Rate by Payment Method', fontsize=14, fontweight='bold')
for i, v in enumerate(pm):
    ax.text(v + 0.3, i, f'{v:.1f}%', va='center', fontweight='bold')
plt.tight_layout(); plt.savefig(IMG + "04_churn_by_payment.png", bbox_inches='tight'); plt.close()

# Fig 5: monthly charges KDE
fig, ax = plt.subplots(figsize=(8, 5))
sns.kdeplot(data=df, x='MonthlyCharges', hue='ChurnLabel', fill=True, ax=ax,
            palette={'Retained': PALETTE['stay'], 'Churned': PALETTE['churn']}, alpha=0.5)
ax.set_title('Monthly Charges Distribution by Churn Status', fontsize=14, fontweight='bold')
ax.set_xlabel('Monthly Charges ($)')
plt.tight_layout(); plt.savefig(IMG + "05_monthly_charges_dist.png", bbox_inches='tight'); plt.close()

# Fig 6: correlation heatmap
fig, ax = plt.subplots(figsize=(7, 6))
num_cols = ['Tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen', 'AvgMonthlySpend', 'Churn']
sns.heatmap(df[num_cols].corr(), annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            ax=ax, square=True, linewidths=0.5)
ax.set_title('Correlation Matrix of Numeric Features', fontsize=14, fontweight='bold')
plt.tight_layout(); plt.savefig(IMG + "06_correlation_heatmap.png", bbox_inches='tight'); plt.close()

# Fig 7: senior / paperless
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
sc = pd.crosstab(df['SeniorCitizen'], df['Churn'], normalize='index')[1] * 100
sc.index = ['Non-Senior', 'Senior']
sc.plot(kind='bar', ax=axes[0], color=[PALETTE['stay'], PALETTE['accent']])
axes[0].set_title('Churn Rate: Senior vs Non-Senior'); axes[0].set_ylabel('Churn Rate (%)')
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=0)
for i, v in enumerate(sc): axes[0].text(i, v + 0.5, f'{v:.1f}%', ha='center', fontweight='bold')
pb = pd.crosstab(df['PaperlessBilling'], df['Churn'], normalize='index')[1] * 100
pb.plot(kind='bar', ax=axes[1], color=[PALETTE['stay'], PALETTE['accent']])
axes[1].set_title('Churn Rate: Paperless Billing'); axes[1].set_ylabel('Churn Rate (%)')
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0)
for i, v in enumerate(pb): axes[1].text(i, v + 0.5, f'{v:.1f}%', ha='center', fontweight='bold')
plt.tight_layout(); plt.savefig(IMG + "07_senior_paperless.png", bbox_inches='tight'); plt.close()
print("EDA charts saved (7 charts).")

# ---------------- 3. HYPOTHESIS TESTS ----------------
stat_results = {}
chi2, p, dof, _ = stats.chi2_contingency(pd.crosstab(df['Contract'], df['Churn']))
stat_results['chi2_contract_churn'] = {'chi2': round(chi2, 3), 'p_value': round(p, 5),
                                        'dof': dof, 'significant_at_0.05': bool(p < 0.05)}
chi2p, pp, dofp, _ = stats.chi2_contingency(pd.crosstab(df['PaymentMethod'], df['Churn']))
stat_results['chi2_payment_churn'] = {'chi2': round(chi2p, 3), 'p_value': round(pp, 5),
                                       'dof': dofp, 'significant_at_0.05': bool(pp < 0.05)}
churned, retained = df[df['Churn'] == 1]['Tenure'], df[df['Churn'] == 0]['Tenure']
t_stat, t_p = stats.ttest_ind(churned, retained, equal_var=False)
stat_results['ttest_tenure'] = {'t_stat': round(t_stat, 3), 'p_value': round(t_p, 5),
                                 'mean_churned': round(churned.mean(), 2),
                                 'mean_retained': round(retained.mean(), 2),
                                 'significant_at_0.05': bool(t_p < 0.05)}
mc_churn, mc_stay = df[df['Churn'] == 1]['MonthlyCharges'], df[df['Churn'] == 0]['MonthlyCharges']
t2, p2 = stats.ttest_ind(mc_churn, mc_stay, equal_var=False)
stat_results['ttest_monthlycharges'] = {'t_stat': round(t2, 3), 'p_value': round(p2, 5),
                                         'mean_churned': round(mc_churn.mean(), 2),
                                         'mean_retained': round(mc_stay.mean(), 2),
                                         'significant_at_0.05': bool(p2 < 0.05)}
print("=== STATISTICAL TEST RESULTS ===")
print(json.dumps(stat_results, indent=2))

# ---------------- 4. PREDICTIVE MODELING ----------------
model_df = df.copy()
for col in ['Contract', 'PaymentMethod', 'PaperlessBilling']:
    model_df[col + '_enc'] = LabelEncoder().fit_transform(model_df[col])

features = ['Tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen',
            'Contract_enc', 'PaymentMethod_enc', 'PaperlessBilling_enc']
X, y = model_df[features], model_df['Churn']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25,
                                                      random_state=42, stratify=y)
scaler = StandardScaler()
X_train_s, X_test_s = scaler.fit_transform(X_train), scaler.transform(X_test)

logreg = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
logreg.fit(X_train_s, y_train)
y_pred_lr, y_prob_lr = logreg.predict(X_test_s), logreg.predict_proba(X_test_s)[:, 1]

rf = RandomForestClassifier(n_estimators=200, max_depth=6, class_weight='balanced', random_state=42)
rf.fit(X_train, y_train)
y_pred_rf, y_prob_rf = rf.predict(X_test), rf.predict_proba(X_test)[:, 1]

model_results = {}
for name, y_pred, y_prob in [('LogisticRegression', y_pred_lr, y_prob_lr),
                               ('RandomForest', y_pred_rf, y_prob_rf)]:
    model_results[name] = {
        'accuracy': round(accuracy_score(y_test, y_pred), 3),
        'precision': round(precision_score(y_test, y_pred), 3),
        'recall': round(recall_score(y_test, y_pred), 3),
        'f1': round(f1_score(y_test, y_pred), 3),
        'roc_auc': round(roc_auc_score(y_test, y_prob), 3)}
print("=== MODEL PERFORMANCE ===")
print(json.dumps(model_results, indent=2))

with open(DATA + "model_results.json", "w") as f:
    json.dump({'stat_tests': stat_results, 'model_performance': model_results}, f, indent=2)

# Fig 8: feature importance (labels assigned positionally to match `features`)
fig, ax = plt.subplots(figsize=(8, 5))
feature_labels = ['Tenure', 'Monthly Charges', 'Total Charges', 'Senior Citizen',
                   'Contract Type', 'Payment Method', 'Paperless Billing']
imp = pd.Series(rf.feature_importances_, index=feature_labels)
imp.sort_values().plot(kind='barh', ax=ax, color=PALETTE['neutral'])
ax.set_title('Feature Importance for Predicting Churn (Random Forest)', fontsize=14, fontweight='bold')
ax.set_xlabel('Importance Score')
plt.tight_layout(); plt.savefig(IMG + "08_feature_importance.png", bbox_inches='tight'); plt.close()

# Fig 9: ROC curves
fig, ax = plt.subplots(figsize=(7, 6))
for name, y_prob, color in [('Logistic Regression', y_prob_lr, PALETTE['stay']),
                              ('Random Forest', y_prob_rf, PALETTE['churn'])]:
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    ax.plot(fpr, tpr, label=f'{name} (AUC={roc_auc_score(y_test, y_prob):.2f})',
            color=color, linewidth=2)
ax.plot([0, 1], [0, 1], 'k--', alpha=0.4, label='Random Baseline')
ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curve Comparison: Churn Prediction Models', fontsize=14, fontweight='bold')
ax.legend(loc='lower right')
plt.tight_layout(); plt.savefig(IMG + "09_roc_curve.png", bbox_inches='tight'); plt.close()

# ---------------- 5. SEGMENTATION ----------------
seg_scaled = StandardScaler().fit_transform(df[['Tenure', 'MonthlyCharges', 'TotalCharges']])
df['Segment'] = KMeans(n_clusters=4, random_state=42, n_init=10).fit_predict(seg_scaled)
seg_summary = df.groupby('Segment').agg(
    Customers=('CustomerID', 'count'), AvgTenure=('Tenure', 'mean'),
    AvgMonthlyCharges=('MonthlyCharges', 'mean'), ChurnRate=('Churn', 'mean')).round(2)
seg_summary['ChurnRate'] = (seg_summary['ChurnRate'] * 100).round(1)
print("=== CUSTOMER SEGMENTS ===")
print(seg_summary)
seg_summary.to_csv(DATA + "segment_summary.csv")

# Fig 10: segments scatter
fig, ax = plt.subplots(figsize=(8, 6))
scatter = ax.scatter(df['Tenure'], df['MonthlyCharges'], c=df['Segment'], cmap='viridis',
                      alpha=0.7, s=40, edgecolor='white', linewidth=0.3)
ax.set_xlabel('Tenure (months)'); ax.set_ylabel('Monthly Charges ($)')
ax.set_title('Customer Segments (K-Means Clustering, k=4)', fontsize=14, fontweight='bold')
ax.add_artist(ax.legend(*scatter.legend_elements(), title="Segment", loc="upper right"))
plt.tight_layout(); plt.savefig(IMG + "10_segments.png", bbox_inches='tight'); plt.close()

df.to_csv(DATA + "cleaned_data.csv", index=False)
print("\nAll analysis complete. Charts and data saved.")
