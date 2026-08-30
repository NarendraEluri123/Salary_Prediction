# =============================================================
#  Employee Salary Prediction -- Standalone Runner
#  Runs all notebook steps and saves 7 plots to output_plots/
# =============================================================

import sys, os, warnings
# Force UTF-8 output so Windows consoles don't choke on special chars
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')   # Non-interactive backend -- saves plots as PNG
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 5)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    classification_report, ConfusionMatrixDisplay
)

os.makedirs('output_plots', exist_ok=True)
print('[OK] All libraries imported successfully!')

# =============================================================
#  STEP 2 -- Load Dataset
# =============================================================
COLUMN_NAMES = [
    'age', 'workclass', 'fnlwgt', 'education', 'education-num',
    'marital-status', 'occupation', 'relationship', 'race', 'sex',
    'capital-gain', 'capital-loss', 'hours-per-week', 'native-country', 'income'
]

UCI_URL = 'https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data'

try:
    df = pd.read_csv(UCI_URL, header=None, names=COLUMN_NAMES,
                     na_values=' ?', skipinitialspace=True)
    print(f'[OK] Dataset loaded from UCI -- {df.shape[0]:,} rows x {df.shape[1]} columns')
except Exception as exc:
    print(f'[WARN] Could not reach UCI ({exc}). Generating sample dataset...')
    np.random.seed(42)
    n = 1000
    df = pd.DataFrame({
        'age':            np.random.randint(18, 75, n),
        'workclass':      np.random.choice(
                            ['Private','Self-emp-not-inc','Local-gov',
                             'State-gov','Federal-gov', np.nan], n,
                            p=[0.70,0.08,0.07,0.05,0.05,0.05]),
        'fnlwgt':         np.random.randint(10000, 1500000, n),
        'education':      np.random.choice(
                            ['Bachelors','HS-grad','Some-college',
                             'Masters','Assoc-acdm','11th'], n),
        'education-num':  np.random.randint(1, 16, n),
        'marital-status': np.random.choice(
                            ['Married-civ-spouse','Never-married',
                             'Divorced','Separated'], n),
        'occupation':     np.random.choice(
                            ['Exec-managerial','Prof-specialty',
                             'Craft-repair','Sales','Adm-clerical',
                             np.nan], n, p=[0.15,0.20,0.15,0.15,0.30,0.05]),
        'relationship':   np.random.choice(
                            ['Husband','Not-in-family','Wife',
                             'Own-child','Unmarried'], n),
        'race':           np.random.choice(
                            ['White','Black','Asian-Pac-Islander','Other'],
                            n, p=[0.85,0.09,0.04,0.02]),
        'sex':            np.random.choice(['Male','Female'], n, p=[0.67,0.33]),
        'capital-gain':   np.random.choice([0,5178,15024,7688], n,
                                           p=[0.92,0.03,0.03,0.02]),
        'capital-loss':   np.random.choice([0,1902,2042,1887], n,
                                           p=[0.95,0.02,0.02,0.01]),
        'hours-per-week': np.random.randint(10, 80, n),
        'native-country': np.random.choice(
                            ['United-States','Mexico','India',
                             'Philippines', np.nan], n,
                            p=[0.88,0.05,0.03,0.02,0.02]),
        'income':         np.random.choice(['<=50K','>50K'], n, p=[0.75,0.25])
    })
    print(f'[OK] Sample dataset created -- {df.shape[0]:,} rows x {df.shape[1]} columns')

print('\n--- First 5 rows ---')
print(df.head().to_string())

# =============================================================
#  STEP 3 -- EDA
# =============================================================
print(f'\n[INFO] Shape: {df.shape[0]:,} rows x {df.shape[1]} columns')
print('\n[INFO] Data types:')
print(df.dtypes.to_string())
print('\n[INFO] Statistical summary:')
print(df.describe().to_string())

# Missing values
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({'Count': missing, 'Pct': missing_pct})
missing_df = missing_df[missing_df['Count'] > 0]
if missing_df.empty:
    print('\n[OK] No missing values found!')
else:
    print('\n[WARN] Missing Values:')
    print(missing_df.to_string())

# Target distribution
income_counts = df['income'].value_counts()
income_pct    = df['income'].value_counts(normalize=True) * 100
print('\n[INFO] Income Distribution:')
for label in income_counts.index:
    print(f'   {label}: {income_counts[label]:,} ({income_pct[label]:.1f}%)')

# -- Plot 1: Income Distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.countplot(x='income', data=df, palette=['#3b82d4','#e05c5c'], ax=axes[0])
axes[0].set_title('Income Class Distribution', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Income Class'); axes[0].set_ylabel('Count')
for p in axes[0].patches:
    axes[0].annotate(f'{int(p.get_height()):,}',
                     (p.get_x()+p.get_width()/2., p.get_height()),
                     ha='center', va='bottom', fontsize=11)
axes[1].pie(income_counts, labels=income_counts.index, autopct='%1.1f%%',
            colors=['#3b82d4','#e05c5c'], startangle=90)
axes[1].set_title('Income Class Share', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('output_plots/01_income_distribution.png', dpi=120, bbox_inches='tight')
plt.close()
print('[PLOT] Saved: output_plots/01_income_distribution.png')

# -- Plot 2: Numeric Histograms
numeric_cols = ['age','education-num','hours-per-week','capital-gain','capital-loss']
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()
for i, col in enumerate(numeric_cols):
    axes[i].hist(df[col].dropna(), bins=30, color='#3b82d4', edgecolor='white', alpha=0.8)
    axes[i].set_title(f'Distribution of {col}', fontsize=11, fontweight='bold')
    axes[i].set_xlabel(col); axes[i].set_ylabel('Frequency')
axes[5].axis('off')
plt.suptitle('Numeric Feature Distributions', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('output_plots/02_numeric_distributions.png', dpi=120, bbox_inches='tight')
plt.close()
print('[PLOT] Saved: output_plots/02_numeric_distributions.png')

# -- Plot 3: Correlation Heatmap
plt.figure(figsize=(9, 6))
corr_cols = ['age','fnlwgt','education-num','capital-gain','capital-loss','hours-per-week']
sns.heatmap(df[corr_cols].corr(), annot=True, fmt='.2f', cmap='Blues',
            linewidths=0.5, square=True)
plt.title('Correlation Heatmap', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('output_plots/03_correlation_heatmap.png', dpi=120, bbox_inches='tight')
plt.close()
print('[PLOT] Saved: output_plots/03_correlation_heatmap.png')

# =============================================================
#  STEP 4 -- Preprocessing
# =============================================================
print('\n' + '='*55)
print('  STEP 4 -- Preprocessing')
print('='*55)

df.drop(columns=['fnlwgt'], inplace=True)
print('[OK] Dropped "fnlwgt" column')

for col in df.select_dtypes(include='object').columns:
    df[col] = df[col].str.strip()
print('[OK] Stripped whitespace from text columns')

for col in ['workclass', 'occupation', 'native-country']:
    if col in df.columns and df[col].isnull().any():
        mode_val = df[col].mode()[0]
        df[col].fillna(mode_val, inplace=True)
        print(f'   Filled NaN in "{col}" with mode: "{mode_val}"')

print(f'[OK] Missing values remaining: {df.isnull().sum().sum()}')

# Encode target: >50K -> 1, <=50K -> 0
df['income'] = (df['income'].str.strip().str.replace('.','',regex=False) == '>50K').astype(int)
print('[OK] Target encoded: <=50K -> 0,  >50K -> 1')
print(df['income'].value_counts().to_string())

# Label-encode all remaining categorical columns
label_encoders = {}
for col in df.select_dtypes(include='object').columns:
    le_col = LabelEncoder()
    df[col] = le_col.fit_transform(df[col].astype(str))
    label_encoders[col] = le_col
print(f'[OK] Label-encoded {len(label_encoders)} categorical columns: {list(label_encoders.keys())}')

# =============================================================
#  STEP 5 -- Train-Test Split & Feature Scaling
# =============================================================
print('\n' + '='*55)
print('  STEP 5 -- Train-Test Split')
print('='*55)

X = df.drop(columns=['income'])
y = df['income']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f'[OK] Training set : {X_train.shape[0]:,} samples  ({X_train.shape[0]/len(X)*100:.0f}%)')
print(f'[OK] Test set     : {X_test.shape[0]:,} samples  ({X_test.shape[0]/len(X)*100:.0f}%)')

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
print('[OK] Features scaled using StandardScaler (fit on train only)')

# =============================================================
#  STEP 6 -- Model Training
# =============================================================
print('\n' + '='*55)
print('  STEP 6 -- Model Training')
print('='*55)

# Logistic Regression (uses scaled data)
lr_model = LogisticRegression(max_iter=500, random_state=42)
lr_model.fit(X_train_scaled, y_train)
lr_preds    = lr_model.predict(X_test_scaled)
lr_accuracy = accuracy_score(y_test, lr_preds)
print(f'[LR] Logistic Regression  --> Test Accuracy: {lr_accuracy*100:.2f}%')

# Random Forest (uses raw unscaled data)
rf_model = RandomForestClassifier(n_estimators=100, max_depth=15,
                                  random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)
rf_preds    = rf_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_preds)
print(f'[RF] Random Forest        --> Test Accuracy: {rf_accuracy*100:.2f}%')

# =============================================================
#  STEP 7 -- Evaluation
# =============================================================
print('\n' + '='*55)
print('  STEP 7 -- Model Evaluation')
print('='*55)

def evaluate_model(name, y_true, y_pred, cmap, fname):
    acc = accuracy_score(y_true, y_pred)
    print(f'\n  [{name}]')
    print(f'  Accuracy : {acc*100:.2f}%\n')
    print('  Classification Report:')
    print(classification_report(y_true, y_pred,
                                 target_names=['<=50K (0)', '>50K (1)']))
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f'  Confusion Matrix: TP={tp:,}  TN={tn:,}  FP={fp:,}  FN={fn:,}')
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(confusion_matrix=cm,
                           display_labels=['<=50K','>50K']).plot(
        ax=ax, colorbar=False, cmap=cmap)
    ax.set_title(f'{name}\nConfusion Matrix', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'output_plots/{fname}', dpi=120, bbox_inches='tight')
    plt.close()
    print(f'  [PLOT] Saved: output_plots/{fname}')

evaluate_model('Logistic Regression', y_test, lr_preds, 'Blues', '04_cm_logistic.png')
evaluate_model('Random Forest',       y_test, rf_preds, 'Greens','05_cm_rf.png')

# Accuracy comparison bar chart
plt.figure(figsize=(7, 4))
bars = plt.bar(['Logistic Regression','Random Forest'],
               [lr_accuracy*100, rf_accuracy*100],
               color=['#3b82d4','#22c55e'], edgecolor='white', width=0.4)
for bar, acc in zip(bars, [lr_accuracy*100, rf_accuracy*100]):
    plt.text(bar.get_x()+bar.get_width()/2., bar.get_height()-3,
             f'{acc:.2f}%', ha='center', va='top', fontsize=13,
             color='white', fontweight='bold')
plt.ylim(50, 100)
plt.title('Model Accuracy Comparison', fontsize=13, fontweight='bold')
plt.ylabel('Test Accuracy (%)')
plt.tight_layout()
plt.savefig('output_plots/06_accuracy_comparison.png', dpi=120, bbox_inches='tight')
plt.close()
print('\n[PLOT] Saved: output_plots/06_accuracy_comparison.png')

winner = 'Logistic Regression' if lr_accuracy >= rf_accuracy else 'Random Forest'
print(f'\n[RESULT] Best Model: {winner}  ({max(lr_accuracy, rf_accuracy)*100:.2f}%)')

# Feature importance chart
importance_df = pd.DataFrame({
    'Feature':    X.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=True)
plt.figure(figsize=(9, 6))
plt.barh(importance_df['Feature'], importance_df['Importance'],
         color='#3b82d4', edgecolor='white')
plt.title('Random Forest -- Feature Importances', fontsize=12, fontweight='bold')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('output_plots/07_feature_importance.png', dpi=120, bbox_inches='tight')
plt.close()
print('[PLOT] Saved: output_plots/07_feature_importance.png')

print('\nTop 5 Most Important Features:')
print(importance_df.sort_values('Importance', ascending=False).head(5).to_string(index=False))

# =============================================================
#  STEP 8 -- Predict Salary for New Employees
# =============================================================
print('\n' + '='*55)
print('  STEP 8 -- Salary Prediction for New Employees')
print('='*55)

feature_columns = X.columns.tolist()

def encode_employee(emp, label_encoders, feature_columns, scaler):
    row = {}
    for col in feature_columns:
        val = emp.get(col)
        if col in label_encoders:
            le_col = label_encoders[col]
            row[col] = le_col.transform([str(val)])[0] if str(val) in le_col.classes_ else 0
        else:
            row[col] = val
    df_row   = pd.DataFrame([row])[feature_columns]
    X_raw    = df_row.values
    X_scaled = scaler.transform(X_raw)
    return X_scaled, X_raw

def predict_employee(profile_name, emp):
    print(f'\n  {profile_name}')
    print('  ' + '-'*50)
    for k, v in emp.items():
        print(f'   {k:20s}: {v}')
    X_scaled, X_raw = encode_employee(emp, label_encoders, feature_columns, scaler)
    lr_pred  = lr_model.predict(X_scaled)[0]
    lr_proba = lr_model.predict_proba(X_scaled)[0]
    rf_pred  = rf_model.predict(X_raw)[0]
    rf_proba = rf_model.predict_proba(X_raw)[0]
    label_map = {0: '<=50K  (Lower Earner)', 1: '>50K   (Higher Earner)'}
    print(f'\n  Predictions:')
    print(f'   Logistic Regression : {label_map[lr_pred]}')
    print(f'     Confidence  <=50K: {lr_proba[0]*100:.1f}%   >50K: {lr_proba[1]*100:.1f}%')
    print(f'   Random Forest       : {label_map[rf_pred]}')
    print(f'     Confidence  <=50K: {rf_proba[0]*100:.1f}%   >50K: {rf_proba[1]*100:.1f}%')

# Profile A -- Senior Executive
predict_employee('Profile A -- Senior Exec (expected > 50K)', {
    'age': 45, 'workclass': 'Private', 'education': 'Bachelors',
    'education-num': 13, 'marital-status': 'Married-civ-spouse',
    'occupation': 'Exec-managerial', 'relationship': 'Husband',
    'race': 'White', 'sex': 'Male', 'capital-gain': 5178,
    'capital-loss': 0, 'hours-per-week': 50, 'native-country': 'United-States'
})

# Profile B -- Entry-level Part-time
predict_employee('Profile B -- Entry-Level Part-time (expected <= 50K)', {
    'age': 22, 'workclass': 'Private', 'education': '11th',
    'education-num': 7, 'marital-status': 'Never-married',
    'occupation': 'Adm-clerical', 'relationship': 'Not-in-family',
    'race': 'White', 'sex': 'Female', 'capital-gain': 0,
    'capital-loss': 0, 'hours-per-week': 25, 'native-country': 'United-States'
})

print('\n' + '='*55)
print('  PROJECT COMPLETE')
print('='*55)
print('\nAll plots saved in: output_plots/')
for f in sorted(os.listdir('output_plots')):
    print(f'   {f}')
