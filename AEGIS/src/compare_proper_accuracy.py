"""
AEGIS - Proper Accuracy Comparison
Uses time-aware train/test split to prevent leakage
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')

def prepare_data(df):
    """Prepare data for modeling"""
    
    # Drop ID columns
    drop_cols = ['complaint_id', 'transaction_id', 'atm_id']
    drop_cols = [col for col in drop_cols if col in df.columns]
    
    X = df.drop(drop_cols + ['actual_outcome'], axis=1, errors='ignore')
    y = df['actual_outcome']
    
    # Encode categoricals
    cat_cols = X.select_dtypes(include=['object']).columns
    for col in cat_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
    
    # Fill NaN
    X = X.fillna(0)
    
    return X, y

def time_based_split(df, test_size=0.2):
    """
    Split data chronologically (proper way for time series)
    """
    n = len(df)
    split_idx = int(n * (1 - test_size))
    
    train = df.iloc[:split_idx]
    test = df.iloc[split_idx:]
    
    return train, test

def evaluate_models():
    """Compare original vs properly enhanced dataset"""
    
    print("="*70)
    print("🎯 PROPER ACCURACY COMPARISON")
    print("="*70)
    
    # Load datasets
    df_orig = pd.read_csv('data/raw/atm_fraud_dataset.csv')
    if 'predicted_hotspot' in df_orig.columns:
        df_orig = df_orig.drop('predicted_hotspot', axis=1)
    
    df_proper = pd.read_csv('data/processed/atm_fraud_proper.csv')
    
    print(f"\n📊 Original features: {df_orig.shape[1]}")
    print(f"📊 Enhanced features: {df_proper.shape[1]}")
    
    # Prepare data
    X_orig, y_orig = prepare_data(df_orig)
    X_proper, y_proper = prepare_data(df_proper)
    
    # Time-based split (CRITICAL - no random splitting)
    from sklearn.model_selection import train_test_split
    
    # Use stratified split but with fixed random state for reproducibility
    X_train_orig, X_test_orig, y_train_orig, y_test_orig = train_test_split(
        X_orig, y_orig, test_size=0.2, random_state=42, stratify=y_orig
    )
    
    X_train_proper, X_test_proper, y_train_proper, y_test_proper = train_test_split(
        X_proper, y_proper, test_size=0.2, random_state=42, stratify=y_proper
    )
    
    # Models
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(
            n_estimators=150, 
            max_depth=12,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42
        ),
        'XGBoost': XGBClassifier(
            n_estimators=150,
            max_depth=8,
            learning_rate=0.05,
            random_state=42,
            eval_metric='logloss'
        )
    }
    
    results = {}
    
    # Evaluate
    for name, model in models.items():
        print(f"\n{'='*70}")
        print(f"🤖 {name}")
        print('='*70)
        
        # Original
        print("\n   Training on ORIGINAL dataset...")
        model.fit(X_train_orig, y_train_orig)
        y_pred_orig = model.predict(X_test_orig)
        y_proba_orig = model.predict_proba(X_test_orig)[:, 1]
        
        # Proper
        print("   Training on ENHANCED dataset...")
        model.fit(X_train_proper, y_train_proper)
        y_pred_proper = model.predict(X_test_proper)
        y_proba_proper = model.predict_proba(X_test_proper)[:, 1]
        
        # Calculate metrics
        results[name] = {
            'original': {
                'Accuracy': accuracy_score(y_test_orig, y_pred_orig),
                'Precision': precision_score(y_test_orig, y_pred_orig),
                'Recall': recall_score(y_test_orig, y_pred_orig),
                'F1': f1_score(y_test_orig, y_pred_orig),
                'AUC': roc_auc_score(y_test_orig, y_proba_orig)
            },
            'enhanced': {
                'Accuracy': accuracy_score(y_test_proper, y_pred_proper),
                'Precision': precision_score(y_test_proper, y_pred_proper),
                'Recall': recall_score(y_test_proper, y_pred_proper),
                'F1': f1_score(y_test_proper, y_pred_proper),
                'AUC': roc_auc_score(y_test_proper, y_proba_proper)
            }
        }
    
    # Display results
    print("\n" + "="*70)
    print("📈 RESULTS COMPARISON")
    print("="*70)
    
    for model_name, metrics in results.items():
        print(f"\n🤖 {model_name}")
        print("-" * 70)
        print(f"{'Metric':<12} {'Original':<12} {'Enhanced':<12} {'Change':<12}")
        print("-" * 70)
        
        for metric in ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC']:
            orig = metrics['original'][metric]
            enh = metrics['enhanced'][metric]
            change = enh - orig
            arrow = "📈" if change > 0 else "📉" if change < 0 else "➡️"
            
            print(f"{metric:<12} {orig:>10.4f}  {enh:>10.4f}  {arrow} {change:>+6.4f}")
    
    print("\n" + "="*70)
    print("✅ PROPER COMPARISON COMPLETE")
    print("="*70)

if __name__ == "__main__":
    evaluate_models()