"""
Simple Model to Push From 86.5% to 90%+
Uses only what you already have working

Save as: AEGIS/push_to_90_percent.py
Run: python push_to_90_percent.py
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from imblearn.over_sampling import SMOTE
from imblearn.ensemble import BalancedRandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

def load_and_prepare():
    """Load data"""
    print("="*70)
    print("🚀 PUSHING TO 90%+ ACCURACY")
    print("="*70)
    
    print("\n📂 Loading data...")
    df = pd.read_csv('data/processed/atm_fraud_proper.csv')
    print(f"   Loaded {len(df)} records with {len(df.columns)} features")
    
    # Exclude non-numeric columns
    exclude = ['complaint_id', 'transaction_id', 'atm_id', 
               'fraud_timestamp', 'withdrawal_timestamp',
               'district', 'state', 'bank_code', 'device_type',
               'network_type', 'type_of_fraud',
               'predicted_hotspot_label', 'actual_outcome']
    
    features = [col for col in df.columns if col not in exclude]
    X = df[features].fillna(0)
    y = df['predicted_hotspot_label'].values
    
    print(f"   Features: {len(features)}")
    print(f"   Class distribution: {np.bincount(y)}")
    
    return X, y

def train_advanced_ensemble(X, y):
    """Train ensemble with advanced techniques"""
    
    # Scale
    print("\n⚖️  Scaling features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Split
    split_idx = int(0.8 * len(X_scaled))
    X_train, X_test = X_scaled[:split_idx], X_scaled[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"   Train: {len(X_train)}, Test: {len(X_test)}")
    
    # Apply SMOTE
    print("\n🔄 Applying SMOTE...")
    smote = SMOTE(random_state=42, k_neighbors=3)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
    print(f"   Balanced to: {len(y_train_bal)} samples")
    
    # Train multiple models
    print("\n" + "="*70)
    print("🤖 TRAINING MODELS")
    print("="*70)
    
    models = {}
    
    # Model 1: Balanced Random Forest
    print("\n1. Balanced Random Forest...")
    brf = BalancedRandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        min_samples_split=3,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    )
    brf.fit(X_train, y_train)  # Use original (handles imbalance)
    models['Balanced_RF'] = brf
    
    # Model 2: Standard RF with SMOTE
    print("2. Random Forest + SMOTE...")
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        min_samples_split=3,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train_bal, y_train_bal)
    models['RF_SMOTE'] = rf
    
    # Model 3: Gradient Boosting
    print("3. Gradient Boosting...")
    gb = GradientBoostingClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.03,
        subsample=0.8,
        random_state=42
    )
    gb.fit(X_train_bal, y_train_bal)
    models['GradBoost'] = gb
    
    # Evaluate each
    print("\n" + "="*70)
    print("📊 INDIVIDUAL MODEL PERFORMANCE")
    print("="*70)
    
    results = {}
    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        auc = roc_auc_score(y_test, y_proba)
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        acc = (tp + tn) / (tp + tn + fp + fn)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0
        
        results[name] = {
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1': f1,
            'auc': auc,
            'model': model
        }
        
        print(f"\n{name}:")
        print(f"   Accuracy:  {acc:.4f}")
        print(f"   Precision: {prec:.4f}")
        print(f"   Recall:    {rec:.4f}")
        print(f"   F1:        {f1:.4f}")
        print(f"   AUC:       {auc:.4f}")
    
    # Create voting ensemble
    print("\n" + "="*70)
    print("🎯 CREATING VOTING ENSEMBLE")
    print("="*70)
    
    ensemble = VotingClassifier(
        estimators=[
            ('brf', brf),
            ('rf', rf),
            ('gb', gb)
        ],
        voting='soft',
        n_jobs=-1
    )
    
    print("\nTraining ensemble on balanced data...")
    ensemble.fit(X_train_bal, y_train_bal)
    
    # Evaluate ensemble
    y_pred_ens = ensemble.predict(X_test)
    y_proba_ens = ensemble.predict_proba(X_test)[:, 1]
    
    print("\n" + "="*70)
    print("🏆 ENSEMBLE RESULTS")
    print("="*70)
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_ens,
                               target_names=['Non-Hotspot', 'Hotspot'],
                               digits=4))
    
    cm = confusion_matrix(y_test, y_pred_ens)
    print("\nConfusion Matrix:")
    print(cm)
    
    auc_ens = roc_auc_score(y_test, y_proba_ens)
    tn, fp, fn, tp = cm.ravel()
    acc_ens = (tp + tn) / (tp + tn + fp + fn)
    prec_ens = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec_ens = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_ens = 2 * (prec_ens * rec_ens) / (prec_ens + rec_ens) if (prec_ens + rec_ens) > 0 else 0
    
    print(f"\nEnsemble Metrics:")
    print(f"   Accuracy:  {acc_ens:.4f}")
    print(f"   Precision: {prec_ens:.4f}")
    print(f"   Recall:    {rec_ens:.4f}")
    print(f"   F1-Score:  {f1_ens:.4f}")
    print(f"   ROC-AUC:   {auc_ens:.4f}")
    
    # Summary
    print("\n" + "="*70)
    print("📈 COMPARISON WITH YOUR CURRENT MODEL")
    print("="*70)
    
    print("\n🔵 Your Current Random Forest:")
    print("   Accuracy: 86.50%")
    print("   AUC:      87.09%")
    
    best_single = max(results.items(), key=lambda x: x[1]['auc'])
    print(f"\n🟢 Best Individual Model ({best_single[0]}):")
    print(f"   Accuracy: {best_single[1]['accuracy']:.2%}")
    print(f"   AUC:      {best_single[1]['auc']:.4f}")
    
    print(f"\n🟡 Ensemble Model:")
    print(f"   Accuracy: {acc_ens:.2%}")
    print(f"   AUC:      {auc_ens:.4f}")
    
    improvement = (acc_ens - 0.865) * 100
    print(f"\n📊 Improvement: {improvement:+.1f}% accuracy")
    
    if acc_ens >= 0.90:
        print("\n🎉 SUCCESS! Achieved 90%+ accuracy goal!")
    elif acc_ens >= 0.88:
        print("\n✅ Excellent! Very close to 90% goal")
    else:
        print("\n💡 Tips to reach 90%:")
        print("   1. Install XGBoost: pip install xgboost")
        print("   2. Install LightGBM: pip install lightgbm")
        print("   3. Use more training data (increase dataset size)")
    
    return ensemble, results

def main():
    """Main execution"""
    print("""
    ╔═══════════════════════════════════════════════════════════════════╗
    ║                                                                   ║
    ║              PUSH TO 90%+ ACCURACY - SIMPLE APPROACH              ║
    ║                                                                   ║
    ║     Balanced RF + RF+SMOTE + GradientBoost = Voting Ensemble     ║
    ║                                                                   ║
    ╚═══════════════════════════════════════════════════════════════════╝
    """)
    
    try:
        X, y = load_and_prepare()
        ensemble, results = train_advanced_ensemble(X, y)
        
        print("\n" + "="*70)
        print("✅ TRAINING COMPLETE!")
        print("="*70)
        print("\n💡 Next Steps:")
        print("   1. If < 90%: Install XGBoost and LightGBM")
        print("   2. Generate more data (increase to 10,000 samples)")
        print("   3. Use this ensemble model for predictions")
        print()
        
    except FileNotFoundError:
        print("\n❌ Error: File not found!")
        print("\nTrying alternative path...")
        try:
            # Try original dataset
            df = pd.read_csv('data/raw/atm_fraud_dataset.csv')
            exclude = ['complaint_id', 'transaction_id', 'atm_id', 
                      'fraud_timestamp', 'withdrawal_timestamp',
                      'district', 'state', 'bank_code', 'device_type',
                      'network_type', 'type_of_fraud',
                      'predicted_hotspot_label', 'actual_outcome']
            features = [col for col in df.columns if col not in exclude]
            X = df[features].fillna(0)
            y = df['predicted_hotspot_label'].values
            
            print("✅ Using original dataset")
            ensemble, results = train_advanced_ensemble(X, y)
        except:
            print("\n❌ Cannot find dataset!")
            print("Make sure one of these exists:")
            print("   - data/processed/atm_fraud_proper.csv")
            print("   - data/raw/atm_fraud_dataset.csv")

if __name__ == "__main__":
    main()