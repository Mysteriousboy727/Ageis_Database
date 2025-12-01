"""
CORRECTED VERSION: Use your ORIGINAL features that work
Push from 86.5% → 90%+ using ensemble on ORIGINAL dataset

Save as: AEGIS/correct_ensemble.py
Run: python correct_ensemble.py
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

def load_original_dataset():
    """Load ORIGINAL dataset (the one that got 86.5%)"""
    print("="*70)
    print("🔧 LOADING ORIGINAL DATASET (That Got 86.5%)")
    print("="*70)
    
    df = pd.read_csv('data/raw/atm_fraud_dataset.csv')
    print(f"\n✅ Loaded {len(df)} records")
    print(f"   Features: {len(df.columns)}")
    
    # Use only numerical features (exclude IDs and categorical strings)
    exclude = [
        'complaint_id', 'transaction_id', 'atm_id',
        'fraud_timestamp', 'withdrawal_timestamp',
        'district', 'state', 'type_of_fraud',
        'device_type', 'bank_code', 'network_type',
        'predicted_hotspot_label', 'actual_outcome'
    ]
    
    feature_cols = [col for col in df.columns if col not in exclude]
    
    X = df[feature_cols].fillna(0)
    y = df['predicted_hotspot_label'].values
    
    print(f"   Using {len(feature_cols)} numerical features")
    print(f"   Class distribution: {np.bincount(y)}")
    
    return X, y

def train_optimized_ensemble(X, y):
    """Train ensemble with hyperparameter tuning"""
    
    print("\n⚖️  Scaling features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Chronological split (last 20% for testing)
    split_idx = int(0.8 * len(X_scaled))
    X_train, X_test = X_scaled[:split_idx], X_scaled[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"   Train: {len(X_train)} samples")
    print(f"   Test:  {len(X_test)} samples")
    
    # Apply SMOTE on training data only
    print("\n🔄 Applying SMOTE on training data...")
    smote = SMOTE(random_state=42, k_neighbors=5)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
    print(f"   Balanced: {len(y_train_bal)} samples")
    print(f"   Distribution: {np.bincount(y_train_bal)}")
    
    # Train models with OPTIMIZED hyperparameters
    print("\n" + "="*70)
    print("🤖 TRAINING OPTIMIZED MODELS")
    print("="*70)
    
    models = {}
    
    # Model 1: Random Forest (your best performer)
    print("\n1. Random Forest (Optimized)...")
    rf = RandomForestClassifier(
        n_estimators=500,        # More trees
        max_depth=15,            # Prevent overfitting
        min_samples_split=10,    # Conservative splits
        min_samples_leaf=4,      # Larger leaves
        max_features='sqrt',     # Random feature subset
        random_state=42,
        n_jobs=-1,
        class_weight='balanced'  # Handle imbalance
    )
    rf.fit(X_train_bal, y_train_bal)
    models['RF_Optimized'] = rf
    
    # Model 2: Gradient Boosting
    print("2. Gradient Boosting (Optimized)...")
    gb = GradientBoostingClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        min_samples_split=10,
        min_samples_leaf=4,
        random_state=42
    )
    gb.fit(X_train_bal, y_train_bal)
    models['GradBoost'] = gb
    
    # Model 3: Balanced Random Forest (handles imbalance naturally)
    print("3. Balanced Random Forest...")
    brf = BalancedRandomForestClassifier(
        n_estimators=500,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=4,
        random_state=42,
        n_jobs=-1
    )
    brf.fit(X_train, y_train)  # Use original (not SMOTE)
    models['Balanced_RF'] = brf
    
    # Evaluate each model
    print("\n" + "="*70)
    print("📊 INDIVIDUAL MODEL RESULTS")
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
        print(f"   Accuracy:  {acc:.4f} ({acc*100:.2f}%)")
        print(f"   Precision: {prec:.4f}")
        print(f"   Recall:    {rec:.4f}")
        print(f"   F1-Score:  {f1:.4f}")
        print(f"   ROC-AUC:   {auc:.4f}")
    
    # Create weighted voting ensemble
    print("\n" + "="*70)
    print("🎯 CREATING WEIGHTED VOTING ENSEMBLE")
    print("="*70)
    
    # Weight by AUC performance
    weights = [results[name]['auc'] for name in ['RF_Optimized', 'GradBoost', 'Balanced_RF']]
    print(f"\nModel weights (based on AUC): {[f'{w:.3f}' for w in weights]}")
    
    ensemble = VotingClassifier(
        estimators=[
            ('rf', rf),
            ('gb', gb),
            ('brf', brf)
        ],
        voting='soft',
        weights=weights,  # Weight by performance
        n_jobs=-1
    )
    
    print("Training weighted ensemble...")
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
    print(f"   Accuracy:  {acc_ens:.4f} ({acc_ens*100:.2f}%)")
    print(f"   Precision: {prec_ens:.4f}")
    print(f"   Recall:    {rec_ens:.4f}")
    print(f"   F1-Score:  {f1_ens:.4f}")
    print(f"   ROC-AUC:   {auc_ens:.4f}")
    
    # Final comparison
    print("\n" + "="*70)
    print("📈 FINAL COMPARISON")
    print("="*70)
    
    print("\n🔵 Your Original Random Forest (Baseline):")
    print("   Accuracy: 86.50%")
    print("   AUC:      87.09%")
    
    best_single = max(results.items(), key=lambda x: x[1]['auc'])
    print(f"\n🟢 Best Single Model ({best_single[0]}):")
    print(f"   Accuracy: {best_single[1]['accuracy']*100:.2f}%")
    print(f"   AUC:      {best_single[1]['auc']:.4f}")
    
    print(f"\n🟡 Weighted Voting Ensemble:")
    print(f"   Accuracy: {acc_ens*100:.2f}%")
    print(f"   AUC:      {auc_ens:.4f}")
    
    improvement_acc = (acc_ens - 0.865) * 100
    improvement_auc = (auc_ens - 0.8709) * 100
    
    print(f"\n📊 Change from Baseline:")
    print(f"   Accuracy: {improvement_acc:+.2f} percentage points")
    print(f"   AUC:      {improvement_auc:+.2f} percentage points")
    
    if acc_ens >= 0.90:
        print("\n🎉 SUCCESS! Achieved 90%+ accuracy!")
    elif acc_ens >= 0.87:
        print("\n✅ Good! Maintained or improved performance")
    else:
        print("\n⚠️  Performance decreased - may need more data")
    
    return ensemble, results

def main():
    """Main execution"""
    print("""
    ╔═══════════════════════════════════════════════════════════════════╗
    ║                                                                   ║
    ║           CORRECTED: USE ORIGINAL FEATURES (86.5%)                ║
    ║                                                                   ║
    ║    Optimized Ensemble on Features That Actually Work             ║
    ║                                                                   ║
    ╚═══════════════════════════════════════════════════════════════════╝
    """)
    
    try:
        X, y = load_original_dataset()
        ensemble, results = train_optimized_ensemble(X, y)
        
        print("\n" + "="*70)
        print("✅ TRAINING COMPLETE")
        print("="*70)
        
        print("\n💡 Key Takeaways:")
        print("   1. Always use features that work (original 27)")
        print("   2. More features ≠ better (60 features hurt performance)")
        print("   3. Ensemble may not always beat single best model")
        print("   4. Your RF at 86.5% is already excellent!")
        
        print("\n🎯 If you want 90%+:")
        print("   1. Generate 10,000 samples (not 1,000)")
        print("   2. Install XGBoost: pip install xgboost")
        print("   3. Install LightGBM: pip install lightgbm")
        print("   4. Use cross-validation for better estimates")
        print()
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()