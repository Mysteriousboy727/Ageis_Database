"""
AEGIS - Accuracy Comparison Script
Compares model performance on original vs enhanced dataset
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

def prepare_data(df, dataset_name):
    """Prepare dataset for training"""
    print(f"\n{'='*70}")
    print(f"📊 Preparing {dataset_name}")
    print('='*70)
    
    # Drop non-feature columns
    drop_cols = ['complaint_id', 'transaction_id', 'atm_id', 
                 'fraud_timestamp', 'withdrawal_timestamp']
    
    # Keep only columns that exist
    drop_cols = [col for col in drop_cols if col in df.columns]
    X = df.drop(drop_cols + ['actual_outcome'], axis=1)
    y = df['actual_outcome']
    
    # Handle categorical variables
    categorical_cols = X.select_dtypes(include=['object']).columns
    
    if len(categorical_cols) > 0:
        print(f"   🔄 Encoding {len(categorical_cols)} categorical columns...")
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
    
    # Handle any remaining NaN values
    if X.isnull().sum().sum() > 0:
        print(f"   🔧 Filling {X.isnull().sum().sum()} missing values...")
        X = X.fillna(X.mean())
    
    print(f"   ✓ Features: {X.shape[1]}")
    print(f"   ✓ Samples: {X.shape[0]}")
    print(f"   ✓ Fraud Cases: {y.sum()} ({y.sum()/len(y)*100:.1f}%)")
    
    return X, y

def evaluate_model(model, X_train, X_test, y_train, y_test, model_name):
    """Train and evaluate a model"""
    print(f"\n   Training {model_name}...", end=" ")
    model.fit(X_train, y_train)
    print("✓")
    
    # Predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
    
    # Metrics
    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred),
        'AUC-ROC': roc_auc_score(y_test, y_proba) if y_proba is not None else 0
    }
    
    return metrics

def compare_datasets():
    """Main comparison function"""
    print("="*70)
    print("🔬 AEGIS ACCURACY COMPARISON")
    print("   Original Dataset vs Enhanced Dataset")
    print("="*70)
    
    # Load datasets
    print("\n📁 Loading Datasets...")
    
    try:
        df_original = pd.read_csv('data/raw/atm_fraud_dataset.csv')
        if 'predicted_hotspot' in df_original.columns:
            df_original = df_original.drop('predicted_hotspot', axis=1)
        print("   ✓ Original dataset loaded")
    except FileNotFoundError:
        print("   ❌ Original dataset not found!")
        return
    
    try:
        df_enhanced = pd.read_csv('data/processed/atm_fraud_enhanced.csv')
        print("   ✓ Enhanced dataset loaded")
    except FileNotFoundError:
        print("   ❌ Enhanced dataset not found! Run enhance_dataset.py first")
        return
    
    # Prepare datasets
    X_orig, y_orig = prepare_data(df_original, "ORIGINAL DATASET")
    X_enh, y_enh = prepare_data(df_enhanced, "ENHANCED DATASET")
    
    # Split data
    print("\n🔀 Splitting data (80% train, 20% test)...")
    X_train_orig, X_test_orig, y_train_orig, y_test_orig = train_test_split(
        X_orig, y_orig, test_size=0.2, random_state=42, stratify=y_orig
    )
    X_train_enh, X_test_enh, y_train_enh, y_test_enh = train_test_split(
        X_enh, y_enh, test_size=0.2, random_state=42, stratify=y_enh
    )
    print("   ✓ Data split complete")
    
    # Models to test
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
    }
    
    # Store results
    results = {}
    
    # Evaluate each model on both datasets
    for model_name, model in models.items():
        print(f"\n{'='*70}")
        print(f"🤖 Testing: {model_name}")
        print('='*70)
        
        # Original dataset
        print("\n   📊 Original Dataset:")
        metrics_orig = evaluate_model(
            model, X_train_orig, X_test_orig, y_train_orig, y_test_orig, model_name
        )
        
        # Enhanced dataset
        print("\n   📊 Enhanced Dataset:")
        metrics_enh = evaluate_model(
            model, X_train_enh, X_test_enh, y_train_enh, y_test_enh, model_name
        )
        
        # Store results
        results[model_name] = {
            'original': metrics_orig,
            'enhanced': metrics_enh
        }
    
    # Display comparison table
    print("\n" + "="*70)
    print("📈 ACCURACY COMPARISON RESULTS")
    print("="*70)
    
    for model_name in models.keys():
        print(f"\n🤖 {model_name}")
        print("-" * 70)
        print(f"{'Metric':<15} {'Original':<12} {'Enhanced':<12} {'Improvement':<15}")
        print("-" * 70)
        
        orig = results[model_name]['original']
        enh = results[model_name]['enhanced']
        
        for metric in ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']:
            orig_val = orig[metric]
            enh_val = enh[metric]
            improvement = ((enh_val - orig_val) / orig_val * 100) if orig_val > 0 else 0
            
            # Color coding
            if improvement > 0:
                arrow = "📈 +"
            elif improvement < 0:
                arrow = "📉 "
            else:
                arrow = "➡️  "
            
            print(f"{metric:<15} {orig_val:.4f}       {enh_val:.4f}       {arrow}{improvement:>5.2f}%")
    
    # Summary
    print("\n" + "="*70)
    print("🎯 OVERALL SUMMARY")
    print("="*70)
    
    # Calculate average improvements
    total_improvements = []
    for model_name in models.keys():
        orig = results[model_name]['original']
        enh = results[model_name]['enhanced']
        
        for metric in ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']:
            if orig[metric] > 0:
                improvement = ((enh[metric] - orig[metric]) / orig[metric] * 100)
                total_improvements.append(improvement)
    
    avg_improvement = np.mean(total_improvements)
    
    print(f"\n   📊 Average Improvement Across All Metrics: {avg_improvement:+.2f}%")
    print(f"   📊 Best Model (Enhanced): {max(results.keys(), key=lambda x: results[x]['enhanced']['Accuracy'])}")
    print(f"   📊 Best Accuracy (Enhanced): {max(r['enhanced']['Accuracy'] for r in results.values()):.4f}")
    
    if avg_improvement > 0:
        print(f"\n   ✅ Enhancement SUCCESSFUL! Average improvement: {avg_improvement:.2f}%")
    else:
        print(f"\n   ⚠️  Enhancement needs review. Change: {avg_improvement:.2f}%")
    
    print("\n" + "="*70)
    
    # Save results
    results_df = pd.DataFrame({
        'Model': [],
        'Dataset': [],
        'Accuracy': [],
        'Precision': [],
        'Recall': [],
        'F1-Score': [],
        'AUC-ROC': []
    })
    
    for model_name in models.keys():
        for dataset_type in ['original', 'enhanced']:
            metrics = results[model_name][dataset_type]
            results_df = pd.concat([results_df, pd.DataFrame({
                'Model': [model_name],
                'Dataset': [dataset_type],
                'Accuracy': [metrics['Accuracy']],
                'Precision': [metrics['Precision']],
                'Recall': [metrics['Recall']],
                'F1-Score': [metrics['F1-Score']],
                'AUC-ROC': [metrics['AUC-ROC']]
            })], ignore_index=True)
    
    results_df.to_csv('outputs/accuracy_comparison.csv', index=False)
    print("\n💾 Results saved to: outputs/accuracy_comparison.csv")

if __name__ == "__main__":
    compare_datasets()