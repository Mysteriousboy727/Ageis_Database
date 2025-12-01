"""
AEGIS COMPLETE FIX SCRIPT
Fixes all PyTorch import issues and dataset mismatches
Run from AEGIS folder: python aegis_complete_fix.py
"""

import subprocess
import sys
import os
from pathlib import Path

print("="*70)
print("AEGIS COMPLETE FIX SCRIPT")
print("="*70)

# ============================================================================
# STEP 1: Install PyTorch
# ============================================================================

def install_pytorch():
    print("\n[STEP 1/5] Installing PyTorch...")
    print("-"*70)
    
    try:
        import torch
        print(f"✓ PyTorch already installed: {torch.__version__}")
        return True
    except ImportError:
        print("× PyTorch not found. Installing...")
        
        # Install CPU version (works on all systems)
        try:
            subprocess.check_call([
                sys.executable, "-m", "pip", "install", 
                "torch", "torchvision", "--index-url", 
                "https://download.pytorch.org/whl/cpu"
            ])
            print("✓ PyTorch installed successfully!")
            return True
        except Exception as e:
            print(f"✗ Failed to install PyTorch: {e}")
            print("\nManual installation command:")
            print("pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu")
            return False

# ============================================================================
# STEP 2: Install Other Dependencies
# ============================================================================

def install_dependencies():
    print("\n[STEP 2/5] Installing Dependencies...")
    print("-"*70)
    
    packages = [
        'pandas', 'numpy', 'scikit-learn', 
        'matplotlib', 'seaborn'
    ]
    
    for package in packages:
        try:
            __import__(package)
            print(f"✓ {package} already installed")
        except ImportError:
            print(f"× Installing {package}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f"✓ {package} installed")

# ============================================================================
# STEP 3: Fix Dataset Column Names
# ============================================================================

def fix_dataset():
    print("\n[STEP 3/5] Fixing Dataset...")
    print("-"*70)
    
    dataset_path = Path('data/raw/atm_fraud_dataset.csv')
    
    if not dataset_path.exists():
        print(f"✗ Dataset not found at: {dataset_path}")
        print("  Run: python src/data_generation/generate_dataset.py")
        return False
    
    import pandas as pd
    
    df = pd.read_csv(dataset_path)
    print(f"✓ Loaded dataset: {df.shape}")
    print(f"  Columns: {list(df.columns)[:5]}...")
    
    # Check for target column
    if 'predicted_hotspot' not in df.columns:
        print("× Missing 'predicted_hotspot' column")
        
        # Add the column based on logic
        print("  Creating 'predicted_hotspot' column...")
        
        # Logic: hotspot if high risk + short time + repeat location
        df['predicted_hotspot'] = (
            (df.get('historical_risk_score_of_location', 0) > 0.6) & 
            (df.get('time_to_withdraw_after_fraud', 999) < 120) &
            (df.get('repeat_fraud_in_area', 0) == 1)
        ).astype(int)
        
        # Save fixed dataset
        df.to_csv(dataset_path, index=False)
        print(f"✓ Added 'predicted_hotspot' column")
        print(f"  Hotspot rate: {df['predicted_hotspot'].mean()*100:.1f}%")
    else:
        print("✓ Target column 'predicted_hotspot' exists")
    
    return True

# ============================================================================
# STEP 4: Create Fixed Preprocessor
# ============================================================================

def create_fixed_preprocessor():
    print("\n[STEP 4/5] Creating Fixed Preprocessor...")
    print("-"*70)
    
    preprocessor_code = '''"""
AEGIS Data Preprocessor (FIXED VERSION)
Handles dataset with correct column names
Save as: AEGIS/src/preprocessing/preprocessor.py
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pickle
from pathlib import Path

def preprocess_data():
    """Preprocess ATM fraud dataset"""
    print("\\n" + "="*70)
    print("[PREPROCESS] AEGIS DATA PREPROCESSING")
    print("="*70)
    
    # Load data
    print("\\n[*] Loading raw data...")
    df = pd.read_csv('data/raw/atm_fraud_dataset.csv')
    print(f"   Dataset shape: {df.shape}")
    print(f"   Columns: {len(df.columns)}")
    
    # Check for target column
    if 'predicted_hotspot' not in df.columns:
        print("   × Creating 'predicted_hotspot' column...")
        df['predicted_hotspot'] = (
            (df.get('historical_risk_score_of_location', 0) > 0.6) & 
            (df.get('time_to_withdraw_after_fraud', 999) < 120) &
            (df.get('repeat_fraud_in_area', 0) == 1)
        ).astype(int)
    
    print(f"   Target distribution:")
    print(f"   {df['predicted_hotspot'].value_counts()}")
    
    # Feature engineering
    print("\\n[*] Engineering features...")
    df['fraud_timestamp'] = pd.to_datetime(df['fraud_timestamp'])
    df['withdrawal_timestamp'] = pd.to_datetime(df['withdrawal_timestamp'])
    
    df['month'] = df['fraud_timestamp'].dt.month
    df['day'] = df['fraud_timestamp'].dt.day
    df['is_night'] = ((df['hour_of_day'] >= 22) | (df['hour_of_day'] <= 6)).astype(int)
    df['is_business_hours'] = ((df['hour_of_day'] >= 9) & (df['hour_of_day'] <= 17)).astype(int)
    
    df['risk_time_interaction'] = df['historical_risk_score_of_location'] * df['time_to_withdraw_after_fraud']
    df['security_score'] = df['cctv_present'] + df['atm_guard_available']
    df['amount_per_minute'] = df['amount'] / (df['time_to_withdraw_after_fraud'] + 1)
    df['lat_lon_product'] = df['latitude'] * df['longitude']
    df['distance_risk_ratio'] = df['distance_from_previous_fraud'] / (df['historical_risk_score_of_location'] + 0.01)
    
    # Encode categorical variables
    print("\\n[*] Encoding categorical variables...")
    categorical_cols = ['district', 'state', 'type_of_fraud', 'device_type', 'bank_code', 'network_type']
    label_encoders = {}
    
    for col in categorical_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col + '_encoded'] = le.fit_transform(df[col].astype(str))
            label_encoders[col] = le
            print(f"   ✓ Encoded: {col}")
    
    # Select features
    numeric_features = [
        'latitude', 'longitude', 'hour_of_day', 'day_of_week', 'is_weekend',
        'time_to_withdraw_after_fraud', 'amount', 'distance_from_previous_fraud',
        'historical_risk_score_of_location', 'cctv_present', 'atm_guard_available',
        'repeat_fraud_in_area', 'fraud_cluster_density', 'hotspot_probability_score',
        'month', 'day', 'is_night', 'is_business_hours',
        'risk_time_interaction', 'security_score', 'amount_per_minute',
        'lat_lon_product', 'distance_risk_ratio'
    ]
    
    categorical_encoded = [col + '_encoded' for col in categorical_cols if col in df.columns]
    
    feature_cols = numeric_features + categorical_encoded
    
    # Ensure all features exist
    feature_cols = [col for col in feature_cols if col in df.columns]
    
    print(f"\\n[*] Selected {len(feature_cols)} features")
    
    X = df[feature_cols].values
    y = df['predicted_hotspot'].values
    
    print(f"   X shape: {X.shape}")
    print(f"   y shape: {y.shape}")
    
    # Split data
    print("\\n[*] Splitting data...")
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    print(f"   Train: {X_train.shape}")
    print(f"   Val: {X_val.shape}")
    print(f"   Test: {X_test.shape}")
    
    # Scale features
    print("\\n[*] Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Save processed data
    print("\\n[*] Saving processed data...")
    Path('data/processed').mkdir(parents=True, exist_ok=True)
    
    np.save('data/processed/X_train.npy', X_train_scaled)
    np.save('data/processed/X_val.npy', X_val_scaled)
    np.save('data/processed/X_test.npy', X_test_scaled)
    np.save('data/processed/y_train.npy', y_train)
    np.save('data/processed/y_val.npy', y_val)
    np.save('data/processed/y_test.npy', y_test)
    
    print("   ✓ Saved train/val/test splits")
    
    # Save preprocessor artifacts
    Path('models/saved_models').mkdir(parents=True, exist_ok=True)
    
    preprocessor_data = {
        'scaler': scaler,
        'label_encoders': label_encoders,
        'feature_names': feature_cols
    }
    
    with open('models/saved_models/preprocessor.pkl', 'wb') as f:
        pickle.dump(preprocessor_data, f)
    
    print("   ✓ Saved preprocessor artifacts")
    
    print("\\n" + "="*70)
    print("[SUCCESS] PREPROCESSING COMPLETE")
    print("="*70)
    print("\\nNext step: python src/models/transformers/train_cst_transformer.py\\n")
    
    return X_train_scaled, X_val_scaled, X_test_scaled, y_train, y_val, y_test

if __name__ == "__main__":
    preprocess_data()
'''
    
    # Save fixed preprocessor
    preprocessor_path = Path('src/preprocessing/preprocessor.py')
    preprocessor_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save fixed dataset
    with open(preprocessor_path, 'w', encoding='utf-8') as f:
        f.write(preprocessor_code)
    
    print(f"[OK] Created fixed preprocessor: {preprocessor_path}")

# ============================================================================
# STEP 5: Test Everything
# ============================================================================

def test_installation():
    print("\n[STEP 5/5] Testing Installation...")
    print("-"*70)
    
    try:
        import torch
        print(f" PyTorch {torch.__version__}")
        print(f"  CUDA available: {torch.cuda.is_available()}")
        print(f"  Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    except ImportError:
        print(" PyTorch import failed")
        return False
    
    try:
        import pandas as pd
        import numpy as np
        from sklearn.preprocessing import StandardScaler
        print(" All dependencies working")
    except ImportError as e:
        print(f" Dependency error: {e}")
        return False
    
    # Test dataset
    dataset_path = Path('data/raw/atm_fraud_dataset.csv')
    if dataset_path.exists():
        df = pd.read_csv(dataset_path)
        if 'predicted_hotspot' in df.columns:
            print(f"✓ Dataset ready ({df.shape[0]} rows, {df.shape[1]} columns)")
            print(f"  Hotspot rate: {df['predicted_hotspot'].mean()*100:.1f}%")
        else:
            print("✗ Dataset missing 'predicted_hotspot' column")
            return False
    else:
        print("✗ Dataset not found")
        return False
    
    return True

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("\n Starting AEGIS Fix Process...\n")
    
    # Step 1: Install PyTorch
    if not install_pytorch():
        print("\n✗ FAILED: Could not install PyTorch")
        print("Please run manually:")
        print("pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu")
        return
    
    # Step 2: Install dependencies
    install_dependencies()
    
    # Step 3: Fix dataset
    if not fix_dataset():
        print("\n✗ FAILED: Dataset issues")
        print("Please regenerate dataset:")
        print("python src/data_generation/generate_dataset.py")
        return
    
    # Step 4: Create fixed preprocessor
    create_fixed_preprocessor()
    
    # Step 5: Test everything
    if not test_installation():
        print("\n✗ FAILED: Installation test failed")
        return
    
    # Success!
    print("\n" + "="*70)
    print(" AEGIS FIX COMPLETE!")
    print("="*70)
    print("\n Next Steps:")
    print("   1. Run: python src/preprocessing/preprocessor.py")
    print("   2. Run: python src/models/transformers/train_cst_transformer.py")
    print("   3. Run: python src/prediction/predict_hotspots.py")
    print("\n Your AEGIS system is now ready for training!\n")

if __name__ == "__main__":
    main()