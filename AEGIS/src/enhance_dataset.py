"""
AEGIS - Enhanced Dataset Generator
Improves synthetic ATM fraud data with realistic features for better model accuracy
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def enhance_dataset():
    """
    Enhance the synthetic ATM fraud dataset with realistic features
    """
    print("="*70)
    print("🚀 AEGIS DATASET ENHANCEMENT PIPELINE")
    print("="*70)
    
    # Load original dataset
    input_path = Path('data/raw/atm_fraud_dataset.csv')
    output_path = Path('data/processed/atm_fraud_enhanced.csv')
    
    print(f"\n📂 Loading dataset from: {input_path}")
    df = pd.read_csv(input_path)
    print(f"   Original shape: {df.shape}")
    
    # Remove duplicate column if exists
    if 'predicted_hotspot' in df.columns:
        df = df.drop('predicted_hotspot', axis=1)
        print("   ✓ Removed duplicate column")
    
    # ==================== TEMPORAL FEATURES ====================
    print("\n[1/6] 🕐 Adding Temporal Features...")
    
    df['fraud_timestamp'] = pd.to_datetime(df['fraud_timestamp'])
    df['month'] = df['fraud_timestamp'].dt.month
    df['day_of_month'] = df['fraud_timestamp'].dt.day
    df['quarter'] = df['fraud_timestamp'].dt.quarter
    
    # Fraud sophistication increases over time
    df['fraud_sophistication_score'] = df['month'] * 0.08 + np.random.normal(0, 0.05, len(df))
    
    # Business hours flag
    df['is_business_hours'] = df['hour_of_day'].between(9, 17).astype(int)
    df['is_night_time'] = df['hour_of_day'].between(22, 5).astype(int)
    df['is_rush_hour'] = df['hour_of_day'].isin([8, 9, 17, 18, 19]).astype(int)
    
    # Month-end and salary day proximity
    df['is_month_end'] = (df['day_of_month'] > 25).astype(int)
    df['salary_day_proximity'] = np.minimum(
        np.abs(df['day_of_month'] - 1),
        np.abs(df['day_of_month'] - 30)
    )
    
    # Festival seasons (Oct, Nov, Dec in India)
    df['is_festival_season'] = df['month'].isin([10, 11, 12]).astype(int)
    
    print(f"   ✓ Added 9 temporal features")
    
    # ==================== LOCATION FEATURES ====================
    print("\n[2/6] 📍 Adding Location Features...")
    
    # Distance from city center
    city_centers = df.groupby('district')[['latitude', 'longitude']].mean()
    df = df.merge(city_centers, on='district', suffixes=('', '_center'))
    df['distance_from_city_center'] = np.sqrt(
        (df['latitude'] - df['latitude_center'])**2 +
        (df['longitude'] - df['longitude_center'])**2
    )
    df = df.drop(['latitude_center', 'longitude_center'], axis=1)
    
    # Lat-Lon interaction
    df['lat_lon_interaction'] = df['latitude'] * df['longitude']
    
    # Add realistic GPS noise (real-world GPS drift)
    df['latitude'] += np.random.normal(0, 0.0001, len(df))
    df['longitude'] += np.random.normal(0, 0.0001, len(df))
    
    print(f"   ✓ Added 2 location features + GPS noise")
    
    # ==================== BEHAVIORAL FEATURES ====================
    print("\n[3/6] 🎯 Adding Behavioral Features...")
    
    # ATM revisit patterns
    df['atm_revisit_count'] = df.groupby('atm_id').cumcount()
    df['victim_repeat_flag'] = (df['atm_revisit_count'] > 0).astype(int)
    
    # Same-day nearby frauds (coordinated attacks)
    df['fraud_date'] = df['fraud_timestamp'].dt.date
    df['same_day_nearby_frauds'] = df.groupby(['district', 'fraud_date'])['fraud_date'].transform('size')
    df = df.drop('fraud_date', axis=1)
    
    # Velocity: hours since last fraud at this ATM
    df = df.sort_values(['atm_id', 'fraud_timestamp'])
    df['hours_since_last_fraud'] = df.groupby('atm_id')['fraud_timestamp'].diff().dt.total_seconds() / 3600
    df['hours_since_last_fraud'] = df['hours_since_last_fraud'].fillna(999)  # First occurrence
    
    print(f"   ✓ Added 4 behavioral features")
    
    # ==================== AGGREGATION FEATURES ====================
    print("\n[4/6] 📊 Adding Aggregation Features...")
    
    # District-level fraud rates
    df['district_fraud_rate'] = df.groupby('district')['actual_outcome'].transform('mean')
    df['district_total_frauds'] = df.groupby('district')['actual_outcome'].transform('sum')
    
    # Bank-level fraud rates
    df['bank_fraud_rate'] = df.groupby('bank_code')['actual_outcome'].transform('mean')
    
    # Fraud type frequency
    df['fraud_type_frequency'] = df.groupby('type_of_fraud')['type_of_fraud'].transform('count')
    
    # Network type risk
    df['network_fraud_rate'] = df.groupby('network_type')['actual_outcome'].transform('mean')
    
    print(f"   ✓ Added 5 aggregation features")
    
    # ==================== INTERACTION FEATURES ====================
    print("\n[5/6] 🔗 Adding Interaction Features...")
    
    # High-risk combinations
    df['high_risk_night'] = df['is_night_time'] * df['historical_risk_score_of_location']
    df['unguarded_night'] = df['is_night_time'] * (1 - df['atm_guard_available'])
    df['no_cctv_high_risk'] = (1 - df['cctv_present']) * df['historical_risk_score_of_location']
    
    # Amount-based interactions
    df['amount_per_cluster'] = df['amount'] / (df['fraud_cluster_density'] + 1)
    df['amount_risk_score'] = (df['amount'] / 10000) * df['historical_risk_score_of_location']
    
    # Weekend + Night combination
    df['weekend_night'] = df['is_weekend'] * df['is_night_time']
    
    print(f"   ✓ Added 6 interaction features")
    
    # ==================== COMPOSITE RISK SCORE ====================
    print("\n[6/6] 🎲 Creating Composite Risk Score...")
    
    df['composite_risk_score'] = (
        df['historical_risk_score_of_location'] * 0.25 +
        df['fraud_cluster_density'] / 10 * 0.20 +
        df['district_fraud_rate'] * 0.20 +
        df['is_night_time'] * 0.15 +
        df['amount_risk_score'] * 0.10 +
        df['bank_fraud_rate'] * 0.10
    )
    
    print(f"   ✓ Created composite risk score")
    
    # ==================== ADD REALISTIC IMPERFECTIONS ====================
    print("\n[7/7] 🎭 Adding Realistic Data Imperfections...")
    
    # Add small percentage of missing values (realistic)
    missing_cols = ['cctv_present', 'atm_guard_available']
    for col in missing_cols:
        mask = np.random.random(len(df)) < 0.02  # 2% missing
        df.loc[mask, col] = np.nan
    
    # Add measurement delays
    df['time_to_withdraw_after_fraud'] += np.random.exponential(3, len(df))
    
    # Add small amount variations (data entry errors)
    outlier_mask = np.random.random(len(df)) < 0.01  # 1% outliers
    df.loc[outlier_mask, 'amount'] *= np.random.uniform(0.95, 1.05, outlier_mask.sum())
    
    print(f"   ✓ Added 2% missing values and realistic noise")
    
    # ==================== SAVE ENHANCED DATASET ====================
    print("\n💾 Saving Enhanced Dataset...")
    
    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    df.to_csv(output_path, index=False)
    
    print(f"   ✓ Saved to: {output_path}")
    print(f"   ✓ Final shape: {df.shape}")
    print(f"   ✓ Original features: 27")
    print(f"   ✓ New features added: {df.shape[1] - 27}")
    print(f"   ✓ Total features: {df.shape[1]}")
    
    # ==================== SUMMARY ====================
    print("\n" + "="*70)
    print("✅ ENHANCEMENT COMPLETE!")
    print("="*70)
    print("\n📈 Feature Summary:")
    print(f"   • Temporal Features: 9")
    print(f"   • Location Features: 2")
    print(f"   • Behavioral Features: 4")
    print(f"   • Aggregation Features: 5")
    print(f"   • Interaction Features: 6")
    print(f"   • Composite Score: 1")
    print(f"   • Total New Features: {df.shape[1] - 27}")
    
    print("\n🎯 Next Steps:")
    print("   1. Run: python src/fix_model_training.py")
    print("   2. Or use: python src/run_complete_pipeline.py")
    
    return df

if __name__ == "__main__":
    enhanced_df = enhance_dataset()