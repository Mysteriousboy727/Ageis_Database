"""
AEGIS - Proper Feature Engineering (FIXED VERSION)
Following IEEE and Kaggle fraud detection best practices
Prevents data leakage and improves genuine accuracy
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit
import warnings
warnings.filterwarnings('ignore')

def create_proper_features(df):
    """
    Create features WITHOUT data leakage
    Based on IEEE fraud detection standards
    """
    print("="*70)
    print("🔧 PROPER FEATURE ENGINEERING (No Data Leakage)")
    print("="*70)
    
    # Make a copy
    df = df.copy()
    
    # Remove duplicate column
    if 'predicted_hotspot' in df.columns:
        df = df.drop('predicted_hotspot', axis=1)
    
    # Convert timestamps
    df['fraud_timestamp'] = pd.to_datetime(df['fraud_timestamp'])
    df['withdrawal_timestamp'] = pd.to_datetime(df['withdrawal_timestamp'])
    
    # Sort by time (CRITICAL for no leakage)
    df = df.sort_values('fraud_timestamp').reset_index(drop=True)
    
    print("\n[1/6] ⏰ Time-Based Features (No Leakage)")
    print("-" * 70)
    
    # Time features (these are safe - no future data)
    df['hour_sin'] = np.sin(2 * np.pi * df['hour_of_day'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour_of_day'] / 24)
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    # Month and quarter (safe)
    df['month'] = df['fraud_timestamp'].dt.month
    df['quarter'] = df['fraud_timestamp'].dt.quarter
    df['day_of_month'] = df['fraud_timestamp'].dt.day
    
    # Business logic features
    df['is_business_hours'] = df['hour_of_day'].between(9, 17).astype(int)
    df['is_night'] = ((df['hour_of_day'] >= 22) | (df['hour_of_day'] <= 6)).astype(int)
    df['is_month_end'] = (df['day_of_month'] > 25).astype(int)
    
    print(f"   ✓ Created 10 temporal features")
    
    print("\n[2/6] 📍 Location Features (No Leakage)")
    print("-" * 70)
    
    # Location features (using only current row data)
    df['lat_lon_product'] = df['latitude'] * df['longitude']
    df['lat_squared'] = df['latitude'] ** 2
    df['lon_squared'] = df['longitude'] ** 2
    
    # Distance from major city centers (predefined, no leakage)
    major_cities = {
        'Mumbai': (19.0760, 72.8777),
        'Delhi': (28.7041, 77.1025),
        'Bangalore': (12.9716, 77.5946),
        'Hyderabad': (17.3850, 78.4867),
        'Chennai': (13.0827, 80.2707)
    }
    
    for city, (lat, lon) in major_cities.items():
        df[f'dist_from_{city.lower()}'] = np.sqrt(
            (df['latitude'] - lat)**2 + (df['longitude'] - lon)**2
        )
    
    print(f"   ✓ Created 8 location features")
    
    print("\n[3/6] 💰 Amount Features (No Leakage)")
    print("-" * 70)
    
    # Amount-based features (using only row data)
    df['amount_log'] = np.log1p(df['amount'])
    df['amount_sqrt'] = np.sqrt(df['amount'])
    df['amount_rounded'] = (df['amount'] / 1000).round() * 1000  # Round to nearest 1000
    df['is_round_amount'] = (df['amount'] % 1000 == 0).astype(int)
    
    # Amount risk bins (FIXED - handle NaN properly)
    df['amount_risk_level'] = pd.cut(df['amount'], 
                                     bins=[0, 5000, 15000, 30000, np.inf], 
                                     labels=[1, 2, 3, 4])
    df['amount_risk_level'] = df['amount_risk_level'].fillna(1).astype(int)
    
    print(f"   ✓ Created 5 amount features")
    
    print("\n[4/6] 🎯 Interaction Features (No Leakage)")
    print("-" * 70)
    
    # Interactions (safe combinations of existing features)
    df['night_high_amount'] = df['is_night'] * (df['amount'] > 30000).astype(int)
    df['night_no_guard'] = df['is_night'] * (1 - df['atm_guard_available'])
    df['weekend_night'] = df['is_weekend'] * df['is_night']
    df['no_cctv_high_risk'] = (1 - df['cctv_present']) * df['historical_risk_score_of_location']
    df['quick_withdrawal'] = (df['time_to_withdraw_after_fraud'] < 60).astype(int)
    
    print(f"   ✓ Created 5 interaction features")
    
    print("\n[5/6] 📊 Historical Features (Proper Time-Aware)")
    print("-" * 70)
    
    # PROPER historical features (only using PAST data for each row)
    # For each ATM, count how many frauds happened BEFORE this row
    df['atm_fraud_count_before'] = df.groupby('atm_id').cumcount()
    
    # For each district, calculate fraud rate up to (but not including) this row
    df['district_fraud_rate_expanding'] = (
        df.groupby('district')['actual_outcome']
        .expanding().mean()
        .reset_index(level=0, drop=True)
        .shift(1)  # Shift to exclude current row
        .fillna(0)
    )
    
    # Time since last fraud at this ATM
    df['hours_since_last_atm_fraud'] = (
        df.groupby('atm_id')['fraud_timestamp']
        .diff()
        .dt.total_seconds() / 3600
    ).fillna(999)
    
    # Simplified version - count frauds in district (no complex time window for now)
    df['frauds_district_count'] = df.groupby('district').cumcount()
    
    print(f"   ✓ Created 4 proper historical features")
    
    print("\n[6/6] 🛡️ Domain Knowledge Features")
    print("-" * 70)
    
    # Features based on fraud detection domain knowledge
    df['suspicious_time'] = (
        (df['is_night'] == 1) | 
        ((df['hour_of_day'] >= 12) & (df['hour_of_day'] <= 14))  # Lunch hour
    ).astype(int)
    
    df['suspicious_amount'] = (
        ((df['amount'] > 50000) | (df['amount'] % 1000 == 0)) & 
        (df['amount'] > 10000)
    ).astype(int)
    
    df['high_risk_combination'] = (
        (df['historical_risk_score_of_location'] > 0.6) &
        (df['is_night'] == 1) &
        (df['cctv_present'] == 0)
    ).astype(int)
    
    print(f"   ✓ Created 3 domain features")
    
    # Drop original timestamp columns for modeling
    df = df.drop(['fraud_timestamp', 'withdrawal_timestamp'], axis=1)
    
    return df

def main():
    """Main execution"""
    
    # Load original data
    df = pd.read_csv('data/raw/atm_fraud_dataset.csv')
    print(f"\n📂 Loaded original dataset: {df.shape}")
    
    # Create proper features
    df_enhanced = create_proper_features(df)
    
    # Save
    output_path = Path('data/processed/atm_fraud_proper.csv')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_enhanced.to_csv(output_path, index=False)
    
    print("\n" + "="*70)
    print("✅ PROPER FEATURE ENGINEERING COMPLETE")
    print("="*70)
    print(f"\n📊 Results:")
    print(f"   Original features: 28")
    print(f"   Total features now: {df_enhanced.shape[1]}")
    print(f"   New features added: {df_enhanced.shape[1] - 28}")
    print(f"   Saved to: {output_path}")
    
    print("\n🎯 Next step:")
    print("   python src/compare_proper_accuracy.py")

if __name__ == "__main__":
    main()