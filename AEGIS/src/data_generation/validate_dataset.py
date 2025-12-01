"""
AEGIS Dataset Validation Script
Validates data quality, logical consistency, and readiness for CST-Transformer
Save as: AEGIS/src/data_generation/validate_dataset.py
Run from AEGIS folder: python src/data_generation/validate_dataset.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import json

class ATMDatasetValidator:
    """Comprehensive validation for AEGIS dataset"""
    
    def __init__(self, dataset_path='data/raw/atm_fraud_dataset.csv'):
        self.dataset_path = Path(dataset_path)
        self.df = None
        self.validation_results = {
            'passed': [],
            'failed': [],
            'warnings': []
        }
        
        self.india_bounds = {
            'lat_min': 8.0,
            'lat_max': 37.0,
            'lon_min': 68.0,
            'lon_max': 97.5
        }
        
        self.valid_fraud_types = {
            'Card_Skimming', 'OTP_Theft', 'ATM_Impersonation',
            'Mule_Withdrawal', 'UPI_Pull_Fraud', 'Card_Not_Present',
            'SIM_Swap_ATM', 'Cloned_Card'
        }
        
    def load_dataset(self):
        """Load and initial check"""
        print("="*70)
        print("[*] AEGIS DATASET VALIDATION")
        print("="*70)
        print(f"\nLoading dataset from: {self.dataset_path.absolute()}\n")
        
        if not self.dataset_path.exists():
            print(f"[FAIL] ERROR: Dataset not found at {self.dataset_path}")
            print("Please run generate_dataset.py first!")
            return False
        
        try:
            self.df = pd.read_csv(self.dataset_path)
            print(f"[OK] Dataset loaded successfully")
            print(f"   Shape: {self.df.shape}")
            print(f"   Memory: {self.df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
            return True
        except Exception as e:
            print(f"[FAIL] ERROR loading dataset: {e}")
            return False
    
    def check_missing_values(self):
        """Check for missing values"""
        print("\n" + "-"*70)
        print("1. MISSING VALUE CHECK")
        print("-"*70)
        
        missing = self.df.isnull().sum()
        total_missing = missing.sum()
        
        if total_missing == 0:
            print("[OK] PASSED: No missing values detected")
            self.validation_results['passed'].append('No missing values')
        else:
            print(f"[FAIL] FAILED: {total_missing} missing values found:")
            for col, count in missing[missing > 0].items():
                print(f"   - {col}: {count} ({count/len(self.df)*100:.2f}%)")
            self.validation_results['failed'].append(f'{total_missing} missing values')
    
    def check_geographic_validity(self):
        """Validate GPS coordinates within India"""
        print("\n" + "-"*70)
        print("2. GEOGRAPHIC VALIDATION")
        print("-"*70)
        
        lat_valid = (
            (self.df['latitude'] >= self.india_bounds['lat_min']) &
            (self.df['latitude'] <= self.india_bounds['lat_max'])
        ).all()
        
        lon_valid = (
            (self.df['longitude'] >= self.india_bounds['lon_min']) &
            (self.df['longitude'] <= self.india_bounds['lon_max'])
        ).all()
        
        if lat_valid and lon_valid:
            print("[OK] PASSED: All coordinates within India bounds")
            print(f"   Latitude range: [{self.df['latitude'].min():.4f}, {self.df['latitude'].max():.4f}]")
            print(f"   Longitude range: [{self.df['longitude'].min():.4f}, {self.df['longitude'].max():.4f}]")
            self.validation_results['passed'].append('Geographic coordinates valid')
        else:
            if not lat_valid:
                invalid_lat = (~(
                    (self.df['latitude'] >= self.india_bounds['lat_min']) &
                    (self.df['latitude'] <= self.india_bounds['lat_max'])
                )).sum()
                print(f"[FAIL] FAILED: {invalid_lat} invalid latitude values")
                self.validation_results['failed'].append(f'{invalid_lat} invalid latitudes')
            
            if not lon_valid:
                invalid_lon = (~(
                    (self.df['longitude'] >= self.india_bounds['lon_min']) &
                    (self.df['longitude'] <= self.india_bounds['lon_max'])
                )).sum()
                print(f"[FAIL] FAILED: {invalid_lon} invalid longitude values")
                self.validation_results['failed'].append(f'{invalid_lon} invalid longitudes')
    
    def check_fraud_types(self):
        """Validate fraud type categories"""
        print("\n" + "-"*70)
        print("3. FRAUD TYPE VALIDATION")
        print("-"*70)
        
        unique_frauds = set(self.df['type_of_fraud'].unique())
        invalid_frauds = unique_frauds - self.valid_fraud_types
        
        if len(invalid_frauds) == 0:
            print("[OK] PASSED: All fraud types valid")
            print(f"   Found {len(unique_frauds)} fraud types:")
            for fraud in sorted(unique_frauds):
                count = (self.df['type_of_fraud'] == fraud).sum()
                print(f"   - {fraud}: {count} ({count/len(self.df)*100:.1f}%)")
            self.validation_results['passed'].append('Fraud types valid')
        else:
            print(f"[FAIL] FAILED: Invalid fraud types detected: {invalid_frauds}")
            self.validation_results['failed'].append(f'Invalid fraud types: {invalid_frauds}')
    
    def check_temporal_consistency(self):
        """Validate timestamp logic"""
        print("\n" + "-"*70)
        print("4. TEMPORAL CONSISTENCY CHECK")
        print("-"*70)
        
        self.df['fraud_timestamp'] = pd.to_datetime(self.df['fraud_timestamp'])
        self.df['withdrawal_timestamp'] = pd.to_datetime(self.df['withdrawal_timestamp'])
        
        temporal_errors = (self.df['withdrawal_timestamp'] <= self.df['fraud_timestamp']).sum()
        
        if temporal_errors == 0:
            print("[OK] PASSED: All withdrawals occur after fraud")
            time_diff = (self.df['withdrawal_timestamp'] - self.df['fraud_timestamp']).dt.total_seconds() / 60
            print(f"   Average time to withdraw: {time_diff.mean():.1f} minutes")
            print(f"   Min: {time_diff.min():.1f} min, Max: {time_diff.max():.1f} min")
            self.validation_results['passed'].append('Temporal consistency valid')
        else:
            print(f"[FAIL] FAILED: {temporal_errors} records have withdrawal before fraud")
            self.validation_results['failed'].append(f'{temporal_errors} temporal inconsistencies')
    
    def check_numerical_ranges(self):
        """Validate numerical field ranges"""
        print("\n" + "-"*70)
        print("5. NUMERICAL RANGE VALIDATION")
        print("-"*70)
        
        checks = {
            'amount': (0, 1000000, 'Amount'),
            'historical_risk_score_of_location': (0, 1, 'Risk Score'),
            'distance_from_previous_fraud': (0, None, 'Distance'),
            'time_to_withdraw_after_fraud': (0, 1440, 'Time to Withdraw')
        }
        
        all_passed = True
        for col, (min_val, max_val, label) in checks.items():
            if col in self.df.columns:
                if min_val is not None:
                    below_min = (self.df[col] < min_val).sum()
                    if below_min > 0:
                        print(f"[FAIL] {label}: {below_min} values below minimum ({min_val})")
                        all_passed = False
                
                if max_val is not None:
                    above_max = (self.df[col] > max_val).sum()
                    if above_max > 0:
                        print(f"[FAIL] {label}: {above_max} values above maximum ({max_val})")
                        all_passed = False
                
                if (min_val is None or (self.df[col] >= min_val).all()) and \
                   (max_val is None or (self.df[col] <= max_val).all()):
                    print(f"[OK] {label}: Range valid [{self.df[col].min():.2f}, {self.df[col].max():.2f}]")
        
        if all_passed:
            self.validation_results['passed'].append('Numerical ranges valid')
        else:
            self.validation_results['failed'].append('Some numerical ranges invalid')
    
    def check_class_balance(self):
        """Check target variable distribution"""
        print("\n" + "-"*70)
        print("6. CLASS BALANCE ANALYSIS")
        print("-"*70)
        
        hotspot_dist = self.df['predicted_hotspot_label'].value_counts()
        hotspot_ratio = hotspot_dist[1] / len(self.df) if 1 in hotspot_dist else 0
        
        print(f"Predicted Hotspot Distribution:")
        print(f"   Hotspots (1): {hotspot_dist.get(1, 0)} ({hotspot_ratio:.1%})")
        print(f"   Non-hotspots (0): {hotspot_dist.get(0, 0)} ({1-hotspot_ratio:.1%})")
        
        if 0.45 <= hotspot_ratio <= 0.55:
            print(f"[OK] PASSED: Well-balanced dataset")
            self.validation_results['passed'].append('Dataset balanced')
        else:
            print(f"[!]  WARNING: Imbalanced dataset (target: 50%, actual: {hotspot_ratio:.1%})")
            self.validation_results['warnings'].append('Dataset imbalance')
    
    def check_duplicate_records(self):
        """Check for duplicate records"""
        print("\n" + "-"*70)
        print("7. DUPLICATE RECORD CHECK")
        print("-"*70)
        
        duplicate_complaints = self.df['complaint_id'].duplicated().sum()
        duplicate_transactions = self.df['transaction_id'].duplicated().sum()
        
        if duplicate_complaints == 0 and duplicate_transactions == 0:
            print("[OK] PASSED: No duplicate IDs found")
            print(f"   Unique complaint_ids: {self.df['complaint_id'].nunique()}")
            print(f"   Unique transaction_ids: {self.df['transaction_id'].nunique()}")
            print(f"   Unique atm_ids: {self.df['atm_id'].nunique()}")
            self.validation_results['passed'].append('No duplicates')
        else:
            if duplicate_complaints > 0:
                print(f"[FAIL] FAILED: {duplicate_complaints} duplicate complaint_ids")
            if duplicate_transactions > 0:
                print(f"[FAIL] FAILED: {duplicate_transactions} duplicate transaction_ids")
            self.validation_results['failed'].append('Duplicate IDs found')
    
    def generate_summary_report(self):
        """Generate final validation summary"""
        print("\n" + "="*70)
        print("[*] VALIDATION SUMMARY")
        print("="*70)
        
        print(f"\n[OK] Passed Checks: {len(self.validation_results['passed'])}")
        for item in self.validation_results['passed']:
            print(f"   • {item}")
        
        if self.validation_results['warnings']:
            print(f"\n[!]  Warnings: {len(self.validation_results['warnings'])}")
            for item in self.validation_results['warnings']:
                print(f"   • {item}")
        
        if self.validation_results['failed']:
            print(f"\n[FAIL] Failed Checks: {len(self.validation_results['failed'])}")
            for item in self.validation_results['failed']:
                print(f"   • {item}")
        
        print("\n" + "="*70)
        if len(self.validation_results['failed']) == 0:
            print("[OK] OVERALL: DATASET READY FOR CST-TRANSFORMER TRAINING")
            print("="*70)
            overall_status = "PASSED"
        else:
            print("[FAIL] OVERALL: DATASET NEEDS CORRECTIONS")
            print("="*70)
            overall_status = "FAILED"
        
        report = {
            'validation_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'dataset_path': str(self.dataset_path),
            'overall_status': overall_status,
            'checks': {
                'passed': self.validation_results['passed'],
                'warnings': self.validation_results['warnings'],
                'failed': self.validation_results['failed']
            },
            'dataset_stats': {
                'total_records': len(self.df),
                'total_features': len(self.df.columns),
                'hotspot_ratio': float(self.df['predicted_hotspot_label'].mean()),
                'fraud_ratio': float(self.df['actual_outcome'].mean())
            }
        }
        
        report_path = self.dataset_path.parent / 'validation_report.json'
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=4)
        
        print(f"\n[*] Validation report saved: {report_path.absolute()}\n")
        return overall_status == "PASSED"
    
    def run_all_validations(self):
        """Execute complete validation pipeline"""
        if not self.load_dataset():
            return False
        
        self.check_missing_values()
        self.check_geographic_validity()
        self.check_fraud_types()
        self.check_temporal_consistency()
        self.check_numerical_ranges()
        self.check_class_balance()
        self.check_duplicate_records()
        
        return self.generate_summary_report()

def main():
    validator = ATMDatasetValidator()
    success = validator.run_all_validations()
    
    if success:
        print("[OK] Next step: Begin model training")
        print("   python src/models/transformers/train_cst_transformer.py\n")
    else:
        print("[!]  Please fix validation errors before training\n")

if __name__ == "__main__":
    main()