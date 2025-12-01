import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import json
from pathlib import Path

class ATMFraudDatasetGenerator:
    """Generate realistic ATM fraud hotspot dataset"""
    
    def __init__(self, n_samples=1000, seed=42):
        self.n_samples = n_samples
        np.random.seed(seed)
        random.seed(seed)
        
        # Indian major cities with ATM clusters
        self.cities = {
            'Mumbai': {'lat': 19.0760, 'lon': 72.8777, 'state': 'Maharashtra', 'atm_density': 0.25},
            'Delhi': {'lat': 28.7041, 'lon': 77.1025, 'state': 'Delhi', 'atm_density': 0.20},
            'Bangalore': {'lat': 12.9716, 'lon': 77.5946, 'state': 'Karnataka', 'atm_density': 0.15},
            'Hyderabad': {'lat': 17.3850, 'lon': 78.4867, 'state': 'Telangana', 'atm_density': 0.12},
            'Chennai': {'lat': 13.0827, 'lon': 80.2707, 'state': 'Tamil Nadu', 'atm_density': 0.10},
            'Kolkata': {'lat': 22.5726, 'lon': 88.3639, 'state': 'West Bengal', 'atm_density': 0.08},
            'Pune': {'lat': 18.5204, 'lon': 73.8567, 'state': 'Maharashtra', 'atm_density': 0.05},
            'Ahmedabad': {'lat': 23.0225, 'lon': 72.5714, 'state': 'Gujarat', 'atm_density': 0.05}
        }
        
        # Fraud types with behavioral characteristics
        self.fraud_types = {
            'Card_Skimming': {
                'time_window': (30, 180),
                'amount_range': (5000, 40000),
                'distance_pattern': (2, 15),
                'hotspot_likelihood': 0.75,
                'repeat_rate': 0.6
            },
            'OTP_Theft': {
                'time_window': (10, 90),
                'amount_range': (3000, 50000),
                'distance_pattern': (5, 30),
                'hotspot_likelihood': 0.70,
                'repeat_rate': 0.5
            },
            'ATM_Impersonation': {
                'time_window': (60, 240),
                'amount_range': (10000, 75000),
                'distance_pattern': (1, 10),
                'hotspot_likelihood': 0.80,
                'repeat_rate': 0.7
            },
            'Mule_Withdrawal': {
                'time_window': (120, 480),
                'amount_range': (20000, 100000),
                'distance_pattern': (10, 50),
                'hotspot_likelihood': 0.65,
                'repeat_rate': 0.4
            },
            'UPI_Pull_Fraud': {
                'time_window': (5, 60),
                'amount_range': (1000, 30000),
                'distance_pattern': (8, 35),
                'hotspot_likelihood': 0.60,
                'repeat_rate': 0.3
            },
            'Card_Not_Present': {
                'time_window': (180, 720),
                'amount_range': (15000, 150000),
                'distance_pattern': (20, 80),
                'hotspot_likelihood': 0.55,
                'repeat_rate': 0.35
            },
            'SIM_Swap_ATM': {
                'time_window': (15, 120),
                'amount_range': (25000, 100000),
                'distance_pattern': (3, 20),
                'hotspot_likelihood': 0.85,
                'repeat_rate': 0.65
            },
            'Cloned_Card': {
                'time_window': (45, 300),
                'amount_range': (8000, 60000),
                'distance_pattern': (5, 25),
                'hotspot_likelihood': 0.72,
                'repeat_rate': 0.55
            }
        }
        
        self.banks = [
            'SBI001', 'HDFC002', 'ICICI003', 'AXIS004', 'PNB005',
            'BOB006', 'KOTAK007', 'INDUS008', 'YES009', 'IDBI010'
        ]
        
        self.device_types = ['ATM', 'UPI', 'POS']
        self.network_types = ['4G', '5G', 'Wired', '3G']
        
    def haversine_distance(self, lat1, lon1, lat2, lon2):
        """Calculate distance in meters between two GPS points"""
        R = 6371000
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
        c = 2 * np.arcsin(np.sqrt(a))
        return R * c
    
    def generate_atm_id(self, city, index):
        """Generate realistic ATM ID"""
        city_code = city[:3].upper()
        bank_code = random.choice(self.banks)[:3]
        return f"{bank_code}_{city_code}_ATM_{index:04d}"
    
    def calculate_historical_risk(self, fraud_type, city, time_of_day):
        """Calculate historical risk score based on patterns"""
        base_risk = self.fraud_types[fraud_type]['hotspot_likelihood']
        
        time_factor = 1.0
        if 22 <= time_of_day or time_of_day <= 6:
            time_factor = 1.3
        elif 6 < time_of_day <= 9:
            time_factor = 0.8
        elif 18 <= time_of_day < 22:
            time_factor = 1.1
        
        city_factor = self.cities[city]['atm_density'] * 2
        noise = np.random.normal(0, 0.1)
        risk_score = base_risk * time_factor * (1 + city_factor) + noise
        return np.clip(risk_score, 0, 1)
    
    def generate_dataset(self):
        """Generate complete dataset"""
        print("="*70)
        print("[*] AEGIS ATM FRAUD DATASET GENERATOR")
        print("="*70)
        print(f"\nGenerating {self.n_samples} records...\n")
        
        data = []
        start_date = datetime(2024, 1, 1)
        previous_frauds = {}
        
        for i in range(self.n_samples):
            city = random.choices(
                list(self.cities.keys()),
                weights=[c['atm_density'] for c in self.cities.values()]
            )[0]
            city_data = self.cities[city]
            
            fraud_type = random.choice(list(self.fraud_types.keys()))
            fraud_pattern = self.fraud_types[fraud_type]
            
            lat = city_data['lat'] + np.random.normal(0, 0.05)
            lon = city_data['lon'] + np.random.normal(0, 0.05)
            
            days_offset = random.randint(0, 365)
            hour = random.randint(0, 23)
            minute = random.randint(0, 59)
            
            fraud_timestamp = start_date + timedelta(days=days_offset, hours=hour, minutes=minute)
            
            time_min, time_max = fraud_pattern['time_window']
            time_to_withdraw = np.random.uniform(time_min, time_max)
            withdrawal_timestamp = fraud_timestamp + timedelta(minutes=time_to_withdraw)
            
            amount_min, amount_max = fraud_pattern['amount_range']
            amount = np.random.uniform(amount_min, amount_max)
            
            if fraud_type in previous_frauds:
                prev_lat, prev_lon = previous_frauds[fraud_type]
                distance_from_previous = self.haversine_distance(lat, lon, prev_lat, prev_lon)
            else:
                distance_from_previous = 0
            
            previous_frauds[fraud_type] = (lat, lon)
            
            historical_risk = self.calculate_historical_risk(fraud_type, city, hour)
            
            atm_id = self.generate_atm_id(city, i)
            bank_code = random.choice(self.banks)
            device_type = random.choices(self.device_types, weights=[0.6, 0.25, 0.15])[0]
            
            cctv_present = random.choices([0, 1], weights=[0.3, 0.7])[0]
            guard_available = random.choices([0, 1], weights=[0.6, 0.4])[0]
            network_type = random.choice(self.network_types)
            
            complaint_id = f"NCRP2024{i+1:06d}"
            transaction_id = f"TXN{random.randint(100000000, 999999999)}"
            
            hotspot_probability = (
                fraud_pattern['hotspot_likelihood'] * 0.4 +
                (1 - min(distance_from_previous / 50000, 1)) * 0.2 +
                ((1 - cctv_present) * 0.5 + (1 - guard_available) * 0.5) * 0.2 +
                historical_risk * 0.2
            )
            
            if i < self.n_samples // 2:
                predicted_hotspot = 1
                actual_outcome = 1 if random.random() < 0.85 else 0
            else:
                predicted_hotspot = 0
                actual_outcome = 0 if random.random() < 0.80 else 1
            
            record = {
                'complaint_id': complaint_id,
                'transaction_id': transaction_id,
                'atm_id': atm_id,
                'latitude': round(lat, 6),
                'longitude': round(lon, 6),
                'district': city,
                'state': city_data['state'],
                'fraud_timestamp': fraud_timestamp.strftime('%Y-%m-%d %H:%M:%S'),
                'withdrawal_timestamp': withdrawal_timestamp.strftime('%Y-%m-%d %H:%M:%S'),
                'hour_of_day': hour,
                'day_of_week': fraud_timestamp.weekday(),
                'is_weekend': 1 if fraud_timestamp.weekday() >= 5 else 0,
                'time_to_withdraw_after_fraud': round(time_to_withdraw, 2),
                'type_of_fraud': fraud_type,
                'amount': round(amount, 2),
                'device_type': device_type,
                'bank_code': bank_code,
                'distance_from_previous_fraud': round(distance_from_previous, 2),
                'historical_risk_score_of_location': round(historical_risk, 4),
                'cctv_present': cctv_present,
                'atm_guard_available': guard_available,
                'network_type': network_type,
                'repeat_fraud_in_area': 1 if distance_from_previous < 5000 else 0,
                'fraud_cluster_density': min(int(historical_risk * 10), 10),
                'predicted_hotspot_label': predicted_hotspot,
                'actual_outcome': actual_outcome,
                'hotspot_probability_score': round(hotspot_probability, 4)
            }
            
            data.append(record)
            
            if (i + 1) % 100 == 0:
                print(f"[*] Generated {i + 1}/{self.n_samples} records")
        
        df = pd.DataFrame(data)
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        print(f"\n[OK] Dataset generation complete!")
        print(f"   Shape: {df.shape}")
        print(f"   Hotspots: {df['predicted_hotspot_label'].sum()} ({df['predicted_hotspot_label'].mean():.1%})")
        print(f"   Actual fraud: {df['actual_outcome'].sum()} ({df['actual_outcome'].mean():.1%})")
        
        return df
    
    def save_dataset(self, df, output_path='data/raw/atm_fraud_dataset.csv'):
        """Save dataset and metadata"""
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        df.to_csv(output_file, index=False)
        print(f"\n[*] Dataset saved to: {output_file.absolute()}")
        
        metadata = {
            'generation_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'n_records': len(df),
            'n_features': len(df.columns),
            'hotspot_distribution': {
                'predicted_hotspots': int(df['predicted_hotspot_label'].sum()),
                'actual_frauds': int(df['actual_outcome'].sum()),
                'balance_ratio': float(df['predicted_hotspot_label'].mean())
            },
            'fraud_types': {k: int(v) for k, v in df['type_of_fraud'].value_counts().to_dict().items()},
            'cities': {k: int(v) for k, v in df['district'].value_counts().to_dict().items()},
            'date_range': {
                # ensure we compute min/max on datetimes and store ISO-formatted strings
                'start': None,
                'end': None
            },
            'features': list(df.columns),
            'geographic_bounds': {
                'min_lat': float(df['latitude'].min()),
                'max_lat': float(df['latitude'].max()),
                'min_lon': float(df['longitude'].min()),
                'max_lon': float(df['longitude'].max())
            }
        }

        # compute date range robustly from datetime-parsed column
        try:
            fraud_ts = pd.to_datetime(df['fraud_timestamp'], errors='coerce')
            if fraud_ts.notna().any():
                metadata['date_range']['start'] = fraud_ts.min().strftime('%Y-%m-%d %H:%M:%S')
                metadata['date_range']['end'] = fraud_ts.max().strftime('%Y-%m-%d %H:%M:%S')
        except Exception:
            # leave as None if any issue
            pass

        metadata_file = output_file.parent / 'dataset_metadata.json'
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=4)

        print(f"[*] Metadata saved to: {metadata_file.absolute()}")
        return output_file

def main():
    print("\n" + "="*70)
    print("[*] STARTING AEGIS DATASET GENERATION")
    print("="*70 + "\n")
    
    generator = ATMFraudDatasetGenerator(n_samples=1000, seed=42)
    df = generator.generate_dataset()
    output_path = generator.save_dataset(df)
    
    print("\n" + "="*70)
    print("[*] DATASET PREVIEW (First 10 Rows)")
    print("="*70)
    
    preview_cols = [
        'complaint_id', 'district', 'type_of_fraud', 'amount',
        'time_to_withdraw_after_fraud', 'predicted_hotspot_label', 'actual_outcome'
    ]
    print(df[preview_cols].head(10).to_string(index=False))
    
    print("\n" + "="*70)
    print("[OK] GENERATION COMPLETE!")
    print("="*70)
    print(f"\nNext step: Run validation script")
    print(f"python src/data_generation/validate_dataset.py\n")

if __name__ == "__main__":
    main()