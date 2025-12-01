"""
AEGIS Hotspot Prediction Module
Real-time prediction of fraud hotspots
Save as: AEGIS/src/prediction/predict_hotspots.py
"""

import torch
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
import json
from datetime import datetime
import sys
sys.path.append(str(Path(__file__).parent.parent))

from models.transformers.train_cst_transformer import SpatioTemporalTransformer

class HotspotPredictor:
    """Real-time hotspot prediction engine"""
    
    def __init__(self, model_path='models/saved_models/cst_transformer_final.pth',
                 preprocessor_path='models/saved_models/preprocessor.pkl',
                 metadata_path='models/saved_models/training_metadata.json'):
        
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Load metadata
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)
        
        # Load preprocessor
        with open(preprocessor_path, 'rb') as f:
            preprocessor_data = pickle.load(f)
        
        self.scaler = preprocessor_data['scaler']
        self.label_encoders = preprocessor_data['label_encoders']
        self.feature_names = preprocessor_data['feature_names']
        
        # Load model
        input_dim = self.metadata['model_architecture']['input_dim']
        self.model = SpatioTemporalTransformer(
            input_dim=input_dim,
            d_model=self.metadata['model_architecture']['d_model'],
            nhead=self.metadata['model_architecture']['nhead'],
            num_layers=self.metadata['model_architecture']['num_layers']
        ).to(self.device)
        
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"[SUCCESS] Model loaded successfully (ROC-AUC: {self.metadata['test_auc']:.4f})")
    
    def preprocess_complaint(self, complaint_data):
        """Preprocess single complaint for prediction"""
        df = pd.DataFrame([complaint_data])
        
        # Engineer features (same as training)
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
        
        # Encode categoricals
        for col, encoder in self.label_encoders.items():
            if col in df.columns:
                # Handle both dict-based and sklearn LabelEncoder objects
                if isinstance(encoder, dict):
                    vals = df[col].fillna('@@MISSING@@').astype(str)
                    df[col + '_encoded'] = vals.map(encoder).fillna(-1).astype(int)
                else:
                    df[col + '_encoded'] = encoder.transform(df[col])
        
        # Select features in correct order
        X = df[self.feature_names].values
        
        # Scale
        X_scaled = self.scaler.transform(X)
        
        return X_scaled
    
    def predict(self, complaint_data, return_probability=True):
        """Predict if location will be a hotspot"""
        # Preprocess
        X = self.preprocess_complaint(complaint_data)
        
        # Convert to tensor
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(X_tensor)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs.data, 1)
        
        prediction = predicted.cpu().numpy()[0]
        probability = probs[0, 1].cpu().numpy()
        
        result = {
            'is_hotspot': bool(prediction == 1),
            'hotspot_probability': float(probability),
            'risk_level': self._get_risk_level(probability),
            'alert_priority': self._get_alert_priority(probability, complaint_data),
            'recommended_actions': self._get_recommendations(probability, complaint_data)
        }
        
        return result
    
    def _get_risk_level(self, probability):
        """Categorize risk level"""
        if probability >= 0.8:
            return 'CRITICAL'
        elif probability >= 0.6:
            return 'HIGH'
        elif probability >= 0.4:
            return 'MEDIUM'
        else:
            return 'LOW'
    
    def _get_alert_priority(self, probability, complaint_data):
        """Calculate alert priority for LEA"""
        # Base priority from probability
        priority_score = probability * 100
        
        # Boost for high-value frauds
        if complaint_data.get('amount', 0) > 50000:
            priority_score += 10
        
        # Boost for repeat locations
        if complaint_data.get('repeat_fraud_in_area', 0) == 1:
            priority_score += 15
        
        # Boost for vulnerable ATMs
        if complaint_data.get('cctv_present', 1) == 0:
            priority_score += 10
        
        # Boost for time-sensitive cases
        if complaint_data.get('time_to_withdraw_after_fraud', 180) < 60:
            priority_score += 20
        
        return min(int(priority_score), 100)
    
    def _get_recommendations(self, probability, complaint_data):
        """Generate action recommendations"""
        recommendations = []
        
        if probability >= 0.7:
            recommendations.append("IMMEDIATE: Deploy LEA to predicted location")
            recommendations.append("ACTIVATE: NPCI digital cordon for 5km radius")
            recommendations.append("ALERT: Nearby ATM operators")
        
        if probability >= 0.5:
            recommendations.append("MONITOR: Real-time surveillance activation")
            recommendations.append("NOTIFY: Local police station")
        
        if complaint_data.get('cctv_present', 1) == 0:
            recommendations.append("REQUEST: Emergency CCTV activation if available")
        
        if complaint_data.get('time_to_withdraw_after_fraud', 180) < 90:
            recommendations.append("URGENT: Time window < 90 minutes")
        
        return recommendations
    
    def predict_batch(self, complaints_df):
        """Predict for multiple complaints"""
        results = []
        
        for idx, row in complaints_df.iterrows():
            complaint_data = row.to_dict()
            result = self.predict(complaint_data)
            result['complaint_id'] = complaint_data.get('complaint_id', f'BATCH_{idx}')
            results.append(result)
        
        return pd.DataFrame(results)

def demo_prediction():
    """Demo: Predict on sample complaints"""
    print("="*70)
    print("[*] AEGIS HOTSPOT PREDICTION DEMO")
    print("="*70)
    
    # Initialize predictor
    print("\n[*] Loading model...")
    predictor = HotspotPredictor()
    
    # Sample complaint 1: High-risk scenario
    print("\n" + "-"*70)
    print("SCENARIO 1: High-Risk Card Skimming")
    print("-"*70)
    
    complaint1 = {
        'complaint_id': 'NCRP2024TEST001',
        'latitude': 19.0760,
        'longitude': 72.8777,
        'district': 'Mumbai',
        'state': 'Maharashtra',
        'fraud_timestamp': '2024-11-26 22:30:00',
        'withdrawal_timestamp': '2024-11-26 23:15:00',
        'hour_of_day': 22,
        'day_of_week': 1,
        'is_weekend': 0,
        'time_to_withdraw_after_fraud': 45.0,
        'type_of_fraud': 'Card_Skimming',
        'amount': 35000.0,
        'device_type': 'ATM',
        'bank_code': 'SBI001',
        'distance_from_previous_fraud': 2500.0,
        'historical_risk_score_of_location': 0.82,
        'cctv_present': 0,
        'atm_guard_available': 0,
        'network_type': '4G',
        'repeat_fraud_in_area': 1,
        'fraud_cluster_density': 8,
        'hotspot_probability_score': 0.85
    }
    
    result1 = predictor.predict(complaint1)
    
    print(f"\n[RESULT] Prediction:")
    print(f"   Hotspot: {'YES [!]' if result1['is_hotspot'] else 'NO [OK]'}")
    print(f"   Probability: {result1['hotspot_probability']:.2%}")
    print(f"   Risk Level: {result1['risk_level']}")
    print(f"   Alert Priority: {result1['alert_priority']}/100")
    print(f"\n[ACTIONS] Recommended:")
    for action in result1['recommended_actions']:
        print(f"   • {action}")
    
    # Sample complaint 2: Low-risk scenario
    print("\n" + "-"*70)
    print("SCENARIO 2: Low-Risk Online Fraud")
    print("-"*70)
    
    complaint2 = {
        'complaint_id': 'NCRP2024TEST002',
        'latitude': 12.9716,
        'longitude': 77.5946,
        'district': 'Bangalore',
        'state': 'Karnataka',
        'fraud_timestamp': '2024-11-26 14:00:00',
        'withdrawal_timestamp': '2024-11-26 20:30:00',
        'hour_of_day': 14,
        'day_of_week': 2,
        'is_weekend': 0,
        'time_to_withdraw_after_fraud': 390.0,
        'type_of_fraud': 'Card_Not_Present',
        'amount': 18000.0,
        'device_type': 'UPI',
        'bank_code': 'HDFC002',
        'distance_from_previous_fraud': 45000.0,
        'historical_risk_score_of_location': 0.35,
        'cctv_present': 1,
        'atm_guard_available': 1,
        'network_type': '5G',
        'repeat_fraud_in_area': 0,
        'fraud_cluster_density': 2,
        'hotspot_probability_score': 0.28
    }
    
    result2 = predictor.predict(complaint2)
    
    print(f"\n[RESULT] Prediction:")
    print(f"   Hotspot: {'YES [!]' if result2['is_hotspot'] else 'NO [OK]'}")
    print(f"   Probability: {result2['hotspot_probability']:.2%}")
    print(f"   Risk Level: {result2['risk_level']}")
    print(f"   Alert Priority: {result2['alert_priority']}/100")
    print(f"\n[ACTIONS] Recommended:")
    for action in result2['recommended_actions']:
        print(f"   • {action}")
    
    print("\n" + "="*70)
    print("[SUCCESS] PREDICTION DEMO COMPLETE")
    print("="*70)
    print("\nThe model successfully predicted hotspot likelihood!")
    print("In production, this would trigger real-time alerts to LEA.\n")

def main():
    """Run prediction demo"""
    try:
        demo_prediction()
    except FileNotFoundError as e:
        print(f"\n Error: {e}")
        print("\nMake sure you've run these steps first:")
        print("1. python src/preprocessing/preprocessor.py")
        print("2. python src/models/transformers/train_cst_transformer.py")
        print("\nThen run this script again.\n")

if __name__ == "__main__":
    main()