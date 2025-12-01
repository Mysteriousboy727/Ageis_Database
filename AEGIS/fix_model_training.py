"""
Diagnose and fix AEGIS model training issues
The model is currently not learning (ROC-AUC ~0.47, predicting all as hotspot)
Save as: AEGIS/fix_model_training.py
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json
import glob

def find_dataset_file():
    """Find the dataset CSV file"""
    possible_paths = [
        'data/raw/aegis_atm_fraud_dataset.csv',
        'data/aegis_atm_fraud_dataset.csv',
        '../Ageis Dataset/aegis_atm_fraud_dataset.csv',
        'aegis_atm_fraud_dataset.csv'
    ]
    
    # Also search for any CSV in data directories
    csv_files = []
    for pattern in ['data/**/*.csv', '*.csv', '../*.csv']:
        csv_files.extend(glob.glob(pattern, recursive=True))
    
    # Try each path
    for path in possible_paths + csv_files:
        if Path(path).exists():
            return path
    
    return None

def diagnose_dataset():
    """Check for data quality issues"""
    print("="*70)
    print("[DIAGNOSIS] Analyzing Dataset Issues")
    print("="*70)
    
    # Find dataset
    dataset_path = find_dataset_file()
    if dataset_path is None:
        print("\n[ERROR] Cannot find dataset CSV file!")
        print("\nSearched in:")
        print("  - data/raw/aegis_atm_fraud_dataset.csv")
        print("  - data/aegis_atm_fraud_dataset.csv")
        print("\nPlease check if the dataset was generated.")
        print("Run: python src/data_generation/generate_dataset.py")
        return None
    
    print(f"\n[*] Found dataset: {dataset_path}")
    
    # Load data
    df = pd.read_csv(dataset_path)
    
    print(f"\n[1] Dataset Shape: {df.shape}")
    print(f"[2] Target Distribution:")
    print(df['predicted_hotspot'].value_counts())
    print(f"    Balance: {df['predicted_hotspot'].value_counts(normalize=True)}")
    
    # Check processed data
    print(f"\n[3] Checking Processed Arrays:")
    
    processed_files = {
        'X_train': 'data/processed/X_train.npy',
        'y_train': 'data/processed/y_train.npy',
        'X_val': 'data/processed/X_val.npy',
        'y_val': 'data/processed/y_val.npy',
        'X_test': 'data/processed/X_test.npy',
        'y_test': 'data/processed/y_test.npy'
    }
    
    missing_files = []
    for name, path in processed_files.items():
        if not Path(path).exists():
            missing_files.append(path)
    
    if missing_files:
        print(f"    [ERROR] Missing processed files:")
        for f in missing_files:
            print(f"      - {f}")
        print("\n    Run preprocessing first:")
        print("    python src/preprocessing/preprocessor.py")
        return None
    
    X_train = np.load('data/processed/X_train.npy')
    y_train = np.load('data/processed/y_train.npy')
    X_val = np.load('data/processed/X_val.npy')
    y_val = np.load('data/processed/y_val.npy')
    X_test = np.load('data/processed/X_test.npy')
    y_test = np.load('data/processed/y_test.npy')
    
    print(f"    X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"    X_val: {X_val.shape}, y_val: {y_val.shape}")
    print(f"    X_test: {X_test.shape}, y_test: {y_test.shape}")
    print(f"    Train target distribution: {np.bincount(y_train)}")
    print(f"    Val target distribution: {np.bincount(y_val)}")
    print(f"    Test target distribution: {np.bincount(y_test)}")
    
    # Check for NaN/Inf
    print(f"\n[4] Data Quality Checks:")
    print(f"    NaN in X_train: {np.isnan(X_train).sum()}")
    print(f"    Inf in X_train: {np.isinf(X_train).sum()}")
    print(f"    X_train range: [{X_train.min():.4f}, {X_train.max():.4f}]")
    print(f"    X_train mean: {X_train.mean():.4f}, std: {X_train.std():.4f}")
    
    # Check feature variance
    print(f"\n[5] Feature Variance Check:")
    feature_std = X_train.std(axis=0)
    zero_var_features = np.sum(feature_std < 0.01)
    print(f"    Features with near-zero variance: {zero_var_features}/{X_train.shape[1]}")
    if zero_var_features > 0:
        print(f"    [WARNING] Some features have very low variance!")
        print(f"    Low variance feature indices: {np.where(feature_std < 0.01)[0].tolist()}")
    
    # Check for constant predictions in original data
    print(f"\n[6] Original Target Analysis:")
    if 'hotspot_probability_score' in df.columns:
        print(f"    Hotspot probability score range: [{df['hotspot_probability_score'].min():.4f}, {df['hotspot_probability_score'].max():.4f}]")
        print(f"    Mean: {df['hotspot_probability_score'].mean():.4f}")
    
    # Correlation with target
    print(f"\n[7] Feature-Target Correlation (top 10):")
    correlations = []
    for i in range(X_train.shape[1]):
        corr = np.corrcoef(X_train[:, i], y_train)[0, 1]
        if not np.isnan(corr):
            correlations.append((i, corr))
    
    correlations.sort(key=lambda x: abs(x[1]), reverse=True)
    for i, (feat_idx, corr) in enumerate(correlations[:10]):
        print(f"    Feature {feat_idx}: {corr:.4f}")
    
    print("\n" + "="*70)
    
    # Key issue identification
    print("\n[KEY ISSUES IDENTIFIED]")
    issues = []
    
    if zero_var_features > 5:
        issues.append("Too many low-variance features")
    
    if len(correlations) > 0 and abs(correlations[0][1]) < 0.15:
        issues.append("Weak feature-target correlation (synthetic data issue)")
    
    if np.isnan(X_train).sum() > 0 or np.isinf(X_train).sum() > 0:
        issues.append("Data contains NaN or Inf values")
    
    if len(issues) == 0:
        print("  [!] No obvious data quality issues found")
        print("  [!] Main problem: Model architecture or training strategy")
    else:
        for issue in issues:
            print(f"  [!] {issue}")
    
    # Recommendations
    print("\n[RECOMMENDATIONS]")
    print("  1. Use simpler model (smaller transformer or Random Forest)")
    print("  2. Increase training epochs and lower learning rate")
    print("  3. Add class weights to handle any hidden imbalance")
    print("  4. Use stronger data augmentation")
    
    if len(correlations) > 0 and abs(correlations[0][1]) < 0.15:
        print("  5. [CRITICAL] Regenerate dataset with stronger patterns")
        print("     The synthetic data lacks learnable signals!")
    
    return {
        'zero_var_features': zero_var_features,
        'max_correlation': correlations[0][1] if correlations else 0,
        'issues': issues
    }

def create_improved_training_script():
    """Generate improved training script with better configuration"""
    
    improved_script = '''"""
IMPROVED CST-Transformer Training with Better Configuration
Save as: AEGIS/src/models/transformers/train_cst_transformer_improved.py
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import json
from datetime import datetime
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

class ATMFraudDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class ImprovedSpatioTemporalTransformer(nn.Module):
    """Improved transformer with better architecture for small datasets"""
    
    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2, dropout=0.3):
        super().__init__()
        
        # Better input projection with batch norm
        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.BatchNorm1d(d_model),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5)
        )
        
        # Learnable positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(1, 1, d_model) * 0.01)
        
        # Transformer with fewer layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
            activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Simpler classification head with batch norm
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.BatchNorm1d(d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2)
        )
        
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight, gain=0.5)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
    
    def forward(self, x):
        x = self.input_projection(x)
        
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
        
        x = x + self.pos_encoding
        x = self.transformer(x)
        x = x.squeeze(1)
        logits = self.classifier(x)
        return logits

class ImprovedTrainer:
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []
        self.train_accuracies = []
        self.val_aucs = []
    
    def train_epoch(self, dataloader, optimizer, criterion):
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            optimizer.zero_grad()
            outputs = self.model(X_batch)
            loss = criterion(outputs, y_batch)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()
            
            _, predicted = torch.max(outputs.data, 1)
            total += y_batch.size(0)
            correct += (predicted == y_batch).sum().item()
            total_loss += loss.item()
        
        return total_loss / len(dataloader), 100 * correct / total
    
    def validate(self, dataloader, criterion):
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        all_probs = []
        all_labels = []
        
        with torch.no_grad():
            for X_batch, y_batch in dataloader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                
                outputs = self.model(X_batch)
                loss = criterion(outputs, y_batch)
                
                probs = torch.softmax(outputs, dim=1)
                all_probs.extend(probs[:, 1].cpu().numpy())
                all_labels.extend(y_batch.cpu().numpy())
                
                _, predicted = torch.max(outputs.data, 1)
                total += y_batch.size(0)
                correct += (predicted == y_batch).sum().item()
                total_loss += loss.item()
        
        auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.5
        return total_loss / len(dataloader), 100 * correct / total, auc
    
    def train(self, train_loader, val_loader, num_epochs=150, lr=0.0005):
        print("\\n" + "="*70)
        print("[TRAIN] TRAINING IMPROVED CST-TRANSFORMER")
        print("="*70)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=20, T_mult=2, eta_min=lr*0.01
        )
        
        best_val_auc = 0
        patience_counter = 0
        patience = 25
        
        for epoch in range(num_epochs):
            train_loss, train_acc = self.train_epoch(train_loader, optimizer, criterion)
            val_loss, val_acc, val_auc = self.validate(val_loader, criterion)
            
            self.train_losses.append(train_loss)
            self.train_accuracies.append(train_acc)
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_acc)
            self.val_aucs.append(val_auc)
            
            scheduler.step()
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch [{epoch+1:3d}/{num_epochs}] - "
                      f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.1f}% | "
                      f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.1f}%, AUC: {val_auc:.4f}")
            
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                patience_counter = 0
                self.save_checkpoint('models/checkpoints/best_model_improved.pth')
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                print(f"\\n[*] Early stopping at epoch {epoch+1}")
                break
        
        print(f"\\n[OK] Training complete! Best validation AUC: {best_val_auc:.4f}")
        return best_val_auc
    
    def evaluate(self, test_loader):
        print("\\n" + "="*70)
        print("[EVAL] EVALUATING MODEL")
        print("="*70)
        
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch = X_batch.to(self.device)
                outputs = self.model(X_batch)
                probs = torch.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs.data, 1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(y_batch.numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())
        
        print("\\nClassification Report:")
        print(classification_report(all_labels, all_preds, 
                                   target_names=['Non-Hotspot', 'Hotspot']))
        
        cm = confusion_matrix(all_labels, all_preds)
        print("\\nConfusion Matrix:")
        print(cm)
        
        auc = roc_auc_score(all_labels, all_probs)
        print(f"\\nROC-AUC Score: {auc:.4f}")
        
        return {'predictions': all_preds, 'labels': all_labels, 
                'probabilities': all_probs, 'auc': auc}
    
    def save_checkpoint(self, filepath):
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies,
            'val_aucs': self.val_aucs
        }, filepath)
    
    def load_checkpoint(self, filepath):
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        self.val_accuracies = checkpoint.get('val_accuracies', [])
        self.val_aucs = checkpoint.get('val_aucs', [])
    
    def plot_training_history(self, save_path='outputs/visualizations/training_history_improved.png'):
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        axes[0].plot(self.train_losses, label='Train Loss', alpha=0.7)
        axes[0].plot(self.val_losses, label='Val Loss', alpha=0.7)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        axes[1].plot(self.train_accuracies, label='Train Acc', alpha=0.7)
        axes[1].plot(self.val_accuracies, label='Val Acc', alpha=0.7)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy (%)')
        axes[1].set_title('Training and Validation Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        axes[2].plot(self.val_aucs, label='Val AUC', color='green', alpha=0.7)
        axes[2].axhline(y=0.5, color='r', linestyle='--', label='Random', alpha=0.5)
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('AUC')
        axes[2].set_title('Validation AUC')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\\n[PLOT] Training history saved to: {save_path}")

def main():
    print("="*70)
    print("[*] IMPROVED AEGIS CST-TRANSFORMER TRAINING")
    print("="*70)
    
    print("\\n[*] Loading preprocessed data...")
    X_train = np.load('data/processed/X_train.npy')
    X_val = np.load('data/processed/X_val.npy')
    X_test = np.load('data/processed/X_test.npy')
    y_train = np.load('data/processed/y_train.npy')
    y_val = np.load('data/processed/y_val.npy')
    y_test = np.load('data/processed/y_test.npy')
    
    print(f"   Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    print(f"   Class distribution - Train: {np.bincount(y_train)}, Val: {np.bincount(y_val)}, Test: {np.bincount(y_test)}")
    
    train_dataset = ATMFraudDataset(X_train, y_train)
    val_dataset = ATMFraudDataset(X_val, y_val)
    test_dataset = ATMFraudDataset(X_test, y_test)
    
    batch_size = 16
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    
    input_dim = X_train.shape[1]
    model = ImprovedSpatioTemporalTransformer(
        input_dim=input_dim,
        d_model=64,
        nhead=4,
        num_layers=2,
        dropout=0.3
    )
    
    print(f"\\n[*] Model initialized with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"   [Device] {device}")
    
    trainer = ImprovedTrainer(model, device=device)
    best_val_auc = trainer.train(train_loader, val_loader, num_epochs=150, lr=0.0005)
    
    trainer.plot_training_history()
    
    trainer.load_checkpoint('models/checkpoints/best_model_improved.pth')
    results = trainer.evaluate(test_loader)
    
    final_path = 'models/saved_models/cst_transformer_improved.pth'
    trainer.save_checkpoint(final_path)
    print(f"\\n[*] Saved improved model to: {final_path}")
    
    metadata = {
        'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'best_val_auc': float(best_val_auc),
        'test_auc': float(results['auc']),
        'model_architecture': {
            'input_dim': input_dim,
            'd_model': 64,
            'nhead': 4,
            'num_layers': 2,
            'total_parameters': sum(p.numel() for p in model.parameters())
        }
    }
    
    with open('models/saved_models/training_metadata_improved.json', 'w') as f:
        json.dump(metadata, f, indent=4)
    
    print("\\n" + "="*70)
    print("[SUCCESS] IMPROVED TRAINING COMPLETE")
    print("="*70)
    print(f"\\n[RESULTS]:")
    print(f"   Best Validation AUC: {best_val_auc:.4f}")
    print(f"   Test AUC: {results['auc']:.4f}")
    
    if results['auc'] > 0.60:
        print("\\n[OK] Model is learning! AUC > 0.60")
    elif results['auc'] > 0.52:
        print("\\n[!] Model showing weak learning. Consider:")
        print("   - More training epochs")
        print("   - Better data generation")
    else:
        print("\\n[FAIL] Model not learning. Consider:")
        print("   - Regenerate dataset with stronger patterns")
        print("   - Use simpler model (Random Forest)")
        print("   - Check data quality")
    print()

if __name__ == "__main__":
    main()
'''
    
    output_path = Path('src/models/transformers/train_cst_transformer_improved.py')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        f.write(improved_script)
    
    print(f"\n[OK] Created improved training script: {output_path}")

def main():
    print("\n" + "="*70)
    print("[*] AEGIS MODEL TRAINING DIAGNOSTICS & FIX")
    print("="*70)
    
    # Run diagnosis
    results = diagnose_dataset()
    
    if results is None:
        print("\n[ERROR] Cannot proceed with diagnosis.")
        print("Please ensure dataset is generated and preprocessed first.")
        return
    
    # Create improved training script
    print("\n[*] Creating improved training script...")
    create_improved_training_script()
    
    print("\n" + "="*70)
    print("[NEXT STEPS]")
    print("="*70)
    print("\n1. Review the diagnosis above")
    print("\n2. Run improved training:")
    print("   python src/models/transformers/train_cst_transformer_improved.py")
    print("\n3. Expected results:")
    print("   - AUC > 0.60: Model is learning well")
    print("   - AUC 0.52-0.60: Weak learning, needs tuning")
    print("   - AUC < 0.52: Data quality issue or model too complex")
    print("\n4. If still poor, consider:")
    print("   - Simpler baseline (Random Forest, XGBoost)")
    print("   - Regenerate dataset with stronger synthetic patterns")
    print("   - More feature engineering\n")

if __name__ == "__main__":
    main()