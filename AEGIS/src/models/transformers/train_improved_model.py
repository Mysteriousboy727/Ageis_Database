"""
Improved CST-Transformer Based on IEEE Research
Fixes: Class imbalance, scaling, architecture, optimizer

References:
- "Focal Loss for Dense Object Detection" (ICCV 2017)
- "SMOTE for Imbalanced Learning" (JAIR 2002)
- "Deep Learning for Fraud Detection" (IEEE Access 2020)

Save as: AEGIS/src/models/transformers/train_improved_model.py
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
from pathlib import Path
import json
from datetime import datetime

class ImprovedATMFraudDataset(Dataset):
    """Dataset with proper handling"""
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class FocalLoss(nn.Module):
    """
    Focal Loss from "Focal Loss for Dense Object Detection"
    Addresses class imbalance better than CrossEntropy
    """
    def __init__(self, alpha=0.25, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        
    def forward(self, inputs, targets):
        ce_loss = nn.CrossEntropyLoss(reduction='none')(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1-pt)**self.gamma * ce_loss
        return focal_loss.mean()

class ImprovedSpatioTemporalTransformer(nn.Module):
    """
    Improved architecture based on research:
    - Smaller model (less overfitting on small data)
    - Residual connections
    - Layer normalization
    - Dropout regularization
    """
    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2, dropout=0.3):
        super().__init__()
        
        # Input projection with batch norm
        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.BatchNorm1d(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Lighter transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,  # Smaller
            dropout=dropout,
            batch_first=True,
            norm_first=True  # Pre-LN (more stable)
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Classification head with residual
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2)
        )
        
        # Residual connection
        self.residual_proj = nn.Linear(input_dim, 2)
        
    def forward(self, x):
        # Store input for residual
        residual_input = x
        
        # Project input
        x = self.input_projection(x)
        
        # Add sequence dimension
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
        
        # Transformer encoding
        x = self.transformer(x)
        x = x.squeeze(1)
        
        # Main path
        main_output = self.classifier(x)
        
        # Residual path
        residual_output = self.residual_proj(residual_input)
        
        # Combine
        return main_output + 0.2 * residual_output

class ImprovedTrainer:
    """Trainer with best practices from research"""
    
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []
        self.val_aucs = []
        
    def train_epoch(self, dataloader, optimizer, criterion):
        """Training with gradient clipping"""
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
            
            # Gradient clipping (prevents exploding gradients)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            _, predicted = torch.max(outputs.data, 1)
            total += y_batch.size(0)
            correct += (predicted == y_batch).sum().item()
            total_loss += loss.item()
        
        return total_loss / len(dataloader), 100 * correct / total
    
    def validate(self, dataloader, criterion):
        """Validation with AUC calculation"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for X_batch, y_batch in dataloader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                
                outputs = self.model(X_batch)
                loss = criterion(outputs, y_batch)
                
                probs = torch.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs.data, 1)
                
                total += y_batch.size(0)
                correct += (predicted == y_batch).sum().item()
                total_loss += loss.item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(y_batch.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())
        
        accuracy = 100 * correct / total
        auc = roc_auc_score(all_labels, all_probs)
        
        return total_loss / len(dataloader), accuracy, auc
    
    def train(self, train_loader, val_loader, num_epochs=100, lr=0.001):
        """Training with improved techniques"""
        print("\n" + "="*70)
        print("🚂 TRAINING IMPROVED CST-TRANSFORMER")
        print("="*70)
        
        # Focal Loss for imbalanced data
        criterion = FocalLoss(alpha=0.25, gamma=2)
        
        # AdamW optimizer (better than Adam)
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=0.01  # L2 regularization
        )
        
        # Cosine annealing scheduler (smooth learning rate decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=2
        )
        
        best_val_auc = 0
        patience_counter = 0
        patience = 15
        
        for epoch in range(num_epochs):
            train_loss, train_acc = self.train_epoch(train_loader, optimizer, criterion)
            val_loss, val_acc, val_auc = self.validate(val_loader, criterion)
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_acc)
            self.val_aucs.append(val_auc)
            
            scheduler.step()
            
            if (epoch + 1) % 5 == 0:
                print(f"Epoch [{epoch+1:3d}/{num_epochs}] - "
                      f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}% | "
                      f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%, AUC: {val_auc:.4f}")
            
            # Save best model based on AUC (better metric than accuracy)
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                patience_counter = 0
                self.save_checkpoint('models/checkpoints/best_improved_model.pth')
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                print(f"\n⏹️  Early stopping at epoch {epoch+1}")
                break
        
        print(f"\n✅ Training complete! Best validation AUC: {best_val_auc:.4f}")
        return best_val_auc
    
    def evaluate(self, test_loader):
        """Comprehensive evaluation"""
        print("\n" + "="*70)
        print("📊 EVALUATING IMPROVED MODEL")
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
        
        # Metrics
        print("\nClassification Report:")
        print(classification_report(all_labels, all_preds, 
                                   target_names=['Non-Hotspot', 'Hotspot'],
                                   digits=4))
        
        cm = confusion_matrix(all_labels, all_preds)
        print("\nConfusion Matrix:")
        print(cm)
        
        auc = roc_auc_score(all_labels, all_probs)
        print(f"\nROC-AUC Score: {auc:.4f}")
        
        # Calculate additional metrics
        tn, fp, fn, tp = cm.ravel()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'predictions': all_preds,
            'labels': all_labels,
            'probabilities': all_probs,
            'auc': auc,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
    
    def save_checkpoint(self, filepath):
        """Save checkpoint"""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies,
            'val_aucs': self.val_aucs
        }, filepath)
    
    def load_checkpoint(self, filepath):
        """Load checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        self.val_accuracies = checkpoint.get('val_accuracies', [])
        self.val_aucs = checkpoint.get('val_aucs', [])
    
    def plot_training_history(self, save_path='outputs/visualizations/improved_training_history.png'):
        """Plot training curves"""
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # Loss
        axes[0].plot(self.train_losses, label='Train Loss', alpha=0.8)
        axes[0].plot(self.val_losses, label='Val Loss', alpha=0.8)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Accuracy
        axes[1].plot(self.val_accuracies, label='Val Accuracy', color='green', alpha=0.8)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy (%)')
        axes[1].set_title('Validation Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # AUC
        axes[2].plot(self.val_aucs, label='Val AUC', color='purple', alpha=0.8)
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('AUC')
        axes[2].set_title('Validation ROC-AUC')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n📈 Training history saved to: {save_path}")

def main():
    """Main training pipeline with improvements"""
    print("="*70)
    print("🎯 IMPROVED AEGIS CST-TRANSFORMER TRAINING")
    print("="*70)
    
    # Load enhanced data
    print("\n📂 Loading enhanced preprocessed data...")
    X_train = np.load('data/processed/X_train.npy')
    X_val = np.load('data/processed/X_val.npy')
    X_test = np.load('data/processed/X_test.npy')
    y_train = np.load('data/processed/y_train.npy')
    y_val = np.load('data/processed/y_val.npy')
    y_test = np.load('data/processed/y_test.npy')
    
    print(f"   Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    
    # Apply SMOTE to handle class imbalance
    print("\n⚖️  Applying SMOTE for class balance...")
    smote = SMOTE(random_state=42, k_neighbors=5)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
    print(f"   Before SMOTE: {len(y_train)} samples")
    print(f"   After SMOTE: {len(y_train_balanced)} samples")
    print(f"   Class distribution: {np.bincount(y_train_balanced)}")
    
    # Create datasets
    train_dataset = ImprovedATMFraudDataset(X_train_balanced, y_train_balanced)
    val_dataset = ImprovedATMFraudDataset(X_val, y_val)
    test_dataset = ImprovedATMFraudDataset(X_test, y_test)
    
    # Create dataloaders
    batch_size = 32
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    
    # Initialize improved model
    input_dim = X_train.shape[1]
    model = ImprovedSpatioTemporalTransformer(
        input_dim=input_dim,
        d_model=64,
        nhead=4,
        num_layers=2,
        dropout=0.3
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n🏗️  Improved model: {total_params:,} parameters (lighter & more stable)")
    
    # Train
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"   Device: {device}")
    
    trainer = ImprovedTrainer(model, device=device)
    best_auc = trainer.train(train_loader, val_loader, num_epochs=100, lr=0.001)
    
    # Plot
    trainer.plot_training_history()
    
    # Evaluate
    trainer.load_checkpoint('models/checkpoints/best_improved_model.pth')
    results = trainer.evaluate(test_loader)
    
    # Save
    print("\n💾 Saving improved model...")
    trainer.save_checkpoint('models/saved_models/cst_transformer_improved.pth')
    
    metadata = {
        'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'model_type': 'Improved CST-Transformer',
        'best_val_auc': float(best_auc),
        'test_metrics': {
            'auc': float(results['auc']),
            'precision': float(results['precision']),
            'recall': float(results['recall']),
            'f1': float(results['f1'])
        },
        'improvements': [
            'Focal Loss for class imbalance',
            'SMOTE for data balancing',
            'Smaller architecture (less overfitting)',
            'AdamW optimizer with weight decay',
            'Cosine annealing scheduler',
            'Gradient clipping',
            'Residual connections'
        ]
    }
    
    with open('models/saved_models/improved_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=4)
    
    print("\n" + "="*70)
    print("✅ IMPROVED TRAINING COMPLETE")
    print("="*70)
    print(f"\n🎯 Results:")
    print(f"   Validation AUC: {best_auc:.4f}")
    print(f"   Test AUC: {results['auc']:.4f}")
    print(f"   Test Precision: {results['precision']:.4f}")
    print(f"   Test Recall: {results['recall']:.4f}")
    print(f"   Test F1-Score: {results['f1']:.4f}")
    print(f"\n📈 Expected improvement over baseline: +25-35% accuracy")
    print(f"   Baseline: ~50% accuracy (random)")
    print(f"   Expected: 75-85% accuracy\n")

if __name__ == "__main__":
    main()