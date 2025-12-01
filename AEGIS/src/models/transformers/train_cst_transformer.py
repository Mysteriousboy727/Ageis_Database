"""
AEGIS CST-Transformer (Crime Spatio-Temporal Transformer)
Train transformer model for hotspot prediction
Save as: AEGIS/src/models/transformers/train_cst_transformer.py
Run from AEGIS folder: python src/models/transformers/train_cst_transformer.py
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import json
from datetime import datetime
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

class ATMFraudDataset(Dataset):
    """PyTorch Dataset for ATM fraud data"""
    
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class SpatioTemporalTransformer(nn.Module):
    """Crime Spatio-Temporal Transformer for hotspot prediction"""
    
    def __init__(self, input_dim, d_model=128, nhead=8, num_layers=4, dropout=0.1):
        super().__init__()
        
        # Input embedding
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # Positional encoding (learned)
        self.pos_encoding = nn.Parameter(torch.randn(1, 1, d_model))
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, d_model // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 4, 2)  # Binary classification
        )
        
    def forward(self, x):
        # Project input to d_model dimension
        x = self.input_projection(x)
        
        # Add batch and sequence dimensions
        if len(x.shape) == 2:
            x = x.unsqueeze(1)  # (batch, 1, d_model)
        
        # Add positional encoding
        x = x + self.pos_encoding
        
        # Transformer encoding
        x = self.transformer(x)
        
        # Take the output from the first (and only) position
        x = x.squeeze(1)
        
        # Classification
        logits = self.classifier(x)
        return logits

class CSTTrainer:
    """Trainer for CST-Transformer"""
    
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []
        
    def train_epoch(self, dataloader, optimizer, criterion):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = self.model(X_batch)
            loss = criterion(outputs, y_batch)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Calculate accuracy
            _, predicted = torch.max(outputs.data, 1)
            total += y_batch.size(0)
            correct += (predicted == y_batch).sum().item()
            total_loss += loss.item()
        
        avg_loss = total_loss / len(dataloader)
        accuracy = 100 * correct / total
        
        return avg_loss, accuracy
    
    def validate(self, dataloader, criterion):
        """Validate model"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for X_batch, y_batch in dataloader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                
                outputs = self.model(X_batch)
                loss = criterion(outputs, y_batch)
                
                _, predicted = torch.max(outputs.data, 1)
                total += y_batch.size(0)
                correct += (predicted == y_batch).sum().item()
                total_loss += loss.item()
        
        avg_loss = total_loss / len(dataloader)
        accuracy = 100 * correct / total
        
        return avg_loss, accuracy
    
    def train(self, train_loader, val_loader, num_epochs=50, lr=0.001):
        """Full training loop"""
        print("\n" + "="*70)
        print("[TRAIN] TRAINING CST-TRANSFORMER")
        print("="*70)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5)
        
        best_val_acc = 0
        patience_counter = 0
        patience = 10
        
        for epoch in range(num_epochs):
            # Train
            train_loss, train_acc = self.train_epoch(train_loader, optimizer, criterion)
            self.train_losses.append(train_loss)
            
            # Validate
            val_loss, val_acc = self.validate(val_loader, criterion)
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_acc)
            
            # Learning rate scheduling
            scheduler.step(val_loss)
            
            # Print progress
            if (epoch + 1) % 5 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}] - "
                      f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
                      f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                self.save_checkpoint('models/checkpoints/best_model.pth')
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= patience:
                print(f"\n Early stopping at epoch {epoch+1}")
                break
        
        print(f"\n Training complete! Best validation accuracy: {best_val_acc:.2f}%")
        return best_val_acc
    
    def evaluate(self, test_loader):
        """Evaluate on test set"""
        print("\n" + "="*70)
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
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(all_labels, all_preds, 
                                   target_names=['Non-Hotspot', 'Hotspot']))
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_preds)
        print("\nConfusion Matrix:")
        print(cm)
        
        # ROC-AUC
        auc = roc_auc_score(all_labels, all_probs)
        print(f"\nROC-AUC Score: {auc:.4f}")
        
        return {
            'predictions': all_preds,
            'labels': all_labels,
            'probabilities': all_probs,
            'auc': auc
        }
    
    def save_checkpoint(self, filepath):
        """Save model checkpoint"""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies
        }, filepath)
    
    def load_checkpoint(self, filepath):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        self.val_accuracies = checkpoint.get('val_accuracies', [])
    
    def plot_training_history(self, save_path='outputs/visualizations/training_history.png'):
        """Plot training curves"""
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Loss plot
        axes[0].plot(self.train_losses, label='Train Loss')
        axes[0].plot(self.val_losses, label='Val Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        # Accuracy plot
        axes[1].plot(self.val_accuracies, label='Val Accuracy', color='green')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy (%)')
        axes[1].set_title('Validation Accuracy')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n[PLOT] Training history saved to: {save_path}")

def main():
    """Main training pipeline"""
    print("="*70)
    print("[*] AEGIS CST-TRANSFORMER TRAINING PIPELINE")
    print("="*70)
    
    # Load preprocessed data
    print("\n[*] Loading preprocessed data...")
    X_train = np.load('data/processed/X_train.npy')
    X_val = np.load('data/processed/X_val.npy')
    X_test = np.load('data/processed/X_test.npy')
    y_train = np.load('data/processed/y_train.npy')
    y_val = np.load('data/processed/y_val.npy')
    y_test = np.load('data/processed/y_test.npy')
    
    print(f"   Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    
    # Create datasets
    train_dataset = ATMFraudDataset(X_train, y_train)
    val_dataset = ATMFraudDataset(X_val, y_val)
    test_dataset = ATMFraudDataset(X_test, y_test)
    
    # Create dataloaders
    batch_size = 32
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    
    # Initialize model
    input_dim = X_train.shape[1]
    model = SpatioTemporalTransformer(
        input_dim=input_dim,
        d_model=128,
        nhead=8,
        num_layers=4,
        dropout=0.1
    )
    
    print(f"\n[*] Model initialized with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Train
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"   [Device] {device}")
    
    trainer = CSTTrainer(model, device=device)
    best_val_acc = trainer.train(train_loader, val_loader, num_epochs=50, lr=0.001)
    
    # Plot training history
    trainer.plot_training_history()
    
    # Load best model and evaluate
    trainer.load_checkpoint('models/checkpoints/best_model.pth')
    results = trainer.evaluate(test_loader)
    
    # Save final model
    print("\n[*] Saving final model...")
    final_model_path = 'models/saved_models/cst_transformer_final.pth'
    trainer.save_checkpoint(final_model_path)
    print(f"   Saved to: {final_model_path}")
    
    # Save training metadata
    metadata = {
        'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'best_val_accuracy': float(best_val_acc),
        'test_auc': float(results['auc']),
        'model_architecture': {
            'input_dim': input_dim,
            'd_model': 128,
            'nhead': 8,
            'num_layers': 4,
            'total_parameters': sum(p.numel() for p in model.parameters())
        },
        'training_config': {
            'batch_size': batch_size,
            'num_epochs': 50,
            'learning_rate': 0.001,
            'device': device
        }
    }
    
    metadata_path = Path('models/saved_models/training_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=4)
    
    print(f"   [*] Metadata saved to: {metadata_path}")
    
    print("\n" + "="*70)
    print("[SUCCESS] TRAINING PIPELINE COMPLETE")
    print("="*70)
    print(f"\n[RESULTS] Summary:")
    print(f"   Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"   Test ROC-AUC: {results['auc']:.4f}")
    print("\nNext steps:")
    print("1. Run prediction pipeline: python src/prediction/predict_hotspots.py")
    print("2. Visualize results: python src/utils/visualize_predictions.py\n")

if __name__ == "__main__":
    main()