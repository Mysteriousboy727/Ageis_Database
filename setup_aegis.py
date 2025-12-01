"""
AEGIS Project Complete Setup
Creates folder structure and initializes project
Save as: setup_aegis.py
Run: python setup_aegis.py
"""

import os
from pathlib import Path

def create_aegis_structure():
    """Create complete AEGIS project folder structure"""
    
    structure = {
        'AEGIS': {
            'data': {
                'raw': {},
                'processed': {},
                'external': {},
                'hotspot_maps': {}
            },
            'src': {
                'data_generation': {},
                'preprocessing': {},
                'feature_engineering': {},
                'models': {
                    'transformers': {},
                    'federated': {},
                    'reinforcement': {}
                },
                'prediction': {},
                'alerting': {},
                'utils': {}
            },
            'models': {
                'checkpoints': {},
                'saved_models': {},
                'federated_updates': {}
            },
            'notebooks': {
                'exploratory': {},
                'training': {},
                'evaluation': {}
            },
            'outputs': {
                'predictions': {},
                'visualizations': {},
                'reports': {},
                'alerts': {}
            },
            'tests': {},
            'config': {},
            'logs': {},
            'docs': {}
        }
    }
    
    def create_dirs(base_path, struct):
        """Recursively create directory structure"""
        for name, sub_struct in struct.items():
            dir_path = Path(base_path) / name
            dir_path.mkdir(parents=True, exist_ok=True)
            
            # Create __init__.py for Python packages
            if 'src' in str(dir_path) or any(x in str(dir_path) for x in ['data_generation', 'preprocessing', 'models', 'utils']):
                init_file = dir_path / '__init__.py'
                if not init_file.exists():
                    init_file.write_text(f'"""{name} module for AEGIS"""\n')
            
            if sub_struct:
                create_dirs(dir_path, sub_struct)
    
    print("="*70)
    print("🚀 AEGIS PROJECT SETUP")
    print("="*70)
    print("\nCreating folder structure...\n")
    
    create_dirs('.', structure)
    
    # Create README
    readme_content = """# AEGIS - AI-Powered ATM Fraud Hotspot Prediction System

## Overview
Real-time prediction of ATM cash withdrawal fraud hotspots using spatio-temporal transformers and federated learning.

## Architecture
- **Data Ingestion**: NCRP complaints + Bank transaction telemetry via Kafka
- **AI Engine**: CST-Transformer for spatio-temporal pattern detection
- **Federated Learning**: PySyft for privacy-preserving multi-bank collaboration
- **Reinforcement Learning**: Ray RLlib for fraudster movement simulation
- **Alert System**: Real-time LEA notifications + NPCI digital cordons

## Quick Start
```bash
# 1. Setup project
python setup_aegis.py

# 2. Generate dataset
cd AEGIS
python src/data_generation/generate_dataset.py

# 3. Validate dataset
python src/data_generation/validate_dataset.py

# 4. Train model
python src/models/train_transformer.py
```

## Dataset Features
- 1,000 synthetic ATM fraud records
- 28+ features for spatio-temporal analysis
- Balanced hotspot/non-hotspot distribution
- India-specific geospatial data
- Time-series compatible timestamps

## Key Components
- **CST-Transformer**: Predicts hotspots from complaint + location + time
- **Federated Graphs**: Banks share intelligence without sharing data
- **Digital Cordon**: Automatic geo-fenced transaction freezes
- **90-Second Alert**: Complaint to interdiction in <90 seconds

## Tech Stack
- **Data**: Kafka, PostgreSQL, PostGIS
- **AI**: PyTorch, PySyft, Ray RLlib
- **Backend**: FastAPI, Temporal.io
- **Frontend**: React, MapLibre GL
- **Infra**: Kubernetes on MeghRaj (GI Cloud)

## Compliance
- DPDP Act 2023 compliant
- RBI guidelines adherent
- IT Act Section 69B compatible

## License
Government of India - Ministry of Home Affairs

## Contact
Indian Cybercrime Coordination Centre (I4C)
"""
    
    readme_path = Path('AEGIS') / 'README.md'
    readme_path.write_text(readme_content)
    
    # Create requirements.txt
    requirements = """# AEGIS Project Dependencies

# Core Data Science
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0

# Deep Learning
torch>=1.10.0
torchvision>=0.11.0
transformers>=4.15.0

# Geospatial
geopandas>=0.10.0
geopy>=2.2.0
shapely>=1.8.0
folium>=0.12.0

# Federated Learning
syft>=0.6.0

# Reinforcement Learning
ray[rllib]>=2.0.0
gym>=0.21.0

# Data Streaming
kafka-python>=2.0.2

# Database
psycopg2-binary>=2.9.0
sqlalchemy>=1.4.0

# API & Backend
fastapi>=0.70.0
uvicorn>=0.15.0
pydantic>=1.9.0

# Visualization
matplotlib>=3.5.0
seaborn>=0.11.0
plotly>=5.5.0

# Time Series
statsmodels>=0.13.0

# Utilities
python-dotenv>=0.19.0
pyyaml>=6.0
tqdm>=4.62.0
joblib>=1.1.0

# Testing
pytest>=7.0.0
pytest-cov>=3.0.0

# Security
cryptography>=36.0.0
"""
    
    req_path = Path('AEGIS') / 'requirements.txt'
    req_path.write_text(requirements)
    
    # Create .gitignore
    gitignore = """# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/
*.egg-info/
dist/
build/

# Data
*.csv
*.json
*.pkl
*.h5
*.parquet

# Models
*.pth
*.pt
*.ckpt
*.pb

# Logs
logs/
*.log

# IDE
.vscode/
.idea/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db

# Jupyter
.ipynb_checkpoints/

# Environment
.env
"""
    
    gitignore_path = Path('AEGIS') / '.gitignore'
    gitignore_path.write_text(gitignore)
    
    print("✅ Folder structure created successfully!")
    print(f"\n📂 Project root: {Path('AEGIS').absolute()}")
    print("\n📋 Created files:")
    print("   - README.md")
    print("   - requirements.txt")
    print("   - .gitignore")
    print("\n" + "="*70)
    print("✅ SETUP COMPLETE!")
    print("="*70)
    print("\nNext steps:")
    print("1. cd AEGIS")
    print("2. pip install -r requirements.txt")
    print("3. python src/data_generation/generate_dataset.py")
    print("\n")

if __name__ == "__main__":
    create_aegis_structure()