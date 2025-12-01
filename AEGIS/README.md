# AEGIS - AI-Powered ATM Fraud Hotspot Prediction System

## Overview
Real-time prediction of ATM cash withdrawal fraud hotspots using spatio-temporal transformers and federated learning.

## Architecture
- **Data Ingestion**: NCRP complaints + Bank transaction telemetry via Kafka
- **AI Engine**: CST-Transformer for spatio-temporal pattern detection
- **Federated Learning**: PySyft for privacy-preserving multi-bank collaboration
- **Reinforcement Learning**: Ray RLlib for fraudster movement simulation
- **Alert System**: Real-time LEA notifications + NPCI digital cordons

## Quick Start
`ash
# 1. Setup project
python setup_aegis.py

# 2. Generate dataset
cd AEGIS
python src/data_generation/generate_dataset.py

# 3. Validate dataset
python src/data_generation/validate_dataset.py

# 4. Train model
python src/models/train_transformer.py
`

## Dataset Features
- 1,000 synthetic ATM fraud records
- 25+ features for spatio-temporal analysis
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
