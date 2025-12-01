"""
AEGIS Complete Pipeline Runner
Runs entire pipeline from setup to prediction in one command
Save as: AEGIS/run_complete_pipeline.py
Run: python run_complete_pipeline.py
"""

import subprocess
import sys
from pathlib import Path
import time

def print_header(text):
    """Print formatted header"""
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70 + "\n")

def run_command(script_path, description):
    """Run a Python script and handle errors"""
    print_header(description)
    
    try:
        result = subprocess.run(
            [sys.executable, script_path],
            capture_output=False,
            text=True,
            check=True
        )
        print(f"\n✅ {description} - COMPLETE")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ {description} - FAILED")
        print(f"Error: {e}")
        return False
    except FileNotFoundError:
        print(f"\n❌ File not found: {script_path}")
        return False

def check_prerequisites():
    """Check if required packages are installed"""
    print_header("CHECKING PREREQUISITES")
    
    required_packages = [
        'numpy', 'pandas', 'sklearn', 'torch'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package} installed")
        except ImportError:
            print(f"❌ {package} NOT installed")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("Installing missing packages...")
        try:
            subprocess.check_call([
                sys.executable, '-m', 'pip', 'install',
                'numpy', 'pandas', 'scikit-learn', 'torch', 'matplotlib'
            ])
            print("✅ All packages installed successfully")
            return True
        except:
            print("❌ Failed to install packages")
            print("Please run: pip install -r requirements.txt")
            return False
    
    print("\n✅ All prerequisites satisfied")
    return True

def main():
    """Run complete AEGIS pipeline"""
    start_time = time.time()
    
    print("""
    ╔═══════════════════════════════════════════════════════════════════╗
    ║                                                                   ║
    ║                  AEGIS COMPLETE PIPELINE RUNNER                   ║
    ║                                                                   ║
    ║     AI-Powered ATM Fraud Hotspot Prediction System                ║
    ║                                                                   ║
    ╚═══════════════════════════════════════════════════════════════════╝
    """)
    
    # Check prerequisites
    if not check_prerequisites():
        print("\n⚠️  Please fix prerequisites before continuing.")
        return
    
    # Define pipeline steps
    pipeline_steps = [
        ("src/data_generation/generate_dataset.py", "STEP 1: Generate Dataset"),
        ("src/data_generation/validate_dataset.py", "STEP 2: Validate Dataset"),
        ("src/preprocessing/preprocessor.py", "STEP 3: Preprocess Data"),
        ("src/models/transformers/train_cst_transformer.py", "STEP 4: Train Model"),
        ("src/prediction/predict_hotspots.py", "STEP 5: Run Predictions")
    ]
    
    # Execute pipeline
    completed_steps = 0
    failed_step = None
    
    for script_path, description in pipeline_steps:
        if not run_command(script_path, description):
            failed_step = description
            break
        completed_steps += 1
        time.sleep(1)  # Brief pause between steps
    
    # Final summary
    end_time = time.time()
    duration = end_time - start_time
    
    print("\n" + "="*70)
    print("  PIPELINE EXECUTION SUMMARY")
    print("="*70)
    
    print(f"\n📊 Steps Completed: {completed_steps}/{len(pipeline_steps)}")
    print(f"⏱️  Total Time: {duration:.2f} seconds ({duration/60:.1f} minutes)")
    
    if completed_steps == len(pipeline_steps):
        print("\n🎉 SUCCESS! AEGIS pipeline completed successfully!")
        print("\n📂 Generated Files:")
        print("   • data/raw/atm_fraud_dataset.csv")
        print("   • data/processed/*.npy")
        print("   • models/saved_models/cst_transformer_final.pth")
        print("   • outputs/visualizations/training_history.png")
        
        print("\n🚀 Next Steps:")
        print("   1. View training curves: outputs/visualizations/training_history.png")
        print("   2. Explore dataset: data/raw/atm_fraud_dataset.csv")
        print("   3. Check model metrics: models/saved_models/training_metadata.json")
        print("   4. Run custom predictions: python src/prediction/predict_hotspots.py")
        
    else:
        print(f"\n❌ FAILED at: {failed_step}")
        print("\n🔧 Troubleshooting:")
        print("   1. Check error messages above")
        print("   2. Ensure you're in the AEGIS folder")
        print("   3. Verify all dependencies: pip install -r requirements.txt")
        print("   4. See COMPLETE_PROJECT_GUIDE.md for detailed help")
    
    print("\n" + "="*70)
    print()

if __name__ == "__main__":
    # Make sure we're in the AEGIS directory
    if not Path("src").exists():
        print("❌ Error: Please run this script from the AEGIS directory")
        print("   Example: cd AEGIS && python run_complete_pipeline.py")
        sys.exit(1)
    
    main()