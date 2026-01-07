"""
AutoForge ML - Initialization & Verification Script
===================================================

This script helps you verify your installation and get started quickly.
Run this after installing dependencies to ensure everything is set up correctly.

Usage:
    python init.py
"""

import sys
import subprocess
from pathlib import Path


def print_header(text):
    """Print formatted header."""
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70)


def print_status(message, status="info"):
    """Print status message with emoji."""
    emojis = {
        "success": "✅",
        "error": "❌",
        "warning": "⚠️",
        "info": "ℹ️",
        "progress": "⏳"
    }
    emoji = emojis.get(status, "•")
    print(f"{emoji} {message}")


def check_python_version():
    """Check if Python version is 3.8 or higher."""
    print_header("Checking Python Version")
    
    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"
    
    if version.major >= 3 and version.minor >= 8:
        print_status(f"Python {version_str} - Compatible!", "success")
        return True
    else:
        print_status(f"Python {version_str} - Need 3.8+", "error")
        return False


def check_dependencies():
    """Check if all required packages are installed."""
    print_header("Checking Dependencies")
    
    required_packages = [
        "numpy",
        "pandas",
        "scikit-learn",
        "xgboost",
        "mlflow",
        "dvc",
        "streamlit",
        "matplotlib",
        "seaborn",
        "plotly",
        "click",
        "pyyaml"
    ]
    
    missing = []
    
    for package in required_packages:
        try:
            __import__(package.replace("-", "_"))
            print_status(f"{package} installed", "success")
        except ImportError:
            print_status(f"{package} missing", "error")
            missing.append(package)
    
    if missing:
        print(f"\n{len(missing)} packages missing.")
        print("Install with: pip install -r requirements.txt")
        return False
    else:
        print_status("All dependencies installed!", "success")
        return True


def check_directories():
    """Check if required directories exist."""
    print_header("Checking Directory Structure")
    
    required_dirs = [
        "src",
        "data",
        "models",
        "notebooks"
    ]
    
    all_exist = True
    
    for dir_name in required_dirs:
        dir_path = Path(dir_name)
        if dir_path.exists():
            print_status(f"{dir_name}/ exists", "success")
        else:
            print_status(f"{dir_name}/ missing", "error")
            all_exist = False
    
    return all_exist


def check_files():
    """Check if required files exist."""
    print_header("Checking Required Files")
    
    required_files = [
        "src/data_loader.py",
        "src/model_factory.py",
        "src/trainer.py",
        "src/evaluator.py",
        "src/registry.py",
        "train.py",
        "app.py",
        "config.yaml",
        "requirements.txt"
    ]
    
    all_exist = True
    
    for file_name in required_files:
        file_path = Path(file_name)
        if file_path.exists():
            print_status(f"{file_name} exists", "success")
        else:
            print_status(f"{file_name} missing", "error")
            all_exist = False
    
    return all_exist


def test_imports():
    """Test importing project modules."""
    print_header("Testing Module Imports")
    
    modules = [
        ("src.data_loader", "DataLoader"),
        ("src.model_factory", "ModelFactory"),
        ("src.trainer", "MLflowTrainer"),
        ("src.evaluator", "ModelEvaluator"),
        ("src.registry", "ModelRegistry")
    ]
    
    all_imported = True
    
    for module_name, class_name in modules:
        try:
            module = __import__(module_name, fromlist=[class_name])
            getattr(module, class_name)
            print_status(f"{module_name}.{class_name} imported", "success")
        except Exception as e:
            print_status(f"{module_name}.{class_name} failed: {str(e)}", "error")
            all_imported = False
    
    return all_imported


def show_next_steps():
    """Show next steps to the user."""
    print_header("🎉 Setup Complete!")
    
    print("""
Next Steps:
-----------

1. Generate Sample Data:
   python generate_sample_data.py

2. Train Your First Models (choose one):
   
   Option A - CLI:
   python train.py --data data/loan_approval.csv
   
   Option B - Streamlit Dashboard:
   streamlit run app.py

3. View Experiment Results:
   mlflow ui
   # Then visit: http://localhost:5000

4. Explore the Documentation:
   - README.md - Complete project overview
   - SETUP.md - Detailed setup guide
   - QUICK_REFERENCE.md - Quick command reference
   - DVC_GUIDE.md - Data versioning guide

5. (Optional) Initialize DVC for data versioning:
   dvc init
   dvc add data/your_dataset.csv
   git add data/your_dataset.csv.dvc .gitignore
   git commit -m "Add dataset version 1"

Happy ML Engineering! 🚀
""")


def main():
    """Main initialization check."""
    print("""
    
    ╔═══════════════════════════════════════════════════════════════╗
    ║                                                                ║
    ║              🚀 AutoForge ML - Setup Verification 🚀           ║
    ║                                                                ║
    ║          Production-Grade AutoML Pipeline Initialization      ║
    ║                                                                ║
    ╚═══════════════════════════════════════════════════════════════╝
    
    """)
    
    checks = [
        ("Python Version", check_python_version),
        ("Dependencies", check_dependencies),
        ("Directories", check_directories),
        ("Files", check_files),
        ("Module Imports", test_imports)
    ]
    
    results = []
    
    for check_name, check_func in checks:
        result = check_func()
        results.append((check_name, result))
    
    # Summary
    print_header("Verification Summary")
    
    all_passed = all(result for _, result in results)
    
    for check_name, result in results:
        status = "success" if result else "error"
        print_status(f"{check_name}: {'PASSED' if result else 'FAILED'}", status)
    
    if all_passed:
        print_status("All checks passed!", "success")
        show_next_steps()
    else:
        print_status("Some checks failed. Please fix the issues above.", "error")
        print("\nCommon Solutions:")
        print("1. Make sure you're in the correct directory")
        print("2. Activate virtual environment: venv\\Scripts\\activate")
        print("3. Install dependencies: pip install -r requirements.txt")
        sys.exit(1)


if __name__ == "__main__":
    main()
