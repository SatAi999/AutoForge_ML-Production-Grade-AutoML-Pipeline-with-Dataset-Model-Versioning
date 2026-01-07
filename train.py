"""
AutoForge ML - Training Pipeline CLI
====================================
Command-line interface for automated model training.

Usage:
    python train.py --data data/dataset.csv --target target_column
    python train.py --data data/dataset.csv  # Auto-detect target
    python train.py --config config.yaml --data data/dataset.csv

Author: MLOps Engineer
"""

import os
import sys
import yaml
import click
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import DataLoader
from src.model_factory import ModelFactory, ModelConfig
from src.trainer import MLflowTrainer
from src.evaluator import ModelEvaluator
from src.registry import ModelRegistry


@click.command()
@click.option(
    '--data',
    type=click.Path(exists=True),
    required=True,
    help='Path to CSV dataset file'
)
@click.option(
    '--target',
    type=str,
    default=None,
    help='Target column name (auto-detected if not specified)'
)
@click.option(
    '--config',
    type=click.Path(exists=True),
    default='config.yaml',
    help='Path to configuration YAML file'
)
@click.option(
    '--experiment',
    type=str,
    default=None,
    help='MLflow experiment name (overrides config)'
)
@click.option(
    '--register-best/--no-register',
    default=True,
    help='Register best model to MLflow Model Registry'
)
@click.option(
    '--test-size',
    type=float,
    default=0.2,
    help='Test set size (default: 0.2)'
)
@click.option(
    '--random-seed',
    type=int,
    default=42,
    help='Random seed for reproducibility (default: 42)'
)
def train(
    data: str,
    target: str,
    config: str,
    experiment: str,
    register_best: bool,
    test_size: float,
    random_seed: int
):
    """
    Train multiple ML models automatically with full experiment tracking.
    
    This pipeline:
    1. Loads and versions the dataset (DVC hash)
    2. Trains multiple models (LogisticRegression, RandomForest, GradientBoosting, XGBoost, SVM)
    3. Tracks all experiments in MLflow
    4. Compares model performance
    5. Registers best model to Model Registry
    """
    
    print("\n" + "="*80)
    print("🚀 AUTOFORGE ML - AUTOMATED MACHINE LEARNING PIPELINE")
    print("="*80)
    
    # Load configuration
    cfg = load_config(config)
    
    # Override config with CLI arguments
    if experiment:
        cfg['mlflow']['experiment_name'] = experiment
    
    # Step 1: Load Data
    print("\n📊 STEP 1: DATA LOADING & PREPROCESSING")
    print("-" * 80)
    
    data_loader = DataLoader(random_seed=random_seed)
    X_train, X_test, y_train, y_test, feature_names = data_loader.load_data(
        filepath=data,
        target_column=target,
        test_size=test_size
    )
    
    # Create preprocessor
    preprocessor = data_loader.create_preprocessor(X_train)
    
    # Get dataset metadata
    dataset_metadata = data_loader.get_metadata()
    dataset_hash = dataset_metadata['dataset_hash']
    
    print(f"\n✅ Dataset hash: {dataset_hash}")
    print(f"   (This links MLflow experiments to exact dataset versions)")
    
    # Step 2: Initialize MLflow Trainer
    print("\n🔬 STEP 2: INITIALIZING MLFLOW EXPERIMENT TRACKING")
    print("-" * 80)
    
    trainer = MLflowTrainer(
        experiment_name=cfg['mlflow']['experiment_name'],
        tracking_uri=cfg['mlflow']['tracking_uri']
    )
    
    # Step 3: Train Models
    print("\n🤖 STEP 3: AUTOMATED MODEL TRAINING")
    print("-" * 80)
    
    # Load model configuration
    model_config = ModelConfig(cfg.get('training', {}))
    
    # Train all models
    results = trainer.train_all_models(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        preprocessor=preprocessor,
        dataset_hash=dataset_hash,
        feature_names=feature_names,
        model_config=model_config
    )
    
    # Step 4: Display Leaderboard
    print("\n📊 STEP 4: MODEL COMPARISON")
    print("-" * 80)
    
    trainer.print_leaderboard()
    
    # Step 5: Register Best Model
    if register_best:
        print("\n📦 STEP 5: MODEL REGISTRY")
        print("-" * 80)
        
        best_model_info = trainer.get_best_model_info()
        
        if best_model_info:
            registry = ModelRegistry(
                tracking_uri=cfg['mlflow']['tracking_uri'],
                registry_name=cfg['mlflow']['model_registry_name']
            )
            
            # Get best model metrics
            best_result = next(
                r for r in results if r['model_name'] == best_model_info['model_name']
            )
            
            # Register and promote to Production
            registry.promote_best_model(
                run_id=best_model_info['run_id'],
                model_name=best_model_info['model_name'],
                dataset_hash=dataset_hash,
                algorithm=best_model_info['model_name'],
                metrics=best_result['metrics'],
                author=cfg['metadata']['author']
            )
    
    # Final Summary
    print("\n" + "="*80)
    print("✅ PIPELINE COMPLETED SUCCESSFULLY")
    print("="*80)
    print("\n📌 Next Steps:")
    print("   1. View experiments: mlflow ui")
    print("   2. Access tracking server: http://localhost:5000")
    print("   3. Launch dashboard: streamlit run app.py")
    print("   4. DVC tracking: dvc add data/dataset.csv")
    print("\n" + "="*80)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        print(f"✅ Loaded configuration from: {config_path}")
        return config
    except Exception as e:
        print(f"⚠️  Could not load config: {str(e)}")
        print(f"   Using default configuration")
        
        # Default configuration
        return {
            'mlflow': {
                'experiment_name': 'AutoForge_ML_Experiments',
                'tracking_uri': 'mlruns',
                'model_registry_name': 'AutoForge_Best_Model'
            },
            'metadata': {
                'author': 'MLOps Engineer'
            }
        }


if __name__ == '__main__':
    train()
