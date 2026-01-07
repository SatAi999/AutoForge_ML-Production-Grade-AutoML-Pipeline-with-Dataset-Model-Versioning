"""
Trainer Module
==============
Orchestrates model training with MLflow experiment tracking.

Key Features:
- Train multiple models automatically
- Log all experiments to MLflow
- Track hyperparameters, metrics, and artifacts
- Link experiments to dataset versions (DVC hash)
- Generate reproducible runs

Author: MLOps Engineer
"""

import os
import time
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple
from datetime import datetime
from sklearn.pipeline import Pipeline

from src.data_loader import DataLoader
from src.model_factory import ModelFactory, ModelConfig
from src.evaluator import ModelEvaluator


class MLflowTrainer:
    """
    Production-grade trainer with MLflow integration.
    
    Responsibilities:
    - Orchestrate model training loop
    - Log experiments to MLflow
    - Track dataset versions via DVC hash
    - Save models and artifacts
    - Generate leaderboard
    """
    
    def __init__(
        self,
        experiment_name: str = "AutoForge_ML_Experiments",
        tracking_uri: str = "mlruns"
    ):
        """
        Initialize MLflow trainer.
        
        Args:
            experiment_name: Name of MLflow experiment
            tracking_uri: MLflow tracking server URI
        """
        self.experiment_name = experiment_name
        self.tracking_uri = tracking_uri
        
        # Set MLflow tracking URI
        mlflow.set_tracking_uri(tracking_uri)
        
        # Create or get experiment
        try:
            self.experiment_id = mlflow.create_experiment(experiment_name)
            print(f"✅ Created MLflow experiment: '{experiment_name}'")
        except:
            experiment = mlflow.get_experiment_by_name(experiment_name)
            self.experiment_id = experiment.experiment_id
            print(f"✅ Using existing MLflow experiment: '{experiment_name}'")
        
        mlflow.set_experiment(experiment_name)
        
        # Results storage
        self.results = []
        self.best_model = None
        self.best_model_name = None
        self.best_score = -np.inf
    
    def train_model(
        self,
        model_name: str,
        model_pipeline: Pipeline,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
        dataset_hash: str,
        feature_names: List[str]
    ) -> Dict[str, Any]:
        """
        Train a single model and log to MLflow.
        
        Args:
            model_name: Name of the model
            model_pipeline: sklearn Pipeline
            X_train, X_test: Feature data
            y_train, y_test: Target data
            dataset_hash: SHA256 hash of dataset (from DVC)
            feature_names: List of feature names
            
        Returns:
            Dictionary containing metrics and run info
        """
        # Generate unique run name
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"{model_name}_{timestamp}"
        
        print(f"\n{'='*60}")
        print(f"🚀 Training: {model_name}")
        print(f"{'='*60}")
        
        # Start MLflow run
        with mlflow.start_run(run_name=run_name) as run:
            try:
                # Training start time
                start_time = time.time()
                
                # Train model
                print("⏳ Fitting model...")
                model_pipeline.fit(X_train, y_train)
                training_time = time.time() - start_time
            except Exception as e:
                print(f"❌ Error training {model_name}: {str(e)}")
                return None
            
            # Make predictions
            y_pred_train = model_pipeline.predict(X_train)
            y_pred_test = model_pipeline.predict(X_test)
            
            # Evaluate model
            evaluator = ModelEvaluator()
            metrics = evaluator.evaluate(
                y_true=y_test,
                y_pred=y_pred_test,
                y_train_true=y_train,
                y_train_pred=y_pred_train
            )
            
            # Log hyperparameters
            model_params = model_pipeline.named_steps['classifier'].get_params()
            mlflow.log_params({
                'model_type': model_name,
                **model_params
            })
            
            # Log metrics
            mlflow.log_metrics({
                **metrics,
                'training_time_seconds': training_time
            })
            
            # Log dataset metadata (critical for reproducibility)
            mlflow.log_param('dataset_hash', dataset_hash)
            mlflow.log_param('train_samples', len(X_train))
            mlflow.log_param('test_samples', len(X_test))
            mlflow.log_param('feature_count', len(feature_names))
            
            # Save and log confusion matrix
            cm_path = evaluator.save_confusion_matrix(
                y_test, y_pred_test,
                save_path=f"confusion_matrix_{model_name}.png"
            )
            if cm_path and os.path.exists(cm_path):
                mlflow.log_artifact(cm_path)
                os.remove(cm_path)  # Clean up
            
            # Save and log feature names
            feature_file = f"features_{model_name}.txt"
            with open(feature_file, 'w') as f:
                f.write('\n'.join(feature_names))
            mlflow.log_artifact(feature_file)
            os.remove(feature_file)
            
            # Log model to MLflow
            mlflow.sklearn.log_model(
                model_pipeline,
                artifact_path="model",
                registered_model_name=None  # Register best model later
            )
            
            # Print results
            print(f"✅ Training completed in {training_time:.2f}s")
            print(f"📊 Test Accuracy: {metrics['test_accuracy']:.4f}")
            print(f"📊 Test F1-Score: {metrics['test_f1_weighted']:.4f}")
            
            # Store results
            result = {
                'model_name': model_name,
                'run_id': run.info.run_id,
                'metrics': metrics,
                'training_time': training_time,
                'dataset_hash': dataset_hash
            }
            
            self.results.append(result)
            
            # Track best model based on F1-score
            if metrics['test_f1_weighted'] > self.best_score:
                self.best_score = metrics['test_f1_weighted']
                self.best_model = model_pipeline
                self.best_model_name = model_name
                self.best_run_id = run.info.run_id
            
            return result
    
    def train_all_models(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
        preprocessor: Any,
        dataset_hash: str,
        feature_names: List[str],
        model_config: ModelConfig = None
    ) -> List[Dict[str, Any]]:
        """
        Train all available models and compare performance.
        
        Args:
            X_train, X_test: Feature data
            y_train, y_test: Target data
            preprocessor: sklearn ColumnTransformer
            dataset_hash: SHA256 hash of dataset
            feature_names: List of feature names
            model_config: Optional model configuration
            
        Returns:
            List of result dictionaries
        """
        print("\n" + "="*60)
        print("🔥 AUTOMATED MODEL TRAINING PIPELINE")
        print("="*60)
        
        available_models = ModelFactory.get_available_models()
        print(f"📋 Training {len(available_models)} models: {', '.join(available_models)}\n")
        
        # Train each model
        for model_name in available_models:
            try:
                # Get model parameters
                if model_config:
                    params = model_config.get_model_params(model_name)
                else:
                    params = ModelFactory.get_default_params(model_name)
                
                # Create model pipeline
                model_pipeline = ModelFactory.create_model(
                    model_name=model_name,
                    params=params,
                    preprocessor=preprocessor
                )
                
                # Train and log
                self.train_model(
                    model_name=model_name,
                    model_pipeline=model_pipeline,
                    X_train=X_train,
                    X_test=X_test,
                    y_train=y_train,
                    y_test=y_test,
                    dataset_hash=dataset_hash,
                    feature_names=feature_names
                )
                
            except Exception as e:
                print(f"❌ Error training {model_name}: {str(e)}")
                continue
        
        return self.results
    
    def get_leaderboard(self) -> pd.DataFrame:
        """
        Generate leaderboard of all trained models.
        
        Returns:
            DataFrame with model performance comparison
        """
        if not self.results:
            print("⚠️  No results available. Train models first.")
            return pd.DataFrame()
        
        # Extract data for leaderboard
        leaderboard_data = []
        
        for result in self.results:
            metrics = result['metrics']
            leaderboard_data.append({
                'Model': result['model_name'],
                'Accuracy': metrics['test_accuracy'],
                'Precision': metrics['test_precision_weighted'],
                'Recall': metrics['test_recall_weighted'],
                'F1-Score': metrics['test_f1_weighted'],
                'Training Time (s)': result['training_time'],
                'Run ID': result['run_id'][:8]  # Short ID
            })
        
        # Create DataFrame and sort by F1-score
        leaderboard = pd.DataFrame(leaderboard_data)
        leaderboard = leaderboard.sort_values('F1-Score', ascending=False)
        leaderboard = leaderboard.reset_index(drop=True)
        leaderboard.index = leaderboard.index + 1  # Start from 1
        
        return leaderboard
    
    def print_leaderboard(self):
        """Print formatted leaderboard to console."""
        leaderboard = self.get_leaderboard()
        
        if leaderboard.empty:
            return
        
        print("\n" + "="*80)
        print("🏆 MODEL LEADERBOARD (Ranked by F1-Score)")
        print("="*80)
        print(leaderboard.to_string())
        print("="*80)
        print(f"\n🥇 Best Model: {self.best_model_name} (F1-Score: {self.best_score:.4f})")
        print("="*80)
    
    def get_best_model_info(self) -> Dict[str, Any]:
        """
        Get information about the best performing model.
        
        Returns:
            Dictionary with best model details
        """
        if self.best_model is None:
            return {}
        
        return {
            'model_name': self.best_model_name,
            'model_pipeline': self.best_model,
            'f1_score': self.best_score,
            'run_id': self.best_run_id
        }


if __name__ == "__main__":
    print("✅ Trainer module loaded successfully!")
    print("Use MLflowTrainer to orchestrate model training.")
