"""
Registry Module
===============
Handles MLflow Model Registry operations for production model versioning.

Key Features:
- Register best models to MLflow Model Registry
- Auto-increment model versions
- Add metadata tags (dataset version, algorithm, date)
- Support model lifecycle management (Staging, Production)
- Retrieve production models for inference

Author: MLOps Engineer
"""

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from typing import Dict, Any, Optional
from datetime import datetime


class ModelRegistry:
    """
    Production model registry manager using MLflow.
    
    Responsibilities:
    - Register trained models
    - Version management
    - Metadata tagging
    - Model lifecycle transitions
    - Production model retrieval
    """
    
    def __init__(
        self,
        tracking_uri: str = "mlruns",
        registry_name: str = "AutoForge_Best_Model"
    ):
        """
        Initialize model registry.
        
        Args:
            tracking_uri: MLflow tracking server URI
            registry_name: Name for registered models
        """
        self.tracking_uri = tracking_uri
        self.registry_name = registry_name
        
        # Set tracking URI
        mlflow.set_tracking_uri(tracking_uri)
        
        # Initialize MLflow client
        self.client = MlflowClient(tracking_uri=tracking_uri)
        
        print(f"✅ Model Registry initialized: '{registry_name}'")
    
    def register_model(
        self,
        run_id: str,
        model_name: str,
        dataset_hash: str,
        algorithm: str,
        metrics: Dict[str, float],
        author: str = "MLOps Engineer",
        description: str = None
    ) -> str:
        """
        Register a model to MLflow Model Registry.
        
        Args:
            run_id: MLflow run ID
            model_name: Name for the registered model
            dataset_hash: SHA256 hash of dataset (DVC version)
            algorithm: Model algorithm name
            metrics: Dictionary of model metrics
            author: Model creator
            description: Optional model description
            
        Returns:
            Model version string
        """
        print("\n" + "="*60)
        print("📦 REGISTERING MODEL TO MLFLOW MODEL REGISTRY")
        print("="*60)
        
        # Model artifact path
        model_uri = f"runs:/{run_id}/model"
        
        # Register model (creates new version automatically)
        try:
            model_version = mlflow.register_model(
                model_uri=model_uri,
                name=model_name
            )
            
            version_number = model_version.version
            
            print(f"✅ Registered model: {model_name}")
            print(f"📌 Version: {version_number}")
            print(f"🔗 Run ID: {run_id}")
            
        except Exception as e:
            print(f"❌ Error registering model: {str(e)}")
            return None
        
        # Add metadata tags
        self._add_model_tags(
            model_name=model_name,
            version_number=version_number,
            dataset_hash=dataset_hash,
            algorithm=algorithm,
            metrics=metrics,
            author=author,
            description=description
        )
        
        return f"v{version_number}"
    
    def _add_model_tags(
        self,
        model_name: str,
        version_number: int,
        dataset_hash: str,
        algorithm: str,
        metrics: Dict[str, float],
        author: str,
        description: Optional[str] = None
    ):
        """
        Add metadata tags to registered model version.
        
        Tags enable:
        - Dataset traceability (link to DVC version)
        - Model metadata
        - Performance metrics
        - Reproducibility information
        """
        tags = {
            # Reproducibility
            'dataset_version': dataset_hash,
            'dataset_hash': dataset_hash[:12],  # Short version
            
            # Model info
            'algorithm': algorithm,
            'author': author,
            'training_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            
            # Performance metrics
            'test_accuracy': str(round(metrics.get('test_accuracy', 0), 4)),
            'test_f1_score': str(round(metrics.get('test_f1_weighted', 0), 4)),
            'test_precision': str(round(metrics.get('test_precision_weighted', 0), 4)),
            'test_recall': str(round(metrics.get('test_recall_weighted', 0), 4)),
        }
        
        # Add description if provided
        if description:
            tags['description'] = description
        
        # Set tags
        for key, value in tags.items():
            try:
                self.client.set_model_version_tag(
                    name=model_name,
                    version=version_number,
                    key=key,
                    value=value
                )
            except Exception as e:
                print(f"⚠️  Warning: Could not set tag '{key}': {str(e)}")
        
        print(f"🏷️  Added {len(tags)} metadata tags")
    
    def transition_model_stage(
        self,
        model_name: str,
        version_number: int,
        stage: str = "Production"
    ):
        """
        Transition model to a specific stage.
        
        Stages:
        - None: Default stage
        - Staging: Testing/validation stage
        - Production: Deployed for inference
        - Archived: Deprecated models
        
        Args:
            model_name: Registered model name
            version_number: Model version number
            stage: Target stage
        """
        valid_stages = ["None", "Staging", "Production", "Archived"]
        
        if stage not in valid_stages:
            print(f"❌ Invalid stage: {stage}. Must be one of {valid_stages}")
            return
        
        try:
            self.client.transition_model_version_stage(
                name=model_name,
                version=version_number,
                stage=stage
            )
            print(f"✅ Transitioned model v{version_number} to '{stage}' stage")
        except Exception as e:
            print(f"❌ Error transitioning model: {str(e)}")
    
    def get_production_model(self, model_name: str = None):
        """
        Retrieve the latest production model.
        
        Args:
            model_name: Name of registered model
            
        Returns:
            Loaded model object
        """
        if model_name is None:
            model_name = self.registry_name
        
        try:
            # Load production model
            model_uri = f"models:/{model_name}/Production"
            model = mlflow.sklearn.load_model(model_uri)
            
            print(f"✅ Loaded production model: {model_name}")
            return model
            
        except Exception as e:
            print(f"⚠️  No production model found: {str(e)}")
            print(f"   Try loading latest version instead.")
            
            # Fallback: load latest version
            try:
                model_uri = f"models:/{model_name}/latest"
                model = mlflow.sklearn.load_model(model_uri)
                print(f"✅ Loaded latest model version")
                return model
            except:
                print(f"❌ No model found with name: {model_name}")
                return None
    
    def list_model_versions(self, model_name: str = None) -> list:
        """
        List all versions of a registered model.
        
        Args:
            model_name: Name of registered model
            
        Returns:
            List of model version objects
        """
        if model_name is None:
            model_name = self.registry_name
        
        try:
            versions = self.client.search_model_versions(f"name='{model_name}'")
            
            print(f"\n📋 Model Versions for '{model_name}':")
            print("-" * 60)
            
            for version in versions:
                print(f"Version {version.version}:")
                print(f"  Stage: {version.current_stage}")
                print(f"  Run ID: {version.run_id}")
                print(f"  Created: {version.creation_timestamp}")
                print("-" * 60)
            
            return versions
            
        except Exception as e:
            print(f"❌ Error listing versions: {str(e)}")
            return []
    
    def get_model_metadata(self, model_name: str, version_number: int) -> Dict[str, Any]:
        """
        Retrieve metadata for specific model version.
        
        Args:
            model_name: Registered model name
            version_number: Model version
            
        Returns:
            Dictionary of metadata tags
        """
        try:
            version = self.client.get_model_version(
                name=model_name,
                version=version_number
            )
            
            metadata = {
                'version': version.version,
                'stage': version.current_stage,
                'run_id': version.run_id,
                'tags': version.tags,
                'created_at': version.creation_timestamp
            }
            
            return metadata
            
        except Exception as e:
            print(f"❌ Error getting metadata: {str(e)}")
            return {}
    
    def promote_best_model(
        self,
        run_id: str,
        model_name: str,
        dataset_hash: str,
        algorithm: str,
        metrics: Dict[str, float],
        author: str = "MLOps Engineer"
    ) -> str:
        """
        Register and promote best model to Production stage.
        
        Complete workflow:
        1. Register model
        2. Add metadata tags
        3. Transition to Production
        
        Args:
            run_id: MLflow run ID
            model_name: Algorithm name
            dataset_hash: Dataset version
            algorithm: Model type
            metrics: Performance metrics
            author: Model creator
            
        Returns:
            Model version string
        """
        # Register model
        version = self.register_model(
            run_id=run_id,
            model_name=self.registry_name,  # Use registry name
            dataset_hash=dataset_hash,
            algorithm=algorithm,
            metrics=metrics,
            author=author,
            description=f"Best performing model: {model_name}"
        )
        
        if version:
            # Extract version number
            version_num = int(version.replace('v', ''))
            
            # Promote to Production
            self.transition_model_stage(
                model_name=self.registry_name,
                version_number=version_num,
                stage="Production"
            )
            
            print("\n🎉 Model successfully promoted to Production!")
            print(f"   Model: {self.registry_name}")
            print(f"   Version: {version}")
            print(f"   Algorithm: {algorithm}")
            print(f"   F1-Score: {metrics.get('test_f1_weighted', 0):.4f}")
        
        return version


if __name__ == "__main__":
    print("✅ Registry module loaded successfully!")
    print("Use ModelRegistry for model versioning and lifecycle management.")
