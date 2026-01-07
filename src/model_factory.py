"""
Model Factory Module
====================
Factory pattern for creating ML models with consistent configuration.

Key Features:
- Unified interface for multiple model types
- sklearn Pipeline integration
- Reproducible model instantiation (random_state everywhere)
- Support for Logistic Regression, Random Forest, Gradient Boosting, XGBoost, SVM

Author: MLOps Engineer
"""

from typing import Any, Dict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

# Try to import XGBoost (graceful fallback if not installed)
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("⚠️  XGBoost not available. Install with: pip install xgboost")


class ModelFactory:
    """
    Factory class for creating ML models with preprocessing pipelines.
    
    Design Pattern: Factory Method
    - Encapsulates model creation logic
    - Ensures consistent configuration
    - Easy to extend with new models
    """
    
    # Model registry: maps model names to classes
    MODEL_REGISTRY = {
        'LogisticRegression': LogisticRegression,
        'RandomForest': RandomForestClassifier,
        'GradientBoosting': GradientBoostingClassifier,
        'SVM': SVC,
    }
    
    # Add XGBoost if available
    if XGBOOST_AVAILABLE:
        MODEL_REGISTRY['XGBoost'] = XGBClassifier
    
    @staticmethod
    def create_model(
        model_name: str,
        params: Dict[str, Any] = None,
        preprocessor: Any = None
    ) -> Pipeline:
        """
        Create a model with preprocessing pipeline.
        
        Args:
            model_name: Name of the model (e.g., 'RandomForest')
            params: Model hyperparameters
            preprocessor: sklearn ColumnTransformer for preprocessing
            
        Returns:
            sklearn Pipeline containing preprocessor + model
        """
        if model_name not in ModelFactory.MODEL_REGISTRY:
            available = ', '.join(ModelFactory.MODEL_REGISTRY.keys())
            raise ValueError(
                f"Model '{model_name}' not found. "
                f"Available models: {available}"
            )
        
        # Get model class
        model_class = ModelFactory.MODEL_REGISTRY[model_name]
        
        # Use default params if none provided
        if params is None:
            params = ModelFactory.get_default_params(model_name)
        
        # Instantiate model
        model = model_class(**params)
        
        # Create pipeline: preprocessor -> model
        if preprocessor is not None:
            pipeline = Pipeline(steps=[
                ('preprocessor', preprocessor),
                ('classifier', model)
            ])
        else:
            # Model only (if data is already preprocessed)
            pipeline = Pipeline(steps=[
                ('classifier', model)
            ])
        
        return pipeline
    
    @staticmethod
    def get_default_params(model_name: str) -> Dict[str, Any]:
        """
        Get default hyperparameters for each model type.
        
        All models use random_state=42 for reproducibility.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Dictionary of default parameters
        """
        defaults = {
            'LogisticRegression': {
                'max_iter': 1000,
                'random_state': 42,
                'n_jobs': -1
            },
            'RandomForest': {
                'n_estimators': 100,
                'max_depth': 10,
                'min_samples_split': 5,
                'random_state': 42,
                'n_jobs': -1
            },
            'GradientBoosting': {
                'n_estimators': 100,
                'learning_rate': 0.1,
                'max_depth': 5,
                'random_state': 42
            },
            'XGBoost': {
                'n_estimators': 100,
                'learning_rate': 0.1,
                'max_depth': 5,
                'random_state': 42,
                'use_label_encoder': False,
                'eval_metric': 'logloss',
                'n_jobs': -1
            },
            'SVM': {
                'kernel': 'rbf',
                'C': 1.0,
                'random_state': 42,
                'probability': True  # Enable probability estimates
            }
        }
        
        return defaults.get(model_name, {})
    
    @staticmethod
    def get_available_models() -> list:
        """
        Get list of all available model names.
        
        Returns:
            List of model names
        """
        return list(ModelFactory.MODEL_REGISTRY.keys())
    
    @staticmethod
    def create_all_models(preprocessor: Any = None) -> Dict[str, Pipeline]:
        """
        Create all available models with default parameters.
        
        Useful for automated model training and comparison.
        
        Args:
            preprocessor: sklearn ColumnTransformer for preprocessing
            
        Returns:
            Dictionary mapping model names to pipelines
        """
        models = {}
        
        for model_name in ModelFactory.get_available_models():
            try:
                models[model_name] = ModelFactory.create_model(
                    model_name=model_name,
                    preprocessor=preprocessor
                )
                print(f"✅ Created {model_name}")
            except Exception as e:
                print(f"❌ Failed to create {model_name}: {str(e)}")
        
        return models


class ModelConfig:
    """
    Configuration manager for model hyperparameters.
    
    Allows easy customization of model parameters via config files.
    """
    
    def __init__(self, config_dict: Dict[str, Any] = None):
        """
        Initialize with configuration dictionary.
        
        Args:
            config_dict: Dictionary from config.yaml
        """
        self.config = config_dict or {}
    
    def get_model_params(self, model_name: str) -> Dict[str, Any]:
        """
        Get parameters for specific model from config.
        
        Falls back to default if not in config.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Dictionary of parameters
        """
        if 'models' in self.config:
            for model_cfg in self.config['models']:
                if model_cfg.get('name') == model_name:
                    return model_cfg.get('params', {})
        
        # Fallback to defaults
        return ModelFactory.get_default_params(model_name)


if __name__ == "__main__":
    # Example usage and testing
    print("Available models:", ModelFactory.get_available_models())
    
    # Create a single model
    model = ModelFactory.create_model('RandomForest')
    print(f"\n{model}")
    
    print("\n✅ ModelFactory module loaded successfully!")
