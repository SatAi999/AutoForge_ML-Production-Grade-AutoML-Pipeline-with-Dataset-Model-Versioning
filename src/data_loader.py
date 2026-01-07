"""
Data Loader Module
==================
Handles data loading, validation, and preprocessing with full reproducibility.

Key Features:
- Automatic target column detection
- Dataset hashing for version tracking
- Missing value handling via sklearn Pipelines
- Train-test split with fixed random seed

Author: MLOps Engineer
"""

import os
import hashlib
import pandas as pd
import numpy as np
from typing import Tuple, Optional, List
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


class DataLoader:
    """
    Production-grade data loader with versioning and reproducibility.
    
    Responsibilities:
    - Load CSV data
    - Compute dataset hash (for DVC versioning)
    - Auto-detect target column
    - Handle missing values
    - Create train-test splits
    """
    
    def __init__(self, random_seed: int = 42):
        """
        Initialize DataLoader.
        
        Args:
            random_seed: Fixed seed for reproducibility across all operations
        """
        self.random_seed = random_seed
        self.dataset_hash = None
        self.feature_names = None
        self.target_name = None
        self.preprocessor = None
        self.label_encoder = None
        
    def compute_dataset_hash(self, filepath: str) -> str:
        """
        Compute SHA256 hash of dataset file for reproducibility tracking.
        
        This hash is stored in MLflow to link experiments to exact dataset versions.
        Works in conjunction with DVC for full data versioning.
        
        Args:
            filepath: Path to dataset file
            
        Returns:
            SHA256 hash string
        """
        sha256_hash = hashlib.sha256()
        
        with open(filepath, "rb") as f:
            # Read file in chunks to handle large datasets
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        
        hash_str = sha256_hash.hexdigest()
        self.dataset_hash = hash_str
        
        return hash_str
    
    def auto_detect_target(self, df: pd.DataFrame) -> str:
        """
        Automatically detect target column using heuristics.
        
        Strategy:
        1. Look for common target column names
        2. Select last column as fallback
        
        Args:
            df: Input DataFrame
            
        Returns:
            Name of detected target column
        """
        # Common target column names
        common_targets = [
            'target', 'label', 'class', 'output', 'y',
            'Target', 'Label', 'Class', 'Output', 'Y',
            'is_fraud', 'churn', 'survived', 'diagnosis'
        ]
        
        for col in common_targets:
            if col in df.columns:
                return col
        
        # Fallback: last column is often the target
        return df.columns[-1]
    
    def load_data(
        self,
        filepath: str,
        target_column: Optional[str] = None,
        test_size: float = 0.2
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, List[str]]:
        """
        Load dataset and prepare for training.
        
        Args:
            filepath: Path to CSV file
            target_column: Target column name (auto-detected if None)
            test_size: Proportion of data for testing
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test, feature_names)
        """
        # Compute dataset hash for versioning
        dataset_hash = self.compute_dataset_hash(filepath)
        print(f"📊 Dataset Hash: {dataset_hash[:12]}... (for DVC tracking)")
        
        # Load data
        df = pd.read_csv(filepath)
        print(f"✅ Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
        
        # Detect target column
        if target_column is None:
            target_column = self.auto_detect_target(df)
            print(f"🎯 Auto-detected target column: '{target_column}'")
        else:
            print(f"🎯 Using specified target column: '{target_column}'")
        
        self.target_name = target_column
        
        # Separate features and target
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Handle categorical target (classification)
        if y.dtype == 'object' or y.nunique() < 20:
            self.label_encoder = LabelEncoder()
            y = pd.Series(self.label_encoder.fit_transform(y), index=y.index)
            print(f"🏷️  Encoded target classes: {list(self.label_encoder.classes_)}")
        
        # Train-test split with fixed seed
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=self.random_seed,
            stratify=y if y.nunique() < 20 else None  # Stratify for classification
        )
        
        print(f"📂 Train set: {X_train.shape[0]} samples")
        print(f"📂 Test set: {X_test.shape[0]} samples")
        
        return X_train, X_test, y_train, y_test, self.feature_names
    
    def create_preprocessor(self, X_train: pd.DataFrame) -> ColumnTransformer:
        """
        Create sklearn preprocessing pipeline for numeric and categorical features.
        
        This ensures consistent preprocessing across all models and prevents data leakage.
        
        Args:
            X_train: Training features
            
        Returns:
            Fitted ColumnTransformer
        """
        # Identify numeric and categorical columns
        numeric_features = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
        categorical_features = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # Numeric pipeline: impute missing values + scale
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        # Categorical pipeline: impute missing + one-hot encode
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        # Combine transformers
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ],
            remainder='passthrough'  # Keep other columns as-is
        )
        
        # Fit on training data only (prevent data leakage)
        preprocessor.fit(X_train)
        
        self.preprocessor = preprocessor
        
        print(f"🔧 Preprocessor created:")
        print(f"   - Numeric features: {len(numeric_features)}")
        print(f"   - Categorical features: {len(categorical_features)}")
        
        return preprocessor
    
    def get_metadata(self) -> dict:
        """
        Get dataset metadata for MLflow logging.
        
        Returns:
            Dictionary containing dataset information
        """
        return {
            'dataset_hash': self.dataset_hash,
            'feature_count': len(self.feature_names) if self.feature_names else 0,
            'feature_names': self.feature_names,
            'target_column': self.target_name,
            'random_seed': self.random_seed
        }


if __name__ == "__main__":
    # Example usage and testing
    loader = DataLoader(random_seed=42)
    
    # This is just for demonstration
    print("DataLoader module loaded successfully!")
    print("Use: loader.load_data('data/dataset.csv') to load your data")
