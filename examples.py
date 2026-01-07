"""
Example: How to Use AutoForge ML Pipeline
==========================================

This script demonstrates various ways to use the AutoForge ML system.
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Example 1: Generate Sample Dataset
def create_sample_dataset():
    """Create a sample dataset for testing."""
    np.random.seed(42)
    
    n_samples = 1000
    
    # Generate features
    age = np.random.randint(18, 70, n_samples)
    income = np.random.randint(20000, 150000, n_samples)
    credit_score = np.random.randint(300, 850, n_samples)
    employment_years = np.random.randint(0, 40, n_samples)
    
    # Generate target (loan approval)
    # Higher income + credit score = more likely to be approved
    approval_score = (income / 1000) + (credit_score / 10) + (employment_years * 5)
    noise = np.random.randn(n_samples) * 50
    approval_score += noise
    
    target = (approval_score > np.median(approval_score)).astype(int)
    
    # Create DataFrame
    df = pd.DataFrame({
        'age': age,
        'income': income,
        'credit_score': credit_score,
        'employment_years': employment_years,
        'loan_approved': target  # This will be our target
    })
    
    # Save to CSV
    output_path = Path('data/sample_loan_dataset.csv')
    output_path.parent.mkdir(exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print(f"✅ Sample dataset created: {output_path}")
    print(f"   Shape: {df.shape}")
    print(f"   Approval rate: {target.mean():.2%}")
    
    return output_path


# Example 2: Programmatic Training
def example_programmatic_training():
    """Example of using the pipeline programmatically."""
    from src.data_loader import DataLoader
    from src.trainer import MLflowTrainer
    from src.model_factory import ModelConfig
    
    print("\n" + "="*60)
    print("EXAMPLE: Programmatic Training")
    print("="*60)
    
    # Create sample dataset
    dataset_path = create_sample_dataset()
    
    # Load data
    loader = DataLoader(random_seed=42)
    X_train, X_test, y_train, y_test, feature_names = loader.load_data(
        filepath=str(dataset_path),
        target_column='loan_approved',
        test_size=0.2
    )
    
    # Create preprocessor
    preprocessor = loader.create_preprocessor(X_train)
    
    # Get dataset metadata
    dataset_hash = loader.dataset_hash
    
    # Initialize trainer
    trainer = MLflowTrainer(
        experiment_name="Example_Loan_Approval",
        tracking_uri="mlruns"
    )
    
    # Train all models
    results = trainer.train_all_models(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        preprocessor=preprocessor,
        dataset_hash=dataset_hash,
        feature_names=feature_names
    )
    
    # Show leaderboard
    trainer.print_leaderboard()
    
    # Get best model
    best_model_info = trainer.get_best_model_info()
    print(f"\n🏆 Best Model: {best_model_info['model_name']}")
    print(f"   F1-Score: {best_model_info['f1_score']:.4f}")
    
    return best_model_info


# Example 3: Load and Use Model
def example_load_model():
    """Example of loading a registered model for predictions."""
    import mlflow
    
    print("\n" + "="*60)
    print("EXAMPLE: Loading Production Model")
    print("="*60)
    
    try:
        # Load production model
        model = mlflow.sklearn.load_model(
            "models:/AutoForge_Best_Model/Production"
        )
        
        print("✅ Loaded production model")
        
        # Create sample data for prediction
        sample_data = pd.DataFrame({
            'age': [35, 45, 28],
            'income': [75000, 120000, 45000],
            'credit_score': [720, 800, 650],
            'employment_years': [10, 20, 3]
        })
        
        # Make predictions
        predictions = model.predict(sample_data)
        
        print("\n📊 Sample Predictions:")
        for i, pred in enumerate(predictions):
            print(f"   Applicant {i+1}: {'Approved' if pred == 1 else 'Rejected'}")
        
        return predictions
        
    except Exception as e:
        print(f"⚠️  No production model found: {str(e)}")
        print("   Train a model first using: python train.py --data data/sample_loan_dataset.csv")


# Example 4: Custom Model Training
def example_custom_model():
    """Example of training a single custom model."""
    from src.data_loader import DataLoader
    from src.model_factory import ModelFactory
    from src.evaluator import ModelEvaluator
    from sklearn.metrics import classification_report
    
    print("\n" + "="*60)
    print("EXAMPLE: Training Custom Model")
    print("="*60)
    
    # Create sample dataset
    dataset_path = create_sample_dataset()
    
    # Load data
    loader = DataLoader(random_seed=42)
    X_train, X_test, y_train, y_test, _ = loader.load_data(
        filepath=str(dataset_path),
        target_column='loan_approved'
    )
    
    # Create preprocessor
    preprocessor = loader.create_preprocessor(X_train)
    
    # Create custom Random Forest with specific parameters
    custom_params = {
        'n_estimators': 200,
        'max_depth': 15,
        'min_samples_split': 10,
        'random_state': 42,
        'n_jobs': -1
    }
    
    model = ModelFactory.create_model(
        model_name='RandomForest',
        params=custom_params,
        preprocessor=preprocessor
    )
    
    # Train
    print("⏳ Training custom model...")
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    
    evaluator = ModelEvaluator()
    metrics = evaluator.evaluate(y_test, y_pred)
    
    print(f"\n📊 Performance Metrics:")
    print(f"   Accuracy:  {metrics['test_accuracy']:.4f}")
    print(f"   Precision: {metrics['test_precision_weighted']:.4f}")
    print(f"   Recall:    {metrics['test_recall_weighted']:.4f}")
    print(f"   F1-Score:  {metrics['test_f1_weighted']:.4f}")
    
    # Classification report
    print("\n📋 Detailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Rejected', 'Approved']))
    
    return model


# Example 5: DVC Integration
def example_dvc_workflow():
    """Example of DVC data versioning workflow."""
    import subprocess
    
    print("\n" + "="*60)
    print("EXAMPLE: DVC Data Versioning Workflow")
    print("="*60)
    
    # Create sample dataset
    dataset_path = create_sample_dataset()
    
    print("\n📦 DVC Workflow Commands:")
    print(f"""
    # 1. Add dataset to DVC
    dvc add {dataset_path}
    
    # 2. Commit DVC file to Git
    git add {dataset_path}.dvc .gitignore
    git commit -m "Add dataset version 1"
    
    # 3. Train model
    python train.py --data {dataset_path}
    
    # 4. Dataset hash is automatically tracked in MLflow
    # Check MLflow UI for 'dataset_hash' parameter
    
    # 5. To reproduce an experiment:
    # - Checkout the Git commit
    # - Use DVC to fetch exact dataset version
    # - Re-run training with same MLflow run ID
    """)
    
    print("\n💡 Benefits:")
    print("   ✅ Every experiment linked to exact dataset version")
    print("   ✅ Full reproducibility (Code + Data + Model)")
    print("   ✅ Collaborate on datasets like code")


# Main execution
if __name__ == "__main__":
    print("="*60)
    print("AutoForge ML - Usage Examples")
    print("="*60)
    
    # Run examples
    print("\n1️⃣  Creating sample dataset...")
    create_sample_dataset()
    
    print("\n2️⃣  Programmatic training example...")
    print("   (Uncomment to run - takes a few minutes)")
    # example_programmatic_training()
    
    print("\n3️⃣  Custom model training example...")
    print("   (Uncomment to run)")
    # example_custom_model()
    
    print("\n4️⃣  DVC workflow example...")
    example_dvc_workflow()
    
    print("\n5️⃣  Load production model example...")
    print("   (Uncomment to run - requires trained model)")
    # example_load_model()
    
    print("\n" + "="*60)
    print("✅ Examples completed!")
    print("\nNext steps:")
    print("  1. Run: python train.py --data data/sample_loan_dataset.csv")
    print("  2. Run: streamlit run app.py")
    print("  3. Run: mlflow ui")
    print("="*60)
