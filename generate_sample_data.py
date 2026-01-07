"""
Generate Sample Dataset for Testing
====================================

Creates various sample datasets for testing AutoForge ML pipeline.
"""

import pandas as pd
import numpy as np
from pathlib import Path


def generate_classification_dataset(
    n_samples: int = 1000,
    n_features: int = 10,
    n_classes: int = 2,
    output_name: str = "classification_sample.csv"
):
    """
    Generate synthetic classification dataset.
    
    Args:
        n_samples: Number of samples
        n_features: Number of features
        n_classes: Number of target classes
        output_name: Output filename
    """
    np.random.seed(42)
    
    # Generate features
    X = np.random.randn(n_samples, n_features)
    
    # Generate target
    weights = np.random.randn(n_features)
    z = X @ weights + np.random.randn(n_samples) * 0.1
    
    if n_classes == 2:
        y = (z > np.median(z)).astype(int)
    else:
        y = pd.cut(z, bins=n_classes, labels=False)
    
    # Create DataFrame
    feature_names = [f'feature_{i+1}' for i in range(n_features)]
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    
    # Save
    output_path = Path('data') / output_name
    output_path.parent.mkdir(exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print(f"✅ Created: {output_path}")
    print(f"   Shape: {df.shape}")
    print(f"   Classes: {np.unique(y)}")
    
    return output_path


def generate_loan_approval_dataset(
    n_samples: int = 1000,
    output_name: str = "loan_approval.csv"
):
    """Generate realistic loan approval dataset."""
    np.random.seed(42)
    
    # Generate features
    age = np.random.randint(18, 70, n_samples)
    income = np.random.randint(20000, 200000, n_samples)
    credit_score = np.random.randint(300, 850, n_samples)
    employment_years = np.random.randint(0, 40, n_samples)
    loan_amount = np.random.randint(5000, 500000, n_samples)
    existing_debt = np.random.randint(0, 100000, n_samples)
    
    # Categorical features
    education = np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], n_samples)
    employment_type = np.random.choice(['Full-time', 'Part-time', 'Self-employed'], n_samples)
    
    # Generate target (loan approval) with realistic logic
    approval_score = (
        (income / 1000) * 0.3 +
        (credit_score / 10) * 0.4 +
        (employment_years) * 0.2 -
        (loan_amount / 10000) * 0.1 -
        (existing_debt / 1000) * 0.15
    )
    
    # Add noise
    approval_score += np.random.randn(n_samples) * 5
    
    # Binary target
    y = (approval_score > np.median(approval_score)).astype(int)
    
    # Create DataFrame
    df = pd.DataFrame({
        'age': age,
        'income': income,
        'credit_score': credit_score,
        'employment_years': employment_years,
        'loan_amount': loan_amount,
        'existing_debt': existing_debt,
        'education': education,
        'employment_type': employment_type,
        'loan_approved': y
    })
    
    # Save
    output_path = Path('data') / output_name
    output_path.parent.mkdir(exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print(f"✅ Created: {output_path}")
    print(f"   Shape: {df.shape}")
    print(f"   Approval rate: {y.mean():.2%}")
    
    return output_path


def generate_customer_churn_dataset(
    n_samples: int = 1000,
    output_name: str = "customer_churn.csv"
):
    """Generate customer churn prediction dataset."""
    np.random.seed(42)
    
    # Generate features
    tenure_months = np.random.randint(1, 72, n_samples)
    monthly_charges = np.random.uniform(20, 120, n_samples)
    total_charges = tenure_months * monthly_charges * np.random.uniform(0.8, 1.2, n_samples)
    age = np.random.randint(18, 80, n_samples)
    num_products = np.random.randint(1, 5, n_samples)
    customer_service_calls = np.random.randint(0, 10, n_samples)
    
    # Categorical
    contract_type = np.random.choice(['Month-to-month', '1-year', '2-year'], n_samples)
    payment_method = np.random.choice(['Credit Card', 'Bank Transfer', 'Electronic Check'], n_samples)
    
    # Generate churn (realistic logic)
    churn_score = (
        -tenure_months * 0.1 +
        monthly_charges * 0.05 +
        customer_service_calls * 2 -
        num_products * 3
    )
    
    churn_score += np.random.randn(n_samples) * 10
    y = (churn_score > np.median(churn_score)).astype(int)
    
    df = pd.DataFrame({
        'tenure_months': tenure_months,
        'monthly_charges': monthly_charges.round(2),
        'total_charges': total_charges.round(2),
        'age': age,
        'num_products': num_products,
        'customer_service_calls': customer_service_calls,
        'contract_type': contract_type,
        'payment_method': payment_method,
        'churned': y
    })
    
    output_path = Path('data') / output_name
    output_path.parent.mkdir(exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print(f"✅ Created: {output_path}")
    print(f"   Shape: {df.shape}")
    print(f"   Churn rate: {y.mean():.2%}")
    
    return output_path


def generate_all_samples():
    """Generate all sample datasets."""
    print("="*60)
    print("Generating Sample Datasets")
    print("="*60 + "\n")
    
    # 1. Simple classification
    print("1. Simple Classification Dataset")
    generate_classification_dataset(
        n_samples=800,
        n_features=8,
        n_classes=2,
        output_name="simple_classification.csv"
    )
    print()
    
    # 2. Multi-class classification
    print("2. Multi-class Classification Dataset")
    generate_classification_dataset(
        n_samples=1000,
        n_features=10,
        n_classes=3,
        output_name="multiclass_classification.csv"
    )
    print()
    
    # 3. Loan approval
    print("3. Loan Approval Dataset")
    generate_loan_approval_dataset(
        n_samples=1200,
        output_name="loan_approval.csv"
    )
    print()
    
    # 4. Customer churn
    print("4. Customer Churn Dataset")
    generate_customer_churn_dataset(
        n_samples=1500,
        output_name="customer_churn.csv"
    )
    print()
    
    print("="*60)
    print("✅ All sample datasets generated!")
    print("="*60)
    print("\nTry training on any of these:")
    print("  python train.py --data data/loan_approval.csv")
    print("  python train.py --data data/customer_churn.csv")
    print("  streamlit run app.py")


if __name__ == "__main__":
    generate_all_samples()
