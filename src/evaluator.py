"""
Evaluator Module
================
Handles model evaluation and metrics computation.

Key Features:
- Compute comprehensive classification metrics
- Generate confusion matrix visualizations
- Support for multiple evaluation strategies
- Production-ready evaluation pipeline

Author: MLOps Engineer
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, Optional
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)


class ModelEvaluator:
    """
    Production-grade model evaluation with comprehensive metrics.
    
    Responsibilities:
    - Compute classification metrics
    - Generate confusion matrices
    - Create evaluation reports
    - Support multi-class classification
    """
    
    def __init__(self):
        """Initialize evaluator."""
        self.metrics_history = []
    
    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_train_true: Optional[np.ndarray] = None,
        y_train_pred: Optional[np.ndarray] = None,
        average: str = 'weighted'
    ) -> Dict[str, float]:
        """
        Compute comprehensive evaluation metrics.
        
        Args:
            y_true: True labels (test set)
            y_pred: Predicted labels (test set)
            y_train_true: True labels (train set, for overfitting check)
            y_train_pred: Predicted labels (train set, for overfitting check)
            average: Averaging strategy for multi-class ('weighted', 'macro', 'micro')
            
        Returns:
            Dictionary of metrics
        """
        metrics = {}
        
        # Test set metrics
        metrics['test_accuracy'] = accuracy_score(y_true, y_pred)
        metrics['test_precision_weighted'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['test_recall_weighted'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['test_f1_weighted'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        # Also compute macro-averaged metrics (for imbalanced datasets)
        metrics['test_precision_macro'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['test_recall_macro'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['test_f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
        
        # Train set metrics (if provided) - for overfitting detection
        if y_train_true is not None and y_train_pred is not None:
            metrics['train_accuracy'] = accuracy_score(y_train_true, y_train_pred)
            metrics['train_f1_weighted'] = f1_score(y_train_true, y_train_pred, average='weighted', zero_division=0)
            
            # Overfitting indicator
            metrics['overfit_gap_accuracy'] = metrics['train_accuracy'] - metrics['test_accuracy']
            metrics['overfit_gap_f1'] = metrics['train_f1_weighted'] - metrics['test_f1_weighted']
        
        # ROC-AUC (for binary classification)
        if len(np.unique(y_true)) == 2:
            try:
                metrics['test_roc_auc'] = roc_auc_score(y_true, y_pred)
            except:
                pass  # Skip if not applicable
        
        self.metrics_history.append(metrics)
        
        return metrics
    
    def save_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        save_path: str = "confusion_matrix.png",
        figsize: tuple = (8, 6)
    ) -> str:
        """
        Generate and save confusion matrix visualization.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            save_path: Path to save the image
            figsize: Figure size
            
        Returns:
            Path to saved image
        """
        # Compute confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Create figure
        plt.figure(figsize=figsize)
        
        # Plot heatmap
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            cbar=True,
            square=True,
            xticklabels=np.unique(y_true),
            yticklabels=np.unique(y_true)
        )
        
        plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        
        # Save figure
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def get_classification_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        target_names: Optional[list] = None
    ) -> str:
        """
        Generate detailed classification report.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            target_names: Names of target classes
            
        Returns:
            Classification report as string
        """
        return classification_report(
            y_true,
            y_pred,
            target_names=target_names,
            zero_division=0
        )
    
    def evaluate_batch(
        self,
        models: Dict[str, Any],
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> pd.DataFrame:
        """
        Evaluate multiple models at once.
        
        Args:
            models: Dictionary of model_name -> trained_model
            X_test: Test features
            y_test: Test labels
            
        Returns:
            DataFrame with comparison metrics
        """
        results = []
        
        for model_name, model in models.items():
            y_pred = model.predict(X_test)
            metrics = self.evaluate(y_test, y_pred)
            
            results.append({
                'Model': model_name,
                **metrics
            })
        
        return pd.DataFrame(results)
    
    def plot_metrics_comparison(
        self,
        leaderboard: pd.DataFrame,
        save_path: str = "metrics_comparison.png"
    ):
        """
        Create visualization comparing model metrics.
        
        Args:
            leaderboard: DataFrame with model metrics
            save_path: Path to save the plot
        """
        metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        # Filter available metrics
        available_metrics = [m for m in metrics_to_plot if m in leaderboard.columns]
        
        if not available_metrics:
            return
        
        # Create figure
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        
        for idx, metric in enumerate(available_metrics):
            ax = axes[idx]
            
            # Bar plot
            leaderboard.plot(
                x='Model',
                y=metric,
                kind='bar',
                ax=ax,
                legend=False,
                color='steelblue'
            )
            
            ax.set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
            ax.set_ylabel(metric, fontsize=10)
            ax.set_xlabel('Model', fontsize=10)
            ax.set_ylim([0, 1.1])
            ax.grid(axis='y', alpha=0.3)
            
            # Add value labels on bars
            for container in ax.containers:
                ax.bar_label(container, fmt='%.3f', padding=3)
        
        # Hide unused subplots
        for idx in range(len(available_metrics), 4):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return save_path


if __name__ == "__main__":
    print("✅ Evaluator module loaded successfully!")
    print("Use ModelEvaluator to evaluate your models.")
