"""
Helper Functions for Fraud Detection Project
DAA College Project - Design and Analysis of Algorithms
"""

import pandas as pd
import numpy as np
import json
import pickle
import joblib
from typing import Dict, List, Tuple, Any, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def load_data(filepath: str) -> pd.DataFrame:
    """
    Load data from CSV file with error handling.
    
    Args:
        filepath: Path to CSV file
    
    Returns:
        Loaded DataFrame
    """
    try:
        df = pd.read_csv(filepath)
        print(f"Successfully loaded {len(df)} rows from {filepath}")
        return df
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        return None
    except Exception as e:
        print(f"Error loading {filepath}: {str(e)}")
        return None

def save_data(df: pd.DataFrame, filepath: str) -> bool:
    """
    Save DataFrame to CSV file.
    
    Args:
        df: DataFrame to save
        filepath: Path to save CSV file
    
    Returns:
        True if successful, False otherwise
    """
    try:
        df.to_csv(filepath, index=False)
        print(f"Successfully saved {len(df)} rows to {filepath}")
        return True
    except Exception as e:
        print(f"Error saving to {filepath}: {str(e)}")
        return False

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: Optional[np.ndarray] = None) -> Dict:
    """
    Calculate classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_prob: Predicted probabilities (optional)
    
    Returns:
        Dictionary of metrics
    """
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                               f1_score, roc_auc_score, confusion_matrix)
    
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0)
    }
    
    if y_prob is not None:
        try:
            metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
        except:
            metrics['roc_auc'] = 0.0
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    metrics['confusion_matrix'] = {
        'true_negatives': int(cm[0, 0]),
        'false_positives': int(cm[0, 1]),
        'false_negatives': int(cm[1, 0]),
        'true_positives': int(cm[1, 1])
    }
    
    return metrics

def print_metrics(metrics: Dict, title: str = "Model Metrics"):
    """
    Print metrics in a formatted way.
    
    Args:
        metrics: Dictionary of metrics
        title: Title for the metrics section
    """
    print(f"\n{title}")
    print("-" * 40)
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1_score']:.4f}")
    
    if 'roc_auc' in metrics:
        print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
    
    print("\nConfusion Matrix:")
    cm = metrics['confusion_matrix']
    print(f"  True Negatives:  {cm['true_negatives']}")
    print(f"  False Positives: {cm['false_positives']}")
    print(f"  False Negatives: {cm['false_negatives']}")
    print(f"  True Positives:  {cm['true_positives']}")

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, 
                         title: str = "Confusion Matrix",
                         save_path: Optional[str] = None):
    """
    Plot confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        title: Plot title
        save_path: Path to save the plot (optional)
    """
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Non-Fraud', 'Fraud'],
                yticklabels=['Non-Fraud', 'Fraud'])
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    
    plt.show()
    plt.close()

def plot_roc_curve(y_true: np.ndarray, y_prob: np.ndarray,
                  title: str = "ROC Curve",
                  save_path: Optional[str] = None):
    """
    Plot ROC curve.
    
    Args:
        y_true: True labels
        y_prob: Predicted probabilities
        title: Plot title
        save_path: Path to save the plot (optional)
    """
    from sklearn.metrics import roc_curve, auc
    
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ROC curve saved to {save_path}")
    
    plt.show()
    plt.close()

def plot_feature_distribution(df: pd.DataFrame, feature: str,
                             target: str = 'Class',
                             save_path: Optional[str] = None):
    """
    Plot distribution of a feature by target class.
    
    Args:
        df: DataFrame
        feature: Feature to plot
        target: Target variable
        save_path: Path to save the plot (optional)
    """
    plt.figure(figsize=(10, 6))
    
    # Plot for each class
    for class_value in sorted(df[target].unique()):
        subset = df[df[target] == class_value]
        label = 'Fraud' if class_value == 1 else 'Non-Fraud'
        sns.kdeplot(subset[feature], label=label, fill=True, alpha=0.5)
    
    plt.title(f'Distribution of {feature} by Fraud Status')
    plt.xlabel(feature)
    plt.ylabel('Density')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature distribution plot saved to {save_path}")
    
    plt.show()
    plt.close()

def save_model(model: Any, filepath: str) -> bool:
    """
    Save trained model using joblib.
    
    Args:
        model: Trained model object
        filepath: Path to save the model
    
    Returns:
        True if successful, False otherwise
    """
    try:
        joblib.dump(model, filepath)
        print(f"Model saved to {filepath}")
        return True
    except Exception as e:
        print(f"Error saving model to {filepath}: {str(e)}")
        return False

def load_model(filepath: str) -> Any:
    """
    Load trained model using joblib.
    
    Args:
        filepath: Path to saved model
    
    Returns:
        Loaded model object
    """
    try:
        model = joblib.load(filepath)
        print(f"Model loaded from {filepath}")
        return model
    except FileNotFoundError:
        print(f"Error: Model file not found at {filepath}")
        return None
    except Exception as e:
        print(f"Error loading model from {filepath}: {str(e)}")
        return None

def create_summary_report(metrics: Dict, model_info: Dict, 
                         filepath: str = 'reports/model_summary.json'):
    """
    Create a summary report of model performance.
    
    Args:
        metrics: Dictionary of model metrics
        model_info: Dictionary with model information
        filepath: Path to save the report
    """
    report = {
        'timestamp': datetime.now().isoformat(),
        'model_info': model_info,
        'metrics': metrics,
        'summary': {
            'performance_level': 'Excellent' if metrics['f1_score'] > 0.9 else 
                                'Good' if metrics['f1_score'] > 0.8 else 
                                'Fair' if metrics['f1_score'] > 0.7 else 'Poor',
            'fraud_detection_rate': f"{metrics['recall']*100:.1f}%",
            'false_positive_rate': f"{metrics['confusion_matrix']['false_positives']/(metrics['confusion_matrix']['false_positives'] + metrics['confusion_matrix']['true_negatives'])*100:.1f}%"
        }
    }
    
    try:
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2)
        print(f"Summary report saved to {filepath}")
    except Exception as e:
        print(f"Error saving summary report: {str(e)}")

def analyze_feature_importance(model, feature_names: List[str], 
                              top_n: int = 20,
                              save_path: Optional[str] = None) -> pd.DataFrame:
    """
    Analyze and plot feature importance.
    
    Args:
        model: Trained model with feature_importances_ attribute
        feature_names: List of feature names
        top_n: Number of top features to show
        save_path: Path to save the plot (optional)
    
    Returns:
        DataFrame with feature importance
    """
    if not hasattr(model, 'feature_importances_'):
        print("Model does not have feature_importances_ attribute")
        return None
    
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    # Plot top features
    plt.figure(figsize=(12, 8))
    top_features = importance_df.head(top_n)
    sns.barplot(x='importance', y='feature', data=top_features)
    plt.title(f'Top {top_n} Feature Importance')
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature importance plot saved to {save_path}")
    
    plt.show()
    plt.close()
    
    return importance_df

def check_data_quality(df: pd.DataFrame) -> Dict:
    """
    Check data quality metrics.
    
    Args:
        df: DataFrame to check
    
    Returns:
        Dictionary with data quality metrics
    """
    quality_metrics = {
        'total_rows': len(df),
        'total_columns': len(df.columns),
        'missing_values': df.isnull().sum().sum(),
        'missing_percentage': (df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100,
        'duplicate_rows': df.duplicated().sum(),
        'duplicate_percentage': (df.duplicated().sum() / len(df)) * 100,
        'data_types': df.dtypes.to_dict(),
        'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
        'categorical_columns': df.select_dtypes(include=['object', 'category']).columns.tolist()
    }
    
    # Add basic statistics for numeric columns
    if quality_metrics['numeric_columns']:
        quality_metrics['numeric_stats'] = df[quality_metrics['numeric_columns']].describe().to_dict()
    
    return quality_metrics

def print_data_quality_report(quality_metrics: Dict):
    """
    Print data quality report.
    
    Args:
        quality_metrics: Dictionary with data quality metrics
    """
    print("\nDATA QUALITY REPORT")
    print("-" * 40)
    print(f"Total Rows: {quality_metrics['total_rows']}")
    print(f"Total Columns: {quality_metrics['total_columns']}")
    print(f"Missing Values: {quality_metrics['missing_values']} ({quality_metrics['missing_percentage']:.2f}%)")
    print(f"Duplicate Rows: {quality_metrics['duplicate_rows']} ({quality_metrics['duplicate_percentage']:.2f}%)")
    
    print(f"\nNumeric Columns ({len(quality_metrics['numeric_columns'])}):")
    for col in quality_metrics['numeric_columns'][:10]:  # Show first 10
        print(f"  - {col}")
    
    if len(quality_metrics['numeric_columns']) > 10:
        print(f"  ... and {len(quality_metrics['numeric_columns']) - 10} more")
    
    print(f"\nCategorical Columns ({len(quality_metrics['categorical_columns'])}):")
    for col in quality_metrics['categorical_columns'][:10]:  # Show first 10
        print(f"  - {col}")
    
    if len(quality_metrics['categorical_columns']) > 10:
        print(f"  ... and {len(quality_metrics['categorical_columns']) - 10} more")

def main():
    """Demonstrate helper functions."""
    print("=" * 60)
    print("HELPER FUNCTIONS FOR FRAUD DETECTION PROJECT")
    print("DAA College Project - Design and Analysis of Algorithms")
    print("=" * 60)
    
    # Example usage
    print("\nExample: Creating sample data for demonstration...")
    
    # Create sample data
    np.random.seed(42)
    n_samples = 1000
    
    sample_data = pd.DataFrame({
        'feature1': np.random.normal(0, 1, n_samples),
        'feature2': np.random.exponential(1, n_samples),
        'feature3': np.random.uniform(0, 10, n_samples),
        'target': np.random.choice([0, 1], n_samples, p=[0.9, 0.1])
    })
    
    # Add some missing values
    sample_data.loc[np.random.choice(n_samples, 50), 'feature1'] = np.nan
    
    # Check data quality
    print("\n1. Data Quality Check:")
    quality_metrics = check_data_quality(sample_data)
    print_data_quality_report(quality_metrics)
    
    # Calculate sample metrics
    print("\n2. Sample Metrics Calculation:")
    y_true = np.random.choice([0, 1], 100, p=[0.9, 0.1])
    y_pred = np.random.choice([0, 1], 100, p=[0.85, 0.15])
    y_prob = np.random.uniform(0, 1, 100)
    
    metrics = calculate_metrics(y_true, y_pred, y_prob)
    print_metrics(metrics, "Sample Metrics")
    
    print("\n" + "=" * 60)
    print("HELPER FUNCTIONS DEMONSTRATION COMPLETE!")
    print("=" * 60)
    print("\nAvailable functions:")
    print("  1. load_data() - Load CSV files with error handling")
    print("  2. save_data() - Save DataFrames to CSV")
    print("  3. calculate_metrics() - Calculate classification metrics")
    print("  4. print_metrics() - Print formatted metrics")
    print("  5. plot_confusion_matrix() - Visualize confusion matrix")
    print("  6. plot_roc_curve() - Plot ROC curve")
    print("  7. plot_feature_distribution() - Plot feature distributions")
    print("  8. save_model() / load_model() - Model serialization")
    print("  9. create_summary_report() - Create JSON report")
    print("  10. analyze_feature_importance() - Feature importance analysis")
    print("  11. check_data_quality() - Data quality assessment")
    print("  12. print_data_quality_report() - Print quality report")

if __name__ == "__main__":
    main()