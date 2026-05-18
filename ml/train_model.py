"""
Credit Card Fraud Detection Model Training Script
DAA College Project - Design and Analysis of Algorithms
"""

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, roc_auc_score, confusion_matrix, 
                           classification_report)
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns

def load_and_explore_data():
    """Load the credit card fraud dataset and explore its structure."""
    print("Step 1: Loading data/creditcard.csv...")
    try:
        df = pd.read_csv('data/creditcard.csv')
        print(f"Dataset loaded successfully. Shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        print(f"Class distribution:\n{df['Class'].value_counts()}")
        print(f"Fraud percentage: {df['Class'].mean() * 100:.2f}%")
        return df
    except FileNotFoundError:
        print("Error: data/creditcard.csv not found.")
        print("Please download the Kaggle Credit Card Fraud dataset and place it in the data/ folder.")
        return None

def engineer_features(df):
    """Engineer new features from the existing dataset."""
    print("\nStep 2: Engineering features...")
    
    # Create hour_of_day from Time (assuming Time is in seconds)
    df['hour_of_day'] = (df['Time'] // 3600) % 24
    print(f"Created 'hour_of_day' feature. Range: {df['hour_of_day'].min()} to {df['hour_of_day'].max()}")
    
    # Create is_night feature (1 if hour < 4)
    df['is_night'] = (df['hour_of_day'] < 4).astype(int)
    print(f"Created 'is_night' feature. Night transactions: {df['is_night'].sum()}")
    
    # Create amount_log (log of Amount + 1 to avoid log(0))
    df['amount_log'] = np.log1p(df['Amount'])
    print(f"Created 'amount_log' feature.")
    
    # Create amount_zscore (standardized Amount)
    amount_mean = df['Amount'].mean()
    amount_std = df['Amount'].std()
    df['amount_zscore'] = (df['Amount'] - amount_mean) / amount_std
    print(f"Created 'amount_zscore' feature. Mean: {amount_mean:.2f}, Std: {amount_std:.2f}")
    
    # Drop the original Time column as we've extracted hour information
    df = df.drop(['Time'], axis=1)
    print("Dropped original 'Time' column.")
    
    return df

def prepare_data(df):
    """Prepare data for model training."""
    print("\nStep 3: Preparing data for modeling...")
    
    # Separate features and target
    X = df.drop(['Class'], axis=1)
    y = df['Class']
    
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    
    # Split data into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Train set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    print(f"Train fraud percentage: {y_train.mean() * 100:.4f}%")
    print(f"Test fraud percentage: {y_test.mean() * 100:.4f}%")
    
    return X_train, X_test, y_train, y_test

def handle_class_imbalance(X_train, y_train):
    """Handle class imbalance using SMOTE."""
    print("\nStep 4: Handling class imbalance with SMOTE...")
    
    print(f"Before SMOTE - Class distribution:")
    print(f"  Class 0 (Non-fraud): {(y_train == 0).sum()}")
    print(f"  Class 1 (Fraud): {(y_train == 1).sum()}")
    
    # Apply SMOTE
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    
    print(f"After SMOTE - Class distribution:")
    print(f"  Class 0 (Non-fraud): {(y_train_resampled == 0).sum()}")
    print(f"  Class 1 (Fraud): {(y_train_resampled == 1).sum()}")
    
    return X_train_resampled, y_train_resampled

def train_random_forest(X_train, y_train):
    """Train Random Forest Classifier."""
    print("\nStep 5: Training Random Forest Classifier...")
    
    # Initialize Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        class_weight='balanced',
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2
    )
    
    # Train the model
    rf_model.fit(X_train, y_train)
    print("Random Forest training completed.")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop 10 most important features:")
    print(feature_importance.head(10).to_string(index=False))
    
    return rf_model

def evaluate_model(model, X_test, y_test):
    """Evaluate the trained model."""
    print("\nStep 6: Evaluating model performance...")
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    # Print metrics
    print("Model Performance Metrics:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1 Score:  {f1:.4f}")
    print(f"  ROC-AUC:   {roc_auc:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(f"  True Negatives:  {cm[0, 0]}")
    print(f"  False Positives: {cm[0, 1]}")
    print(f"  False Negatives: {cm[1, 0]}")
    print(f"  True Positives:  {cm[1, 1]}")
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Non-Fraud', 'Fraud']))
    
    return y_pred, y_pred_proba

def save_results(model, df, X_test, y_test, y_pred, y_pred_proba):
    """Save model, predictions, and cleaned data."""
    print("\nStep 7: Saving results...")
    
    # Save trained model
    model_path = 'models/fraud_model.pkl'
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")
    
    # Save predictions
    predictions_df = pd.DataFrame({
        'actual': y_test.values,
        'predicted': y_pred,
        'fraud_probability': y_pred_proba
    })
    
    # Add index to match with original test data
    predictions_df.index = y_test.index
    
    predictions_path = 'data/predictions.csv'
    predictions_df.to_csv(predictions_path, index=False)
    print(f"Predictions saved to {predictions_path}")
    
    # Save cleaned dataset with engineered features
    cleaned_data_path = 'data/transactions_clean.csv'
    df.to_csv(cleaned_data_path, index=False)
    print(f"Cleaned dataset saved to {cleaned_data_path}")
    
    # Print sample predictions
    print("\nSample predictions (first 10):")
    print(predictions_df.head(10).to_string(index=False))

def plot_feature_importance(model, X_train):
    """Plot feature importance."""
    print("\nStep 8: Generating feature importance plot...")
    
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    plt.figure(figsize=(12, 8))
    sns.barplot(x='importance', y='feature', data=feature_importance.head(20))
    plt.title('Top 20 Feature Importance - Random Forest')
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.tight_layout()
    
    plot_path = 'models/feature_importance.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Feature importance plot saved to {plot_path}")
    plt.close()

def main():
    """Main function to execute the entire pipeline."""
    print("=" * 60)
    print("CREDIT CARD FRAUD DETECTION - MODEL TRAINING")
    print("DAA College Project - Design and Analysis of Algorithms")
    print("=" * 60)
    
    # Step 1: Load data
    df = load_and_explore_data()
    if df is None:
        return
    
    # Step 2: Engineer features
    df = engineer_features(df)
    
    # Step 3: Prepare data
    X_train, X_test, y_train, y_test = prepare_data(df)
    
    # Step 4: Handle class imbalance
    X_train_resampled, y_train_resampled = handle_class_imbalance(X_train, y_train)
    
    # Step 5: Train model
    model = train_random_forest(X_train_resampled, y_train_resampled)
    
    # Step 6: Evaluate model
    y_pred, y_pred_proba = evaluate_model(model, X_test, y_test)
    
    # Step 7: Save results
    save_results(model, df, X_test, y_test, y_pred, y_pred_proba)
    
    # Step 8: Plot feature importance
    plot_feature_importance(model, X_train_resampled)
    
    print("\n" + "=" * 60)
    print("MODEL TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print("\nFiles created:")
    print("  1. models/fraud_model.pkl - Trained Random Forest model")
    print("  2. data/predictions.csv - Test predictions with probabilities")
    print("  3. data/transactions_clean.csv - Cleaned dataset with engineered features")
    print("  4. models/feature_importance.png - Feature importance visualization")
    print("\nNext steps:")
    print("  1. Use the trained model for fraud detection in new transactions")
    print("  2. Analyze predictions.csv for model performance insights")
    print("  3. Use transactions_clean.csv for further algorithm analysis")

if __name__ == "__main__":
    main()