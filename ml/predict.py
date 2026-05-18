"""
Credit Card Fraud Detection Prediction Script
DAA College Project - Design and Analysis of Algorithms
"""

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

def load_model():
    """Load the trained fraud detection model."""
    print("Loading trained model...")
    try:
        model = joblib.load('models/fraud_model.pkl')
        print("Model loaded successfully.")
        return model
    except FileNotFoundError:
        print("Error: models/fraud_model.pkl not found.")
        print("Please run train_model.py first to train and save the model.")
        return None

def engineer_features_for_prediction(df):
    """Engineer features for new transaction data."""
    print("Engineering features for prediction...")
    
    # Check if Time column exists
    if 'Time' in df.columns:
        # Create hour_of_day from Time (assuming Time is in seconds)
        df['hour_of_day'] = (df['Time'] // 3600) % 24
        
        # Create is_night feature (1 if hour < 4)
        df['is_night'] = (df['hour_of_day'] < 4).astype(int)
        
        # Drop the original Time column
        df = df.drop(['Time'], axis=1)
        print("Created time-based features.")
    
    # Check if Amount column exists
    if 'Amount' in df.columns:
        # Create amount_log (log of Amount + 1 to avoid log(0))
        df['amount_log'] = np.log1p(df['Amount'])
        
        # Load the mean and std from training for standardization
        # Note: In production, you should save these values during training
        try:
            # Try to load saved statistics
            stats = joblib.load('models/data_statistics.pkl')
            amount_mean = stats['amount_mean']
            amount_std = stats['amount_std']
        except:
            # Use current data statistics if saved ones not available
            amount_mean = df['Amount'].mean()
            amount_std = df['Amount'].std()
        
        df['amount_zscore'] = (df['Amount'] - amount_mean) / amount_std
        print("Created amount-based features.")
    
    return df

def predict_fraud(model, transaction_data):
    """Predict fraud for new transaction data."""
    print("Making fraud predictions...")
    
    # Make predictions
    predictions = model.predict(transaction_data)
    probabilities = model.predict_proba(transaction_data)[:, 1]
    
    # Create results dataframe
    results = pd.DataFrame({
        'fraud_prediction': predictions,
        'fraud_probability': probabilities
    })
    
    # Add risk level based on probability
    results['risk_level'] = pd.cut(
        results['fraud_probability'],
        bins=[0, 0.3, 0.7, 1.0],
        labels=['Low', 'Medium', 'High']
    )
    
    return results

def predict_single_transaction(model, transaction_dict):
    """Predict fraud for a single transaction."""
    print("Processing single transaction...")
    
    # Convert to dataframe
    transaction_df = pd.DataFrame([transaction_dict])
    
    # Engineer features
    transaction_df = engineer_features_for_prediction(transaction_df)
    
    # Ensure all required features are present
    # Load feature names from training
    try:
        feature_names = joblib.load('models/feature_names.pkl')
        # Add missing features with default values
        for feature in feature_names:
            if feature not in transaction_df.columns:
                transaction_df[feature] = 0
        # Reorder columns
        transaction_df = transaction_df[feature_names]
    except:
        print("Warning: Could not load feature names. Using available features.")
    
    # Make prediction
    prediction = model.predict(transaction_df)[0]
    probability = model.predict_proba(transaction_df)[0, 1]
    
    return {
        'fraud_prediction': int(prediction),
        'fraud_probability': float(probability),
        'risk_level': 'High' if probability > 0.7 else 'Medium' if probability > 0.3 else 'Low'
    }

def batch_predict_from_csv(input_csv, output_csv):
    """Batch predict fraud from CSV file."""
    print(f"Batch prediction from {input_csv}...")
    
    # Load model
    model = load_model()
    if model is None:
        return
    
    # Load data
    try:
        data = pd.read_csv(input_csv)
        print(f"Loaded {len(data)} transactions from {input_csv}")
    except FileNotFoundError:
        print(f"Error: {input_csv} not found.")
        return
    
    # Engineer features
    data_processed = engineer_features_for_prediction(data.copy())
    
    # Make predictions
    results = predict_fraud(model, data_processed)
    
    # Combine with original data
    final_results = pd.concat([data, results], axis=1)
    
    # Save results
    final_results.to_csv(output_csv, index=False)
    print(f"Predictions saved to {output_csv}")
    
    # Print summary
    fraud_count = results['fraud_prediction'].sum()
    print(f"\nPrediction Summary:")
    print(f"  Total transactions: {len(results)}")
    print(f"  Fraud predictions: {fraud_count} ({fraud_count/len(results)*100:.2f}%)")
    print(f"  Risk level distribution:")
    print(f"    Low risk: {(results['risk_level'] == 'Low').sum()}")
    print(f"    Medium risk: {(results['risk_level'] == 'Medium').sum()}")
    print(f"    High risk: {(results['risk_level'] == 'High').sum()}")
    
    return final_results

def main():
    """Main function for prediction script."""
    print("=" * 60)
    print("CREDIT CARD FRAUD DETECTION - PREDICTION")
    print("DAA College Project - Design and Analysis of Algorithms")
    print("=" * 60)
    
    # Load model
    model = load_model()
    if model is None:
        return
    
    print("\nPrediction Options:")
    print("1. Batch predict from CSV file")
    print("2. Predict single transaction")
    print("3. Use sample transaction")
    
    choice = input("\nEnter choice (1, 2, or 3): ").strip()
    
    if choice == '1':
        # Batch prediction
        input_file = input("Enter input CSV file path: ").strip()
        output_file = input("Enter output CSV file path: ").strip()
        batch_predict_from_csv(input_file, output_file)
    
    elif choice == '2':
        # Single transaction prediction
        print("\nEnter transaction details:")
        
        # Get transaction details
        transaction = {}
        transaction['Time'] = float(input("Time (seconds): "))
        
        # Get V1-V28 features
        for i in range(1, 29):
            transaction[f'V{i}'] = float(input(f"V{i}: "))
        
        transaction['Amount'] = float(input("Amount: "))
        transaction['Class'] = 0  # Placeholder for prediction
        
        # Make prediction
        result = predict_single_transaction(model, transaction)
        
        print("\nPrediction Result:")
        print(f"  Fraud Prediction: {'FRAUD' if result['fraud_prediction'] == 1 else 'NOT FRAUD'}")
        print(f"  Fraud Probability: {result['fraud_probability']:.4f}")
        print(f"  Risk Level: {result['risk_level']}")
    
    elif choice == '3':
        # Sample transaction
        print("\nUsing sample transaction...")
        
        # Sample transaction (non-fraud example)
        sample_transaction = {
            'Time': 406.0,
            'V1': -1.359807, 'V2': -0.072781, 'V3': 2.536347, 'V4': 1.378155,
            'V5': -0.338321, 'V6': 0.462388, 'V7': 0.239599, 'V8': 0.098698,
            'V9': 0.363787, 'V10': 0.090794, 'V11': -0.551600, 'V12': -0.617801,
            'V13': -0.991390, 'V14': -0.311169, 'V15': 1.468177, 'V16': -0.470401,
            'V17': 0.207971, 'V18': 0.025791, 'V19': 0.403993, 'V20': 0.251412,
            'V21': -0.018307, 'V22': 0.277838, 'V23': -0.110474, 'V24': 0.066928,
            'V25': 0.128539, 'V26': -0.189115, 'V27': 0.133558, 'V28': -0.021053,
            'Amount': 149.62,
            'Class': 0
        }
        
        # Make prediction
        result = predict_single_transaction(model, sample_transaction)
        
        print("\nSample Transaction Prediction:")
        print(f"  Fraud Prediction: {'FRAUD' if result['fraud_prediction'] == 1 else 'NOT FRAUD'}")
        print(f"  Fraud Probability: {result['fraud_probability']:.4f}")
        print(f"  Risk Level: {result['risk_level']}")
    
    else:
        print("Invalid choice. Please run again with valid option.")

if __name__ == "__main__":
    main()