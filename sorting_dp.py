"""
Sorting and Dynamic Programming for Fraud Detection
Implements merge sort from scratch and DP-based threshold optimization.
"""

import pandas as pd
from typing import List, Dict, Tuple


def merge_sort(arr: List[Dict], key: str) -> List[Dict]:
    """
    Merge sort implementation from scratch to sort list of dicts by key in descending order.
    
    Does NOT use Python's sorted() or list.sort().
    Implements both divide and merge steps explicitly.
    
    Args:
        arr: List of dictionaries to sort
        key: Dictionary key to sort by (descending order)
    
    Returns:
        Sorted list of dictionaries in descending order by key
    
    Time Complexity: O(n log n) - guaranteed, even in worst case
    Space Complexity: O(n) - for temporary arrays during merge
    
    Algorithm:
    1. DIVIDE: Recursively split array into halves until single elements
    2. MERGE: Combine sorted subarrays, comparing by key in descending order
    """
    
    # Base case: arrays with 0 or 1 element are already sorted
    if len(arr) <= 1:
        return arr
    
    # DIVIDE STEP: Split array into two halves
    mid = len(arr) // 2
    left_half = arr[:mid]
    right_half = arr[mid:]
    
    # Recursively sort both halves
    left_sorted = merge_sort(left_half, key)
    right_sorted = merge_sort(right_half, key)
    
    # MERGE STEP: Combine sorted halves
    return _merge(left_sorted, right_sorted, key)


def _merge(left: List[Dict], right: List[Dict], key: str) -> List[Dict]:
    """
    Helper function to merge two sorted lists of dicts in descending order.
    
    Args:
        left: First sorted list
        right: Second sorted list
        key: Key to compare by
    
    Returns:
        Merged sorted list in descending order
    """
    result = []
    i = 0  # Pointer for left array
    j = 0  # Pointer for right array
    
    # Compare elements from both arrays and add larger one (descending)
    while i < len(left) and j < len(right):
        # For descending order: if left[i] >= right[j], take from left
        if left[i][key] >= right[j][key]:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1
    
    # Add remaining elements from left (if any)
    while i < len(left):
        result.append(left[i])
        i += 1
    
    # Add remaining elements from right (if any)
    while j < len(right):
        result.append(right[j])
        j += 1
    
    return result


def top_risky_transactions(predictions_df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """
    Find the top n highest-risk transactions using merge_sort (not Python's sort).
    
    Args:
        predictions_df: DataFrame with columns: actual, predicted, fraud_probability
        n: Number of top transactions to return
    
    Returns:
        DataFrame with top n transactions sorted by fraud_probability descending
    """
    
    print("\n" + "="*80)
    print(f"TOP {n} HIGHEST-RISK TRANSACTIONS")
    print("="*80)
    
    # Convert DataFrame to list of dicts for merge_sort
    transactions = predictions_df.to_dict('records')
    
    # Sort using our merge_sort implementation (not Python's sort)
    sorted_transactions = merge_sort(transactions, 'fraud_probability')
    
    # Get top n
    top_n = sorted_transactions[:n]
    
    # Convert back to DataFrame for nice display
    top_df = pd.DataFrame(top_n)
    
    # Print formatted table
    print("\nTransaction Index | Actual | Predicted | Fraud Probability")
    print("-" * 65)
    for idx, row in enumerate(top_df.itertuples(), 1):
        actual = "FRAUD" if row.actual == 1 else "LEGIT"
        predicted = "FRAUD" if row.predicted == 1 else "LEGIT"
        print(f"{idx:17d} | {actual:6s} | {predicted:9s} | {row.fraud_probability:17.6f}")
    
    print("\n" + "="*80)
    
    return top_df


def dp_optimal_threshold(fraud_probs: List[float], actual_labels: List[int]) -> Tuple[float, float, List[Dict]]:
    """
    Dynamic Programming solution to find optimal fraud detection threshold.
    
    Builds a DP table computing precision, recall, and F1 score for each threshold.
    The optimal threshold is the one with the highest F1 score.
    
    OVERLAPPING SUBPROBLEMS:
    - For each threshold, we need to compute TP, FP, FN, TN
    - These metrics are computed independently for each threshold
    - While not strictly "overlapping" in the DP sense, we build a table of all
      threshold evaluations, which is the DP approach to threshold optimization
    
    OPTIMAL SUBSTRUCTURE:
    - The best threshold is determined by the best F1 score
    - F1 = 2 * (precision * recall) / (precision + recall)
    - Each threshold's F1 is independent and can be evaluated separately
    - The global optimum is the maximum F1 across all thresholds
    
    Args:
        fraud_probs: List of fraud probabilities (0-1)
        actual_labels: List of actual labels (0 or 1)
    
    Returns:
        optimal_threshold: Best threshold value
        best_f1: Highest F1 score achieved
        dp_table: List of dicts with threshold, precision, recall, F1, TP, FP, FN, TN
    
    Time Complexity: O(k * n) where k = number of thresholds, n = number of samples
    Space Complexity: O(k) for storing DP table
    """
    
    print("\n" + "="*80)
    print("DYNAMIC PROGRAMMING: OPTIMAL THRESHOLD SELECTION")
    print("="*80)
    print("\nBuilding DP table for threshold optimization...")
    print("Evaluating thresholds from 0.05 to 0.95 in steps of 0.05\n")
    
    # DP Table: stores results for each threshold
    dp_table = []
    
    # Thresholds to evaluate
    thresholds = [round(i * 0.05, 2) for i in range(1, 20)]  # 0.05 to 0.95
    
    best_f1 = 0
    optimal_threshold = 0.5
    
    # For each threshold, compute metrics
    for threshold in thresholds:
        # Compute predictions based on threshold
        predicted = [1 if prob >= threshold else 0 for prob in fraud_probs]
        
        # Compute confusion matrix
        tp = sum(1 for i in range(len(actual_labels)) if predicted[i] == 1 and actual_labels[i] == 1)
        fp = sum(1 for i in range(len(actual_labels)) if predicted[i] == 1 and actual_labels[i] == 0)
        fn = sum(1 for i in range(len(actual_labels)) if predicted[i] == 0 and actual_labels[i] == 1)
        tn = sum(1 for i in range(len(actual_labels)) if predicted[i] == 0 and actual_labels[i] == 0)
        
        # Compute metrics
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        # Store in DP table
        dp_table.append({
            'threshold': threshold,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'tp': tp,
            'fp': fp,
            'fn': fn,
            'tn': tn
        })
        
        # Track best F1
        if f1 > best_f1:
            best_f1 = f1
            optimal_threshold = threshold
    
    # Print DP table
    print("THRESHOLD | PRECISION | RECALL | F1 SCORE | TP | FP | FN | TN")
    print("-" * 75)
    
    for row in dp_table:
        marker = " ← OPTIMAL" if row['threshold'] == optimal_threshold else ""
        print(f"{row['threshold']:9.2f} | {row['precision']:9.4f} | {row['recall']:6.4f} | "
              f"{row['f1']:8.4f} | {row['tp']:4d} | {row['fp']:4d} | {row['fn']:4d} | {row['tn']:4d}{marker}")
    
    print("\n" + "="*80)
    print(f"OPTIMAL THRESHOLD: {optimal_threshold:.2f}")
    print(f"BEST F1 SCORE: {best_f1:.4f}")
    print("="*80)
    
    return optimal_threshold, best_f1, dp_table


def main():
    """Load predictions and run all functions."""
    
    print("\n" + "="*80)
    print("FRAUD DETECTION: SORTING & DYNAMIC PROGRAMMING ANALYSIS")
    print("="*80)
    
    # Load predictions
    print("\nLoading predictions from data/predictions.csv...")
    predictions_df = pd.read_csv('data/predictions.csv')
    
    print(f"✓ Loaded {len(predictions_df)} predictions")
    print(f"  Columns: {predictions_df.columns.tolist()}")
    print(f"  Fraud cases: {predictions_df['actual'].sum()}")
    print(f"  Fraud probability range: [{predictions_df['fraud_probability'].min():.4f}, "
          f"{predictions_df['fraud_probability'].max():.4f}]")
    
    # FUNCTION 1: Top risky transactions using merge_sort
    print("\n" + "="*80)
    print("FUNCTION 1: MERGE SORT - TOP RISKY TRANSACTIONS")
    print("="*80)
    top_risky = top_risky_transactions(predictions_df, n=15)
    
    # FUNCTION 2: DP optimal threshold
    print("\n" + "="*80)
    print("FUNCTION 2: DYNAMIC PROGRAMMING - OPTIMAL THRESHOLD")
    print("="*80)
    fraud_probs = predictions_df['fraud_probability'].tolist()
    actual_labels = predictions_df['actual'].tolist()
    
    optimal_threshold, best_f1, dp_table = dp_optimal_threshold(fraud_probs, actual_labels)
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"\n✓ Merge Sort: Successfully sorted {len(predictions_df)} transactions")
    print(f"  Top transaction fraud probability: {top_risky.iloc[0]['fraud_probability']:.6f}")
    print(f"  Actual label: {top_risky.iloc[0]['actual']}")
    
    print(f"\n✓ DP Threshold Optimization: Found optimal threshold")
    print(f"  Optimal threshold: {optimal_threshold:.2f}")
    print(f"  Best F1 score: {best_f1:.4f}")
    
    # Apply optimal threshold and show results
    predictions_with_threshold = predictions_df.copy()
    predictions_with_threshold['predicted_optimal'] = (
        predictions_with_threshold['fraud_probability'] >= optimal_threshold
    ).astype(int)
    
    # Compute final metrics
    tp = ((predictions_with_threshold['predicted_optimal'] == 1) & 
          (predictions_with_threshold['actual'] == 1)).sum()
    fp = ((predictions_with_threshold['predicted_optimal'] == 1) & 
          (predictions_with_threshold['actual'] == 0)).sum()
    fn = ((predictions_with_threshold['predicted_optimal'] == 0) & 
          (predictions_with_threshold['actual'] == 1)).sum()
    tn = ((predictions_with_threshold['predicted_optimal'] == 0) & 
          (predictions_with_threshold['actual'] == 0)).sum()
    
    final_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    final_recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    final_f1 = 2 * (final_precision * final_recall) / (final_precision + final_recall) if (final_precision + final_recall) > 0 else 0
    
    print(f"\n✓ Final Metrics with Optimal Threshold ({optimal_threshold:.2f}):")
    print(f"  Precision: {final_precision:.4f}")
    print(f"  Recall: {final_recall:.4f}")
    print(f"  F1 Score: {final_f1:.4f}")
    print(f"  True Positives: {tp}")
    print(f"  False Positives: {fp}")
    print(f"  False Negatives: {fn}")
    print(f"  True Negatives: {tn}")
    
    print("\n" + "="*80)
    print("Analysis complete!")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
