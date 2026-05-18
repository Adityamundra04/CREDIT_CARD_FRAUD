"""
Dynamic Programming for Fraud Detection with Threshold Optimization
DAA College Project - Design and Analysis of Algorithms
"""

import pandas as pd
import numpy as np
from typing import List, Tuple, Dict
import matplotlib.pyplot as plt

def optimal_threshold_dp(predictions_df: pd.DataFrame, 
                        cost_fp: float = 10.0, 
                        cost_fn: float = 100.0) -> Dict:
    """
    Find optimal fraud detection threshold using dynamic programming.
    
    Args:
        predictions_df: DataFrame with 'fraud_probability' and 'actual' columns
        cost_fp: Cost of false positive (blocking legitimate transaction)
        cost_fn: Cost of false negative (missing fraud)
    
    Returns:
        Dictionary with optimal threshold and cost analysis
    """
    print("Running Dynamic Programming for Optimal Threshold...")
    
    # Sort predictions by probability
    sorted_df = predictions_df.sort_values('fraud_probability', ascending=False)
    probabilities = sorted_df['fraud_probability'].values
    actuals = sorted_df['actual'].values
    
    n = len(probabilities)
    
    # DP arrays
    dp_cost = np.zeros(n + 1)  # Minimum cost up to i
    dp_threshold = np.zeros(n + 1)  # Optimal threshold up to i
    fp_counts = np.zeros(n + 1)  # False positives up to i
    fn_counts = np.zeros(n + 1)  # False negatives up to i
    
    # Initialize
    dp_cost[0] = cost_fn * np.sum(actuals)  # All predicted as non-fraud
    dp_threshold[0] = 1.0  # Threshold above max probability
    fp_counts[0] = 0
    fn_counts[0] = np.sum(actuals)
    
    # Dynamic programming
    for i in range(1, n + 1):
        # Option 1: Keep current threshold
        cost1 = dp_cost[i-1]
        
        # Option 2: Set threshold at current probability
        # Predict fraud for first i transactions
        predicted_fraud = np.zeros(n, dtype=bool)
        predicted_fraud[:i] = True
        
        # Calculate confusion matrix
        tp = np.sum((predicted_fraud == 1) & (actuals == 1))
        fp = np.sum((predicted_fraud == 1) & (actuals == 0))
        fn = np.sum((predicted_fraud == 0) & (actuals == 1))
        
        cost2 = fp * cost_fp + fn * cost_fn
        
        # Choose minimum cost
        if cost2 < cost1:
            dp_cost[i] = cost2
            dp_threshold[i] = probabilities[i-1] if i > 0 else 1.0
            fp_counts[i] = fp
            fn_counts[i] = fn
        else:
            dp_cost[i] = cost1
            dp_threshold[i] = dp_threshold[i-1]
            fp_counts[i] = fp_counts[i-1]
            fn_counts[i] = fn_counts[i-1]
    
    # Find optimal threshold
    optimal_idx = np.argmin(dp_cost)
    optimal_threshold = dp_threshold[optimal_idx]
    optimal_cost = dp_cost[optimal_idx]
    optimal_fp = fp_counts[optimal_idx]
    optimal_fn = fn_counts[optimal_idx]
    
    # Calculate metrics at optimal threshold
    predicted = (probabilities >= optimal_threshold).astype(int)
    accuracy = np.mean(predicted == actuals)
    precision = np.sum((predicted == 1) & (actuals == 1)) / max(np.sum(predicted == 1), 1)
    recall = np.sum((predicted == 1) & (actuals == 1)) / max(np.sum(actuals == 1), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-10)
    
    result = {
        'optimal_threshold': optimal_threshold,
        'optimal_cost': optimal_cost,
        'false_positives': int(optimal_fp),
        'false_negatives': int(optimal_fn),
        'true_positives': int(np.sum(actuals) - optimal_fn),
        'true_negatives': int(len(actuals) - np.sum(actuals) - optimal_fp),
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'cost_fp': cost_fp,
        'cost_fn': cost_fn
    }
    
    return result

def threshold_sweep_analysis(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze performance at different threshold levels.
    
    Args:
        predictions_df: DataFrame with predictions
    
    Returns:
        DataFrame with metrics at different thresholds
    """
    print("Performing threshold sweep analysis...")
    
    thresholds = np.arange(0, 1.01, 0.01)
    results = []
    
    for threshold in thresholds:
        predicted = (predictions_df['fraud_probability'] >= threshold).astype(int)
        actual = predictions_df['actual']
        
        # Calculate metrics
        tp = np.sum((predicted == 1) & (actual == 1))
        fp = np.sum((predicted == 1) & (actual == 0))
        fn = np.sum((predicted == 0) & (actual == 1))
        tn = np.sum((predicted == 0) & (actual == 0))
        
        accuracy = (tp + tn) / len(predictions_df)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-10)
        
        results.append({
            'threshold': threshold,
            'tp': tp,
            'fp': fp,
            'fn': fn,
            'tn': tn,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        })
    
    return pd.DataFrame(results)

def plot_threshold_analysis(results_df: pd.DataFrame, optimal_threshold: float):
    """
    Plot threshold analysis results.
    
    Args:
        results_df: DataFrame from threshold_sweep_analysis
        optimal_threshold: Optimal threshold from DP
    """
    print("Generating threshold analysis plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot 1: Accuracy, Precision, Recall, F1
    axes[0, 0].plot(results_df['threshold'], results_df['accuracy'], label='Accuracy', linewidth=2)
    axes[0, 0].plot(results_df['threshold'], results_df['precision'], label='Precision', linewidth=2)
    axes[0, 0].plot(results_df['threshold'], results_df['recall'], label='Recall', linewidth=2)
    axes[0, 0].plot(results_df['threshold'], results_df['f1_score'], label='F1 Score', linewidth=2)
    axes[0, 0].axvline(x=optimal_threshold, color='red', linestyle='--', 
                      label=f'Optimal Threshold: {optimal_threshold:.3f}')
    axes[0, 0].set_xlabel('Threshold')
    axes[0, 0].set_ylabel('Score')
    axes[0, 0].set_title('Model Metrics vs Threshold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Confusion matrix elements
    axes[0, 1].plot(results_df['threshold'], results_df['tp'], label='True Positives', linewidth=2)
    axes[0, 1].plot(results_df['threshold'], results_df['fp'], label='False Positives', linewidth=2)
    axes[0, 1].plot(results_df['threshold'], results_df['fn'], label='False Negatives', linewidth=2)
    axes[0, 1].plot(results_df['threshold'], results_df['tn'], label='True Negatives', linewidth=2)
    axes[0, 1].axvline(x=optimal_threshold, color='red', linestyle='--')
    axes[0, 1].set_xlabel('Threshold')
    axes[0, 1].set_ylabel('Count')
    axes[0, 1].set_title('Confusion Matrix Elements vs Threshold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Precision-Recall curve
    axes[1, 0].plot(results_df['recall'], results_df['precision'], linewidth=2)
    axes[1, 0].scatter(results_df.loc[results_df['threshold'] == optimal_threshold, 'recall'].values[0],
                      results_df.loc[results_df['threshold'] == optimal_threshold, 'precision'].values[0],
                      color='red', s=100, zorder=5, label=f'Optimal Threshold')
    axes[1, 0].set_xlabel('Recall')
    axes[1, 0].set_ylabel('Precision')
    axes[1, 0].set_title('Precision-Recall Curve')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: F1 Score vs Threshold
    axes[1, 1].plot(results_df['threshold'], results_df['f1_score'], linewidth=2)
    axes[1, 1].axvline(x=optimal_threshold, color='red', linestyle='--')
    axes[1, 1].scatter(optimal_threshold,
                      results_df.loc[results_df['threshold'] == optimal_threshold, 'f1_score'].values[0],
                      color='red', s=100, zorder=5, label=f'Max F1: {results_df["f1_score"].max():.3f}')
    axes[1, 1].set_xlabel('Threshold')
    axes[1, 1].set_ylabel('F1 Score')
    axes[1, 1].set_title('F1 Score vs Threshold')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('algorithms/threshold_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Threshold analysis plots saved to algorithms/threshold_analysis.png")

def cost_benefit_analysis(predictions_df: pd.DataFrame, 
                         cost_fp_range: List[float] = [1, 5, 10, 20, 50],
                         cost_fn_range: List[float] = [50, 100, 200, 500, 1000]) -> pd.DataFrame:
    """
    Analyze how optimal threshold changes with different cost assumptions.
    
    Args:
        predictions_df: DataFrame with predictions
        cost_fp_range: Range of false positive costs to test
        cost_fn_range: Range of false negative costs to test
    
    Returns:
        DataFrame with optimal thresholds for each cost combination
    """
    print("Performing cost-benefit analysis...")
    
    results = []
    
    for cost_fp in cost_fp_range:
        for cost_fn in cost_fn_range:
            dp_result = optimal_threshold_dp(predictions_df, cost_fp, cost_fn)
            
            results.append({
                'cost_fp': cost_fp,
                'cost_fn': cost_fn,
                'cost_ratio': cost_fn / cost_fp,
                'optimal_threshold': dp_result['optimal_threshold'],
                'total_cost': dp_result['optimal_cost'],
                'false_positives': dp_result['false_positives'],
                'false_negatives': dp_result['false_negatives'],
                'f1_score': dp_result['f1_score']
            })
    
    return pd.DataFrame(results)

def main():
    """Main function for DP threshold optimization."""
    print("=" * 60)
    print("DYNAMIC PROGRAMMING FOR THRESHOLD OPTIMIZATION")
    print("DAA College Project - Design and Analysis of Algorithms")
    print("=" * 60)
    
    # Load predictions
    try:
        predictions_df = pd.read_csv('data/predictions.csv')
        print(f"Loaded {len(predictions_df)} predictions from data/predictions.csv")
    except FileNotFoundError:
        print("Error: data/predictions.csv not found.")
        print("Please run train_model.py first to generate predictions.")
        return
    
    # Run DP for optimal threshold
    print("\n1. Finding optimal threshold with DP...")
    dp_result = optimal_threshold_dp(predictions_df, cost_fp=10, cost_fn=100)
    
    print("\nOptimal Threshold Results:")
    print(f"  Optimal Threshold: {dp_result['optimal_threshold']:.4f}")
    print(f"  Total Cost: ${dp_result['optimal_cost']:.2f}")
    print(f"  False Positives: {dp_result['false_positives']}")
    print(f"  False Negatives: {dp_result['false_negatives']}")
    print(f"  True Positives: {dp_result['true_positives']}")
    print(f"  True Negatives: {dp_result['true_negatives']}")
    print(f"  Accuracy: {dp_result['accuracy']:.4f}")
    print(f"  Precision: {dp_result['precision']:.4f}")
    print(f"  Recall: {dp_result['recall']:.4f}")
    print(f"  F1 Score: {dp_result['f1_score']:.4f}")
    
    # Perform threshold sweep analysis
    print("\n2. Performing threshold sweep analysis...")
    sweep_results = threshold_sweep_analysis(predictions_df)
    
    # Plot results
    plot_threshold_analysis(sweep_results, dp_result['optimal_threshold'])
    
    # Cost-benefit analysis
    print("\n3. Performing cost-benefit analysis...")
    cost_results = cost_benefit_analysis(predictions_df)
    
    # Save results
    cost_results.to_csv('algorithms/cost_benefit_analysis.csv', index=False)
    print("Cost-benefit analysis saved to algorithms/cost_benefit_analysis.csv")
    
    # Print cost-benefit summary
    print("\nCost-Benefit Analysis Summary:")
    print("Cost Ratio (FN/FP) vs Optimal Threshold:")
    for _, row in cost_results.iterrows():
        print(f"  Ratio {row['cost_ratio']:.1f}:1 -> Threshold {row['optimal_threshold']:.3f} "
              f"(FP: {row['false_positives']}, FN: {row['false_negatives']})")
    
    print("\n" + "=" * 60)
    print("THRESHOLD OPTIMIZATION COMPLETED!")
    print("=" * 60)
    print("\nFiles created:")
    print("  1. algorithms/threshold_analysis.png - Threshold analysis plots")
    print("  2. algorithms/cost_benefit_analysis.csv - Cost-benefit analysis results")
    print("\nKey Insights:")
    print(f"  1. Optimal threshold: {dp_result['optimal_threshold']:.3f}")
    print(f"  2. At this threshold: {dp_result['false_positives']} FPs, {dp_result['false_negatives']} FNs")
    print(f"  3. F1 Score: {dp_result['f1_score']:.3f}")
    print(f"  4. Cost ratio significantly affects optimal threshold")

if __name__ == "__main__":
    main()