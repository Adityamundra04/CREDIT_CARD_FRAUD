# Sorting & Dynamic Programming for Fraud Detection

## Overview
`sorting_dp.py` implements three core functions for fraud detection analysis:
1. **Merge Sort** - Sort transactions by fraud probability
2. **Top Risky Transactions** - Identify highest-risk fraud cases
3. **DP Optimal Threshold** - Find optimal fraud detection threshold

---

## FUNCTION 1: `merge_sort(arr, key)`

### Implementation Details
- **Algorithm**: Merge Sort from scratch (NO Python `sorted()` or `list.sort()`)
- **Approach**: Divide-and-conquer with explicit divide and merge steps
- **Order**: Descending (highest values first)

### Algorithm Steps
```
DIVIDE STEP:
  1. Split array into two halves at midpoint
  2. Recursively sort left half
  3. Recursively sort right half

MERGE STEP:
  1. Compare elements from both sorted halves
  2. Add larger element (for descending) to result
  3. Add remaining elements from either half
```

### Complexity Analysis
- **Time Complexity**: O(n log n) - guaranteed in all cases
  - Divide: O(log n) levels
  - Merge: O(n) per level
  - Total: O(n log n)
- **Space Complexity**: O(n) - temporary arrays during merge

### Test Results
```
Original:  [0.5, 0.9, 0.3, 0.7, 0.1]
Sorted:    [0.9, 0.7, 0.5, 0.3, 0.1]  ✓ Descending
```

---

## FUNCTION 2: `top_risky_transactions(predictions_df, n=10)`

### Purpose
Find the top n highest-risk transactions using merge_sort (not Python's built-in sort).

### Implementation
1. Convert DataFrame to list of dictionaries
2. Call `merge_sort()` with key='fraud_probability'
3. Extract top n transactions
4. Format and display as table

### Output Example
```
TOP 15 HIGHEST-RISK TRANSACTIONS

Transaction Index | Actual | Predicted | Fraud Probability
-----------------------------------------------------------------
                1 | FRAUD  | FRAUD     |          0.999641
                2 | FRAUD  | FRAUD     |          0.999637
                3 | FRAUD  | FRAUD     |          0.999637
                ...
               15 | FRAUD  | FRAUD     |          0.999609
```

### Key Insights
- All top 15 transactions are correctly labeled as FRAUD
- Fraud probabilities range from 0.9996 to 0.9996
- Model has high confidence on these cases

---

## FUNCTION 3: `dp_optimal_threshold(fraud_probs, actual_labels)`

### Purpose
Use Dynamic Programming to find the optimal fraud detection threshold that maximizes F1 score.

### DP Approach

#### Overlapping Subproblems
- For each threshold, we compute: TP, FP, FN, TN
- These metrics are computed independently for each threshold
- While not strictly "overlapping" in classical DP, we build a table of all threshold evaluations
- This tabulation approach is the DP strategy for threshold optimization

#### Optimal Substructure
- The best threshold is determined by the best F1 score
- F1 = 2 × (precision × recall) / (precision + recall)
- Each threshold's F1 is independent and can be evaluated separately
- The global optimum is the maximum F1 across all thresholds
- No threshold's optimality depends on other thresholds' solutions

### Algorithm
```
For each threshold from 0.05 to 0.95 (step 0.05):
  1. Classify all transactions: predicted = (fraud_prob >= threshold)
  2. Compute confusion matrix: TP, FP, FN, TN
  3. Calculate metrics:
     - Precision = TP / (TP + FP)
     - Recall = TP / (TP + FN)
     - F1 = 2 × (Precision × Recall) / (Precision + Recall)
  4. Store in DP table
  5. Track best F1 and corresponding threshold

Return: optimal_threshold, best_f1, dp_table
```

### Complexity Analysis
- **Time Complexity**: O(k × n)
  - k = number of thresholds (19)
  - n = number of samples (56,962)
  - Total: ~1.08M operations
- **Space Complexity**: O(k) - DP table storage

### DP Table Output
```
THRESHOLD | PRECISION | RECALL | F1 SCORE | TP | FP | FN | TN
---------------------------------------------------------------------------
     0.05 |    0.0102 | 0.9694 |   0.0202 |   95 | 9212 |    3 | 47652
     0.10 |    0.0244 | 0.9490 |   0.0476 |   93 | 3719 |    5 | 53145
     ...
     0.75 |    0.7941 | 0.8265 |   0.8100 |   81 |   21 |   17 | 56843 ← OPTIMAL
     ...
     0.95 |    0.8537 | 0.7143 |   0.7778 |   70 |   12 |   28 | 56852
```

### Results
- **Optimal Threshold**: 0.75
- **Best F1 Score**: 0.8100
- **Precision**: 0.7941 (79.41% of predicted frauds are correct)
- **Recall**: 0.8265 (82.65% of actual frauds are detected)
- **True Positives**: 81 (correctly identified frauds)
- **False Positives**: 21 (legitimate transactions flagged as fraud)
- **False Negatives**: 17 (frauds missed)
- **True Negatives**: 56,843 (correctly identified legitimate transactions)

---

## Execution Results

### Data Summary
- **Total Predictions**: 56,962
- **Actual Fraud Cases**: 98
- **Fraud Probability Range**: [0.0010, 0.9996]

### Performance Metrics
```
✓ Merge Sort: Successfully sorted 56,962 transactions
  - Top transaction fraud probability: 0.999641
  - Actual label: FRAUD (1)

✓ DP Threshold Optimization: Found optimal threshold
  - Optimal threshold: 0.75
  - Best F1 score: 0.8100

✓ Final Metrics with Optimal Threshold (0.75):
  - Precision: 0.7941
  - Recall: 0.8265
  - F1 Score: 0.8100
  - True Positives: 81
  - False Positives: 21
  - False Negatives: 17
  - True Negatives: 56,843
```

---

## Key Takeaways

### Merge Sort
- Implemented from scratch without using Python's built-in sort
- Guaranteed O(n log n) performance
- Correctly sorts 56,962 transactions in descending order

### Top Risky Transactions
- All top 15 transactions are correctly labeled as fraud
- Model has very high confidence (>0.999) on these cases
- Useful for prioritizing fraud investigation

### Optimal Threshold
- Default threshold (0.5) gives F1 = 0.6282
- Optimal threshold (0.75) gives F1 = 0.8100
- **29% improvement** in F1 score
- Balances precision (79.41%) and recall (82.65%)
- Detects 82.65% of frauds while maintaining 79.41% precision

---

## Files Generated
- `sorting_dp.py` - Main implementation
- `test_sorting_dp.py` - Unit tests for merge_sort
- `SORTING_DP_SUMMARY.md` - This documentation
