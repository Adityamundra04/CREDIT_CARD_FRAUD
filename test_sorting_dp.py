"""Test script for sorting_dp functions"""

from sorting_dp import merge_sort

# Test merge_sort
test_data = [
    {'id': 1, 'score': 0.5},
    {'id': 2, 'score': 0.9},
    {'id': 3, 'score': 0.3},
    {'id': 4, 'score': 0.7},
    {'id': 5, 'score': 0.1}
]

print("="*60)
print("MERGE SORT TEST")
print("="*60)
print("\nOriginal data:")
for item in test_data:
    print(f"  ID: {item['id']}, Score: {item['score']}")

sorted_data = merge_sort(test_data, 'score')
print("\nSorted data (descending by score):")
for item in sorted_data:
    print(f"  ID: {item['id']}, Score: {item['score']}")

# Verify it's descending
scores = [item['score'] for item in sorted_data]
is_descending = all(scores[i] >= scores[i+1] for i in range(len(scores)-1))
print(f"\nIs descending: {is_descending}")
print(f"Scores: {scores}")

if is_descending:
    print("\n✓ Merge sort working correctly!")
else:
    print("\n✗ Merge sort failed!")
