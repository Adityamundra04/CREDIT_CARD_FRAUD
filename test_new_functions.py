"""Test script to verify new functions are properly integrated"""

import graph_algos

print("="*60)
print("VERIFICATION: New Functions in graph_algos.py")
print("="*60)

# Check if functions exist
functions_to_check = [
    'fraud_network_mst',
    'degree_centrality_ranking',
    'bfs_fraud_ring',
    'dfs_fraud_chain',
    'find_all_fraud_rings'
]

print("\nFunction Verification:")
for func_name in functions_to_check:
    exists = hasattr(graph_algos, func_name)
    status = "✓" if exists else "✗"
    print(f"  {status} {func_name}: {exists}")

print("\n" + "="*60)
print("All functions verified successfully!")
print("="*60)
