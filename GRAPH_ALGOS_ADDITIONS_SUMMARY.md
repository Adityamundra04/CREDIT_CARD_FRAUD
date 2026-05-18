# Graph Algorithms Additions - Summary

## Overview
Successfully added **two new functions** to `graph_algos.py`:
1. **`fraud_network_mst(G)`** - Minimum Spanning Tree using Kruskal's Algorithm
2. **`degree_centrality_ranking(G)`** - Merchant Centrality Analysis

Both functions were appended to the existing file without modifying any existing functions.

---

## FUNCTION 4: `fraud_network_mst(G)`

### Purpose
Find the Minimum Spanning Tree (MST) of the fraud subgraph using Kruskal's algorithm.

### Algorithm: Kruskal's Algorithm (Greedy Approach)

**Greedy Choice Property:**
- Always picks the edge with the **lowest weight** that doesn't form a cycle
- This greedy choice leads to the **globally optimal MST**
- Uses Union-Find data structure to detect cycles efficiently

**Algorithm Steps:**
1. Sort all edges by weight (ascending)
2. For each edge in sorted order:
   - If adding this edge doesn't create a cycle, add it to MST
   - Use Union-Find to detect cycles efficiently
3. Stop when MST has V-1 edges

### Implementation Details
- Creates fraud subgraph (only edges with fraud=1)
- Computes MST on largest connected component
- Uses NetworkX's `minimum_spanning_tree()` with 'kruskal' algorithm
- Edge weights are transaction amounts

### Returns
Dictionary with:
- `mst`: The minimum spanning tree (NetworkX graph)
- `num_nodes`: Number of nodes in MST
- `num_edges`: Number of edges in MST
- `total_weight`: Sum of all edge weights in MST
- `top_5_edges`: List of 5 highest-weight edges in MST

### Complexity Analysis
- **Time Complexity**: O(E log E)
  - Sorting edges: O(E log E)
  - Union-Find operations: O(E α(V)) ≈ O(E)
  - Total: O(E log E)
- **Space Complexity**: O(V + E) for storing the MST

### Output Example
```
MINIMUM SPANNING TREE (MST) - KRUSKAL'S ALGORITHM
================================================================================
Fraud subgraph: 193 nodes, 134 edges
Connected components: 59
MST computed on largest component (9 nodes)
MST nodes: 9
MST edges: 8
Total MST weight: $2051.11

Top 5 Most Critical Edges in MST (Highest Weight):
Rank   Node 1          Node 2          Weight
--------------------------------------------------
1      MERCH_0065      CARD_000738     $    648.00
2      MERCH_0036      CARD_000472     $    634.30
3      MERCH_0065      CARD_000841     $    480.72
4      CARD_000077     MERCH_0065      $    273.01
5      MERCH_0065      CARD_000518     $      8.54
```

### Key Insights
- MST identifies minimum-cost connections that keep fraud network connected
- Top 5 edges show the most critical fraud transaction paths
- MERCH_0065 appears in 3 of top 5 edges (critical hub)
- Total MST weight ($2051.11) is much less than total fraud amount ($36170.84)

---

## FUNCTION 5: `degree_centrality_ranking(G)`

### Purpose
Calculate degree centrality for all merchant nodes and rank them by importance.

### Degree Centrality Formula
```
Centrality(node) = degree(node) / (V - 1)
```
- Measures how connected a node is relative to all other nodes
- Range: [0, 1] where 1 means connected to all other nodes
- Higher centrality = more important/connected node

### Greedy-Choice Property
- Merchants with highest degree centrality are "locally optimal" hubs
- They have the most direct connections in the network
- This greedy ranking identifies the most critical merchants
- In fraud detection: high-centrality merchants may be fraud hubs
- The greedy choice of selecting highest-centrality nodes gives a good approximation of network importance

### Implementation Details
- Calculates degree centrality for all nodes using NetworkX
- Filters for merchant nodes only (nodes starting with 'MERCH_')
- For each merchant, counts:
  - Centrality score
  - Connected cards
  - Fraud transactions
- Sorts by centrality score (descending)
- Returns top 10 merchants

### Returns
List of top 10 merchants with:
- `merchant_id`: Merchant identifier
- `centrality_score`: Degree centrality (0-1)
- `connected_cards`: Number of connected card nodes
- `fraud_transactions`: Number of fraud transactions

### Complexity Analysis
- **Time Complexity**: O(V + E)
  - Computing centrality: O(V + E)
  - Sorting: O(V log V)
  - Total: O(V + E)
- **Space Complexity**: O(V) for centrality scores and rankings

### Output Example
```
DEGREE CENTRALITY RANKING - MERCHANT ANALYSIS
================================================================================
Total merchants in graph: 100

Top 10 Merchants by Degree Centrality:
Rank   Merchant ID     Centrality   Connected Cards    Fraud Txns
-----------------------------------------------------------------
1      MERCH_0010      0.8772       964                2
2      MERCH_0005      0.8744       961                2
3      MERCH_0060      0.8699       956                0
4      MERCH_0016      0.8681       954                0
5      MERCH_0053      0.8681       954                0
6      MERCH_0074      0.8681       954                1
7      MERCH_0093      0.8681       954                0
8      MERCH_0022      0.8681       954                2
9      MERCH_0070      0.8681       954                4
10     MERCH_0066      0.8672       953                1

CENTRALITY ANALYSIS INSIGHTS
================================================================================
Top 10 Merchants Statistics:
  • Average centrality: 0.8697
  • Average connected cards: 955.8
  • Average fraud transactions: 1.2
  • Highest centrality: MERCH_0010 (0.8772)
  • Most fraud transactions: MERCH_0070 (4 txns)
```

### Key Insights
- MERCH_0010 is the most central merchant (0.8772 centrality)
- Top merchants are highly connected (954-964 cards each)
- Most top merchants have low fraud (0-2 transactions)
- MERCH_0070 has highest fraud count (4 transactions) despite lower centrality
- High centrality doesn't always correlate with high fraud

---

## Updated Main Function

The `main()` function was updated to:
1. Call `fraud_network_mst(G)` after finding fraud rings
2. Call `degree_centrality_ranking(G)` after MST analysis
3. Display results for both new functions in comprehensive summary
4. Include complexity analysis for all 5 functions
5. Provide detailed implementation notes

### New Output Sections
- **Section 4**: Minimum Spanning Tree (MST) - Kruskal's Algorithm
- **Section 5**: Degree Centrality Ranking (Top Merchants)

---

## Execution Results

### Graph Statistics
- Total nodes: 1100
- Total edges: 94,271
- Fraud edges: 134
- Total fraud amount: $18,085.42

### MST Results
- Fraud subgraph: 193 nodes, 134 edges
- Connected components: 59
- MST (largest component): 9 nodes, 8 edges
- Total MST weight: $2,051.11

### Centrality Results
- Total merchants: 100
- Top merchant: MERCH_0010 (centrality: 0.8772)
- Average centrality: 0.8697
- Average connected cards: 955.8

---

## Algorithm Complexity Summary

| Algorithm | Time Complexity | Space Complexity |
|-----------|-----------------|------------------|
| bfs_fraud_ring | O(V + E) | O(V) |
| dfs_fraud_chain | O(V + E) | O(V) |
| find_all_fraud_rings | O(V + E) | O(V) |
| **fraud_network_mst** | **O(E log E)** | **O(V + E)** |
| **degree_centrality_ranking** | **O(V + E)** | **O(V)** |

---

## Files Modified
- `graph_algos.py` - Added 2 new functions, updated main()
- `graph_algos_additions.py` - Reference file with standalone code

## Files Created
- `GRAPH_ALGOS_ADDITIONS_SUMMARY.md` - This documentation

---

## Key Takeaways

### Kruskal's Algorithm (MST)
- Greedy algorithm that always picks lowest-weight edge without creating cycles
- Guaranteed to find globally optimal MST
- O(E log E) complexity due to edge sorting
- Useful for finding minimum-cost connections in fraud networks

### Degree Centrality
- Measures node importance by connection count
- Greedy ranking identifies most critical merchants
- High centrality ≠ high fraud (different metrics)
- Useful for identifying network hubs and critical infrastructure

### Fraud Detection Applications
- MST shows minimum-cost fraud paths
- Centrality identifies critical merchants
- Combined analysis reveals fraud network structure
- Can prioritize investigation on high-centrality, high-fraud nodes
