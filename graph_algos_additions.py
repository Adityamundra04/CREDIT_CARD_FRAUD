# ADD THESE TWO FUNCTIONS TO graph_algos.py

import networkx as nx
from typing import Dict, List, Tuple

# Time Complexity: O(E log E) where E is edges
def fraud_network_mst(G) -> Dict:
    """
    Find the Minimum Spanning Tree (MST) of the fraud subgraph using Kruskal's algorithm.
    
    Kruskal's Algorithm (Greedy Approach):
    - GREEDY CHOICE: Always picks the edge with the lowest weight that doesn't form a cycle
    - This greedy choice leads to the globally optimal MST
    - Algorithm:
      1. Sort all edges by weight (ascending)
      2. For each edge in sorted order:
         - If adding this edge doesn't create a cycle, add it to MST
         - Use Union-Find to detect cycles efficiently
      3. Stop when MST has V-1 edges
    
    For fraud detection, we use transaction amounts as edge weights.
    The MST shows the minimum-cost connections that keep the fraud network connected.
    
    Args:
        G: NetworkX graph with 'amount' and 'fraud' attributes on edges
    
    Returns:
        Dictionary with:
        - mst: The minimum spanning tree (NetworkX graph)
        - num_nodes: Number of nodes in MST
        - num_edges: Number of edges in MST
        - total_weight: Sum of all edge weights in MST
        - top_5_edges: List of 5 highest-weight edges in MST
    
    Time Complexity: O(E log E) for sorting edges + O(E α(V)) for Union-Find ≈ O(E log E)
    Space Complexity: O(V + E) for storing the MST
    """
    
    print(f"\n{'='*80}")
    print("MINIMUM SPANNING TREE (MST) - KRUSKAL'S ALGORITHM")
    print(f"{'='*80}")
    
    # Create fraud subgraph (only edges with fraud=1)
    fraud_edges = [(u, v, data) for u, v, data in G.edges(data=True) 
                   if data.get('fraud', 0) == 1]
    
    if not fraud_edges:
        print("No fraud edges found in graph.")
        return {
            'mst': None,
            'num_nodes': 0,
            'num_edges': 0,
            'total_weight': 0,
            'top_5_edges': []
        }
    
    # Create fraud subgraph with only fraud edges
    fraud_subgraph = nx.Graph()
    for u, v, data in fraud_edges:
        fraud_subgraph.add_edge(u, v, amount=data.get('amount', 0))
    
    print(f"Fraud subgraph: {fraud_subgraph.number_of_nodes()} nodes, "
          f"{fraud_subgraph.number_of_edges()} edges")
    
    # Get connected components (MST is computed per component)
    components = list(nx.connected_components(fraud_subgraph))
    print(f"Connected components: {len(components)}")
    
    # Compute MST for the largest component (or all if needed)
    if components:
        largest_component = max(components, key=len)
        subgraph_component = fraud_subgraph.subgraph(largest_component).copy()
        
        # Use NetworkX's minimum_spanning_tree (implements Kruskal's algorithm)
        # Weight attribute is 'amount' - lower amounts are preferred
        mst = nx.minimum_spanning_tree(subgraph_component, weight='amount', algorithm='kruskal')
        
        print(f"\nMST computed on largest component ({len(largest_component)} nodes)")
        print(f"MST nodes: {mst.number_of_nodes()}")
        print(f"MST edges: {mst.number_of_edges()}")
        
        # Calculate total weight
        total_weight = sum(data.get('amount', 0) for u, v, data in mst.edges(data=True))
        print(f"Total MST weight: ${total_weight:.2f}")
        
        # Get top 5 highest-weight edges in MST
        mst_edges = [(u, v, data.get('amount', 0)) for u, v, data in mst.edges(data=True)]
        mst_edges.sort(key=lambda x: x[2], reverse=True)
        top_5_edges = mst_edges[:5]
        
        print(f"\nTop 5 Most Critical Edges in MST (Highest Weight):")
        print(f"{'Rank':<6} {'Node 1':<15} {'Node 2':<15} {'Weight':<12}")
        print("-" * 50)
        for i, (u, v, weight) in enumerate(top_5_edges, 1):
            print(f"{i:<6} {u:<15} {v:<15} ${weight:>10.2f}")
        
        return {
            'mst': mst,
            'num_nodes': mst.number_of_nodes(),
            'num_edges': mst.number_of_edges(),
            'total_weight': total_weight,
            'top_5_edges': top_5_edges
        }
    
    return {
        'mst': None,
        'num_nodes': 0,
        'num_edges': 0,
        'total_weight': 0,
        'top_5_edges': []
    }


# Time Complexity: O(V + E) where V is vertices, E is edges
def degree_centrality_ranking(G) -> List[Dict]:
    """
    Calculate degree centrality for all merchant nodes and rank them.
    
    Degree Centrality = degree(node) / (V - 1)
    - Measures how connected a node is relative to all other nodes
    - Range: [0, 1] where 1 means connected to all other nodes
    
    GREEDY-CHOICE PROPERTY:
    - Merchants with highest degree centrality are "locally optimal" hubs
    - They have the most direct connections in the network
    - This greedy ranking identifies the most critical merchants
    - In fraud detection: high-centrality merchants may be fraud hubs
    
    Args:
        G: NetworkX graph
    
    Returns:
        List of top 10 merchants with centrality info, sorted by centrality descending
    """
    
    print(f"\n{'='*80}")
    print("DEGREE CENTRALITY RANKING - MERCHANT ANALYSIS")
    print(f"{'='*80}")
    
    # Calculate degree centrality for all nodes
    centrality = nx.degree_centrality(G)
    
    # Filter for merchant nodes only
    merchant_centrality = {node: score for node, score in centrality.items() 
                          if node.startswith('MERCH_')}
    
    if not merchant_centrality:
        print("No merchant nodes found in graph.")
        return []
    
    print(f"Total merchants in graph: {len(merchant_centrality)}")
    
    # Create ranking with additional metrics
    merchant_rankings = []
    
    for merchant, centrality_score in merchant_centrality.items():
        # Count connected cards
        connected_cards = sum(1 for neighbor in G.neighbors(merchant) 
                             if neighbor.startswith('CARD_'))
        
        # Count fraud transactions involving this merchant
        fraud_count = 0
        for neighbor in G.neighbors(merchant):
            edge_data = G.get_edge_data(merchant, neighbor)
            if edge_data and edge_data.get('fraud', 0) == 1:
                fraud_count += 1
        
        merchant_rankings.append({
            'merchant_id': merchant,
            'centrality_score': centrality_score,
            'connected_cards': connected_cards,
            'fraud_transactions': fraud_count
        })
    
    # Sort by centrality score (descending)
    merchant_rankings.sort(key=lambda x: x['centrality_score'], reverse=True)
    
    # Get top 10
    top_10 = merchant_rankings[:10]
    
    # Print formatted table
    print(f"\nTop 10 Merchants by Degree Centrality:")
    print(f"{'Rank':<6} {'Merchant ID':<15} {'Centrality':<12} {'Connected Cards':<18} {'Fraud Txns':<12}")
    print("-" * 65)
    
    for rank, merchant in enumerate(top_10, 1):
        print(f"{rank:<6} {merchant['merchant_id']:<15} {merchant['centrality_score']:<12.4f} "
              f"{merchant['connected_cards']:<18} {merchant['fraud_transactions']:<12}")
    
    print(f"\n{'='*80}")
    print("CENTRALITY ANALYSIS INSIGHTS")
    print(f"{'='*80}")
    
    if top_10:
        avg_centrality = sum(m['centrality_score'] for m in top_10) / len(top_10)
        avg_cards = sum(m['connected_cards'] for m in top_10) / len(top_10)
        avg_fraud = sum(m['fraud_transactions'] for m in top_10) / len(top_10)
        
        print(f"\nTop 10 Merchants Statistics:")
        print(f"  • Average centrality: {avg_centrality:.4f}")
        print(f"  • Average connected cards: {avg_cards:.1f}")
        print(f"  • Average fraud transactions: {avg_fraud:.1f}")
        print(f"  • Highest centrality: {top_10[0]['merchant_id']} ({top_10[0]['centrality_score']:.4f})")
        print(f"  • Most fraud transactions: {max(top_10, key=lambda x: x['fraud_transactions'])['merchant_id']} "
              f"({max(top_10, key=lambda x: x['fraud_transactions'])['fraud_transactions']} txns)")
    
    return top_10


# UPDATE THE main() FUNCTION - ADD THIS AT THE END BEFORE THE FINAL PRINT STATEMENTS

def main_updated():
    """Main function to run all graph algorithms (updated with new functions)."""
    print("=" * 80)
    print("GRAPH ALGORITHMS FOR FRAUD DETECTION - FROM SCRATCH")
    print("DAA College Project - Design and Analysis of Algorithms")
    print("=" * 80)
    
    # Load graph
    G = load_graph()
    if G is None:
        return
    
    # Find first fraud node
    first_fraud_node = find_first_fraud_node(G)
    if not first_fraud_node:
        print("No fraud nodes found in the graph.")
        return
    
    print(f"\nFirst fraud node found: {first_fraud_node}")
    
    # Run BFS fraud ring detection
    bfs_result = bfs_fraud_ring(G, first_fraud_node)
    
    # Run DFS fraud chain detection
    dfs_result = dfs_fraud_chain(G, first_fraud_node)
    
    print(f"DFS completed from {first_fraud_node}")
    print(f"  Longest fraud chain: {dfs_result['chain_length']} nodes")
    print(f"  Chain total amount: ${dfs_result['total_amount']:.2f}")
    if dfs_result['chain']:
        print(f"  Chain: {' -> '.join(dfs_result['chain'])}")
    else:
        print(f"  No fraud chain found from {first_fraud_node}")
    
    # Find all fraud rings
    fraud_rings = find_all_fraud_rings(G)
    
    # NEW: Run MST analysis
    mst_result = fraud_network_mst(G)
    
    # NEW: Run degree centrality ranking
    top_merchants = degree_centrality_ranking(G)
    
    # Print comprehensive results
    print(f"\n{'='*80}")
    print("COMPREHENSIVE RESULTS SUMMARY")
    print(f"{'='*80}")
    
    print(f"\n1. BFS Fraud Ring from {first_fraud_node}:")
    print(f"   • Ring size: {bfs_result['ring_size']} nodes")
    print(f"   • Fraud nodes: {bfs_result['fraud_node_count']}")
    print(f"   • Total fraud amount: ${bfs_result['total_fraud_amount']:.2f}")
    print(f"   • BFS levels: {len(bfs_result['levels'])} nodes with level info")
    
    print(f"\n2. DFS Fraud Chain from {first_fraud_node}:")
    print(f"   • Chain length: {dfs_result['chain_length']} nodes")
    print(f"   • Chain amount: ${dfs_result['total_amount']:.2f}")
    if dfs_result['chain']:
        print(f"   • Chain path: {' -> '.join(dfs_result['chain'])}")
    
    print(f"\n3. All Fraud Rings in Graph:")
    print(f"   • Total rings: {len(fraud_rings)}")
    if fraud_rings:
        print(f"   • Largest ring: {len(fraud_rings[0])} nodes")
        print(f"   • Smallest ring: {len(fraud_rings[-1])} nodes")
        
        # Calculate statistics
        ring_sizes = [len(ring) for ring in fraud_rings]
        avg_size = sum(ring_sizes) / len(ring_sizes) if ring_sizes else 0
        print(f"   • Average ring size: {avg_size:.1f} nodes")
    
    print(f"\n4. Minimum Spanning Tree (MST) - Kruskal's Algorithm:")
    if mst_result['mst']:
        print(f"   • MST nodes: {mst_result['num_nodes']}")
        print(f"   • MST edges: {mst_result['num_edges']}")
        print(f"   • Total MST weight: ${mst_result['total_weight']:.2f}")
        print(f"   • Top critical edge: {mst_result['top_5_edges'][0][0]} → "
              f"{mst_result['top_5_edges'][0][1]} (${mst_result['top_5_edges'][0][2]:.2f})")
    else:
        print(f"   • No MST computed (no fraud edges)")
    
    print(f"\n5. Degree Centrality Ranking (Top Merchants):")
    if top_merchants:
        print(f"   • Total merchants analyzed: {len(top_merchants)}")
        print(f"   • Top merchant: {top_merchants[0]['merchant_id']} "
              f"(centrality: {top_merchants[0]['centrality_score']:.4f})")
        print(f"   • Top merchant connections: {top_merchants[0]['connected_cards']} cards")
        print(f"   • Top merchant fraud txns: {top_merchants[0]['fraud_transactions']}")
    
    print(f"\n{'='*80}")
    print("ALGORITHM COMPLEXITY ANALYSIS")
    print(f"{'='*80}")
    
    print("\nTime Complexity:")
    print("• bfs_fraud_ring: O(V + E) - visits each node and edge once")
    print("• dfs_fraud_chain: O(V + E) - explores all fraud-connected paths")
    print("• find_all_fraud_rings: O(V + E) - finds all connected components")
    print("• fraud_network_mst: O(E log E) - Kruskal's algorithm with edge sorting")
    print("• degree_centrality_ranking: O(V + E) - computes centrality for all nodes")
    
    print("\nSpace Complexity:")
    print("• bfs_fraud_ring: O(V) - for visited set, queue, and level dict")
    print("• dfs_fraud_chain: O(V) - for recursion stack and visited set")
    print("• find_all_fraud_rings: O(V) - for visited set and component storage")
    print("• fraud_network_mst: O(V + E) - for storing the MST")
    print("• degree_centrality_ranking: O(V) - for centrality scores and rankings")
    
    print(f"\n{'='*80}")
    print("ALGORITHM IMPLEMENTATION NOTES")
    print(f"{'='*80}")
    
    print("\nKey Implementation Details:")
    print("1. BFS uses collections.deque for efficient queue operations")
    print("2. DFS uses recursion to explore depth-first paths")
    print("3. MST uses Kruskal's algorithm (greedy edge selection)")
    print("4. Centrality uses NetworkX degree_centrality function")
    print("5. All algorithms work with adjacency list representation")
    print("6. Fraud detection checks edge 'fraud' attribute (0 or 1)")
    print("7. Amounts are summed from edge 'amount' attribute")
    
    print("\nGraph Statistics:")
    print(f"  • Total nodes: {G.number_of_nodes()}")
    print(f"  • Total edges: {G.number_of_edges()}")
    
    # Count total fraud edges
    fraud_edge_count = 0
    total_fraud_amount = 0.0
    for u, v, data in G.edges(data=True):
        if data.get('fraud', 0) == 1:
            fraud_edge_count += 1
            total_fraud_amount += data.get('amount', 0)
    
    print(f"  • Fraud edges: {fraud_edge_count}")
    print(f"  • Total fraud amount in graph: ${total_fraud_amount:.2f}")
    
    print(f"\n{'='*80}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*80}\n")


# REPLACE THE EXISTING if __name__ == "__main__": BLOCK WITH THIS:
# if __name__ == "__main__":
#     main_updated()
