"""
Graph Algorithms for Fraud Detection - Implemented from Scratch
DAA College Project - Design and Analysis of Algorithms

This script implements BFS, DFS, and fraud ring detection algorithms
from scratch without using NetworkX traversal functions.
"""

import pickle
import networkx as nx
from collections import deque
from typing import Dict, List, Tuple, Set, Optional, Any

def load_graph(filepath: str = 'data/fraud_graph.gpickle'):
    """Load the NetworkX graph from gpickle file."""
    try:
        with open(filepath, 'rb') as f:
            G = pickle.load(f)
        print(f"✓ Graph loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        return G
    except Exception as e:
        print(f"✗ Error loading graph: {e}")
        return None

def get_adjacency_list(G) -> Dict[str, List[str]]:
    """
    Convert NetworkX graph to adjacency list representation.
    
    Args:
        G: NetworkX graph
    
    Returns:
        Dictionary mapping node -> list of neighbor nodes
    """
    adj_list = {}
    for node in G.nodes():
        adj_list[node] = list(G.neighbors(node))
    return adj_list

def get_edge_data(G, node1: str, node2: str) -> Dict[str, Any]:
    """
    Get edge attributes between two nodes.
    
    Args:
        G: NetworkX graph
        node1: First node
        node2: Second node
    
    Returns:
        Dictionary of edge attributes or empty dict if no edge exists
    """
    if G.has_edge(node1, node2):
        return G.get_edge_data(node1, node2)
    return {}

# Time Complexity: O(V + E) where V is vertices, E is edges
def bfs_fraud_ring(G, start_node: str) -> Dict[str, Any]:
    """
    Implement BFS using a queue (collections.deque). Start from start_node.
    Visit all connected nodes level by level.
    
    Returns:
        dict with: ring_nodes (list of all visited nodes), 
                   fraud_nodes (nodes where fraud=1), 
                   total_fraud_amount (sum of fraud edge weights),
                   levels (dict of node to its BFS level/distance from start)
    """
    print(f"\n{'='*60}")
    print(f"BFS FRAUD RING DETECTION from {start_node}")
    print(f"{'='*60}")
    
    # Get adjacency list for efficient neighbor access
    adj_list = get_adjacency_list(G)
    
    # Initialize data structures
    visited = set()
    queue = deque()
    levels = {}  # node -> level/distance from start
    fraud_nodes = []
    total_fraud_amount = 0.0
    
    # Start BFS
    queue.append(start_node)
    visited.add(start_node)
    levels[start_node] = 0
    
    while queue:
        current_node = queue.popleft()
        current_level = levels[current_node]
        
        # Check if current node is involved in fraud transactions
        for neighbor in adj_list.get(current_node, []):
            edge_data = get_edge_data(G, current_node, neighbor)
            if edge_data.get('fraud', 0) == 1:
                amount = edge_data.get('amount', 0)
                total_fraud_amount += amount
                
                # Add nodes to fraud_nodes if not already there
                if current_node not in fraud_nodes:
                    fraud_nodes.append(current_node)
                if neighbor not in fraud_nodes:
                    fraud_nodes.append(neighbor)
        
        # Visit neighbors
        for neighbor in adj_list.get(current_node, []):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)
                levels[neighbor] = current_level + 1
    
    # Prepare result
    ring_nodes = list(visited)
    
    result = {
        'ring_nodes': ring_nodes,
        'fraud_nodes': fraud_nodes,
        'total_fraud_amount': total_fraud_amount,
        'levels': levels,
        'ring_size': len(ring_nodes),
        'fraud_node_count': len(fraud_nodes)
    }
    
    # Print summary
    print(f"BFS completed from {start_node}")
    print(f"  Ring size: {len(ring_nodes)} nodes")
    print(f"  Fraud nodes found: {len(fraud_nodes)}")
    print(f"  Total fraud amount: ${total_fraud_amount:.2f}")
    print(f"  Max BFS level: {max(levels.values()) if levels else 0}")
    
    return result

# Time Complexity: O(V + E) where V is vertices, E is edges
def dfs_fraud_chain(G, start_node: str) -> Dict[str, Any]:
    """
    Implement DFS using recursion. Find the longest chain of connected fraud nodes from start_node.
    
    Returns:
        dict with: chain (list of nodes in longest fraud chain),
                   chain_length,
                   total_amount
    """
    print(f"\n{'='*60}")
    print(f"DFS FRAUD CHAIN DETECTION from {start_node}")
    print(f"{'='*60}")
    
    # Get adjacency list for efficient neighbor access
    adj_list = get_adjacency_list(G)
    
    # Global variables to track best chain
    best_chain = {'chain': [], 'chain_length': 0, 'total_amount': 0.0}
    
    def dfs_recursive(current_node: str, current_chain: List[str], 
                     current_amount: float, depth: int = 0, 
                     max_depth: int = 4):
        """
        Recursive DFS helper function with depth limit.
        Uses local visited set for each path to allow exploring different branches.
        """
        nonlocal best_chain
        
        # Depth limit to prevent infinite recursion
        if depth >= max_depth:
            # Check if this chain is the best so far
            if len(current_chain) > best_chain['chain_length']:
                best_chain['chain'] = current_chain.copy()
                best_chain['chain_length'] = len(current_chain)
                best_chain['total_amount'] = current_amount
            return
        
        # Add current node to chain (if not already there from previous call)
        if not current_chain or current_chain[-1] != current_node:
            current_chain.append(current_node)
        
        # Explore all neighbors
        for neighbor in adj_list.get(current_node, []):
            edge_data = get_edge_data(G, current_node, neighbor)
            
            # Only follow edges marked as fraud
            if edge_data.get('fraud', 0) == 1:
                # Don't go back to nodes already in the current chain
                if neighbor in current_chain:
                    continue
                    
                # Add edge amount and continue DFS
                edge_amount = edge_data.get('amount', 0)
                dfs_recursive(neighbor, current_chain.copy(), 
                             current_amount + edge_amount,
                             depth + 1, max_depth)
        
        # If no more fraud connections from this node
        if len(current_chain) > best_chain['chain_length']:
            best_chain['chain'] = current_chain.copy()
            best_chain['chain_length'] = len(current_chain)
            best_chain['total_amount'] = current_amount
    
    # Start DFS from the start node with depth limit
    dfs_recursive(start_node, [], 0.0, 0, 4)
    
    return best_chain

# Time Complexity: O(V + E) where V is vertices, E is edges
def find_all_fraud_rings(G) -> List[List[str]]:
    """
    Find all connected components that contain at least one fraud node.
    
    Returns:
        List of rings (connected components) sorted by size descending.
    """
    print(f"\n{'='*60}")
    print("FINDING ALL FRAUD RINGS")
    print(f"{'='*60}")
    
    adj_list = get_adjacency_list(G)
    all_nodes = set(adj_list.keys())
    visited = set()
    fraud_rings = []
    
    # Helper function to check if a component contains fraud
    def component_has_fraud(component: List[str]) -> bool:
        for node in component:
            for neighbor in adj_list.get(node, []):
                edge_data = get_edge_data(G, node, neighbor)
                if edge_data.get('fraud', 0) == 1:
                    return True
        return False
    
    # BFS to find connected components
    for node in all_nodes:
        if node not in visited:
            # Start new component
            component = []
            queue = deque([node])
            
            while queue:
                current = queue.popleft()
                if current not in visited:
                    visited.add(current)
                    component.append(current)
                    
                    # Add neighbors to queue
                    for neighbor in adj_list.get(current, []):
                        if neighbor not in visited:
                            queue.append(neighbor)
            
            # Check if component has fraud
            if component_has_fraud(component):
                fraud_rings.append(component)
    
    # Sort rings by size (descending)
    fraud_rings.sort(key=len, reverse=True)
    
    # Print summary
    print(f"Found {len(fraud_rings)} fraud rings (connected components with fraud)")
    for i, ring in enumerate(fraud_rings[:10]):  # Show top 10
        fraud_count = 0
        fraud_amount = 0.0
        
        # Count fraud in this ring
        for node in ring:
            for neighbor in adj_list.get(node, []):
                edge_data = get_edge_data(G, node, neighbor)
                if edge_data.get('fraud', 0) == 1:
                    fraud_count += 1
                    fraud_amount += edge_data.get('amount', 0)
        
        print(f"  Ring {i+1}: {len(ring)} nodes, {fraud_count} fraud edges, ${fraud_amount:.2f}")
    
    if len(fraud_rings) > 10:
        print(f"  ... and {len(fraud_rings) - 10} more rings")
    
    return fraud_rings

def find_first_fraud_node(G) -> Optional[str]:
    """
    Find the first node that is involved in a fraud transaction.
    
    Returns:
        Node ID or None if no fraud found
    """
    adj_list = get_adjacency_list(G)
    
    for node in adj_list:
        for neighbor in adj_list.get(node, []):
            edge_data = get_edge_data(G, node, neighbor)
            if edge_data.get('fraud', 0) == 1:
                return node
    
    return None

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

def main():
    """Main function to run all graph algorithms."""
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
        if mst_result['top_5_edges']:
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

if __name__ == "__main__":
    main()