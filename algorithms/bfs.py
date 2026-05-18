"""
Breadth-First Search (BFS) for fraud detection in transaction graphs.
DAA College Project - Design and Analysis of Algorithms
"""

from collections import deque
import json
import pickle
from typing import Dict, List, Tuple, Set
import networkx as nx

def load_graph(filepath: str = 'data/fraud_graph.gpickle') -> nx.Graph:
    """
    Load transaction graph from gpickle file.
    
    Args:
        filepath: Path to graph file
    
    Returns:
        NetworkX graph
    """
    try:
        G = nx.read_gpickle(filepath)
        print(f"✓ Graph loaded from {filepath}")
        print(f"  Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
        return G
    except AttributeError:
        try:
            with open(filepath, 'rb') as f:
                G = pickle.load(f)
            print(f"✓ Graph loaded from {filepath} using pickle")
            print(f"  Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
            return G
        except Exception as e:
            print(f"✗ Error loading graph: {e}")
            print("Please run graph_builder.py or create_transaction_graph.py first.")
            return None
    except Exception as e:
        print(f"✗ Error loading graph: {e}")
        print("Please run graph_builder.py or create_transaction_graph.py first.")
        return None

def bfs_fraud_detection(G: nx.Graph, start_node: str, max_depth: int = 3) -> List[Tuple[str, int]]:
    """
    Perform BFS to detect suspicious transaction patterns.
    
    Args:
        G: NetworkX transaction graph
        start_node: Starting node for BFS
        max_depth: Maximum depth to search
    
    Returns:
        List of suspicious nodes and their distances
    """
    print(f"Running BFS from node {start_node} with max depth {max_depth}...")
    
    suspicious_nodes = []
    visited = set()
    queue = deque([(start_node, 0)])
    
    while queue:
        node, depth = queue.popleft()
        
        if node in visited:
            continue
            
        visited.add(node)
        
        # Check if node is suspicious (simplified logic)
        # In real implementation, you would check node features
        if depth > 0:  # Not the starting node
            suspicious_nodes.append((node, depth))
        
        if depth < max_depth:
            for neighbor in G.neighbors(node):
                if neighbor not in visited:
                    queue.append((neighbor, depth + 1))
    
    print(f"BFS completed. Visited {len(visited)} nodes, found {len(suspicious_nodes)} suspicious nodes.")
    return suspicious_nodes

def bfs_find_cycles(G: nx.Graph, start_node: str) -> List[List[str]]:
    """
    Find cycles in transaction graph using BFS.
    
    Args:
        G: NetworkX transaction graph
        start_node: Starting node
    
    Returns:
        List of cycles found
    """
    print(f"Finding cycles using BFS from node {start_node}...")
    
    visited = set()
    parent = {}
    cycles = []
    
    def bfs_cycle(start: str):
        queue = deque([start])
        visited.add(start)
        
        while queue:
            node = queue.popleft()
            
            for neighbor in G.neighbors(node):
                if neighbor not in visited:
                    visited.add(neighbor)
                    parent[neighbor] = node
                    queue.append(neighbor)
                elif parent.get(node) != neighbor:
                    # Found a cycle
                    cycle = []
                    current = node
                    while current != neighbor:
                        cycle.append(current)
                        current = parent[current]
                    cycle.append(neighbor)
                    cycle.append(node)  # Close the cycle
                    cycles.append(cycle[::-1])
    
    bfs_cycle(start_node)
    print(f"Found {len(cycles)} cycles.")
    return cycles

def bfs_detect_money_laundering(G: nx.Graph, start_node: str, amount_threshold: float = 10000) -> List[Dict]:
    """
    Detect potential money laundering patterns using BFS.
    
    Args:
        G: NetworkX transaction graph
        start_node: Starting node
        amount_threshold: Amount threshold for suspicion
    
    Returns:
        List of suspicious money laundering paths
    """
    print(f"Detecting money laundering patterns from node {start_node}...")
    
    suspicious_paths = []
    visited = set()
    queue = deque([(start_node, 0, [start_node], 0)])  # (node, depth, path, total_amount)
    
    while queue:
        node, depth, path, total_amount = queue.popleft()
        
        if node in visited:
            continue
            
        visited.add(node)
        
        # Check if path shows money laundering pattern
        if depth >= 2 and total_amount > amount_threshold:
            suspicious_paths.append({
                'path': path.copy(),
                'total_amount': total_amount,
                'length': len(path),
                'depth': depth
            })
        
        # Explore neighbors
        for neighbor in G.neighbors(node):
            if neighbor not in visited:
                # Get edge amount
                edge_data = G.get_edge_data(node, neighbor)
                amount = edge_data.get('amount', 0) if edge_data else 0
                
                new_path = path + [neighbor]
                new_total = total_amount + amount
                queue.append((neighbor, depth + 1, new_path, new_total))
    
    print(f"Found {len(suspicious_paths)} potential money laundering paths.")
    return suspicious_paths

def bfs_analyze_network_connectivity(G: nx.Graph) -> Dict:
    """
    Analyze network connectivity using BFS.
    
    Args:
        G: NetworkX transaction graph
    
    Returns:
        Dictionary with connectivity analysis
    """
    print("Analyzing network connectivity using BFS...")
    
    visited = set()
    components = []
    
    for node in G.nodes():
        if node not in visited:
            # Start BFS for this component
            component = []
            queue = deque([node])
            
            while queue:
                current = queue.popleft()
                if current not in visited:
                    visited.add(current)
                    component.append(current)
                    
                    for neighbor in G.neighbors(current):
                        if neighbor not in visited:
                            queue.append(neighbor)
            
            if component:
                components.append(component)
    
    # Analyze components
    component_sizes = [len(comp) for comp in components]
    
    analysis = {
        'total_nodes': G.number_of_nodes(),
        'total_components': len(components),
        'largest_component_size': max(component_sizes) if component_sizes else 0,
        'smallest_component_size': min(component_sizes) if component_sizes else 0,
        'average_component_size': sum(component_sizes) / len(component_sizes) if component_sizes else 0,
        'isolated_nodes': sum(1 for comp in components if len(comp) == 1),
        'components': components[:10]  # First 10 components
    }
    
    print(f"Network has {analysis['total_components']} connected components.")
    print(f"Largest component has {analysis['largest_component_size']} nodes.")
    
    return analysis

def main():
    """Main function for BFS algorithm demonstration."""
    print("=" * 60)
    print("BREADTH-FIRST SEARCH (BFS) FOR FRAUD DETECTION")
    print("DAA College Project - Design and Analysis of Algorithms")
    print("=" * 60)
    
    # Load graph
    G = load_graph()
    if G is None:
        return
    
    # Get a starting node (use first merchant node)
    merchant_nodes = [n for n, d in G.nodes(data=True) if d.get('type') == 'merchant']
    if not merchant_nodes:
        print("Error: No merchant nodes found in graph.")
        return
    
    start_node = merchant_nodes[0]
    print(f"Using start node: {start_node} (merchant)")
    
    # Run BFS for fraud detection
    print("\n1. BFS Fraud Detection:")
    suspicious_nodes = bfs_fraud_detection(G, start_node, max_depth=3)
    
    if suspicious_nodes:
        print(f"\nTop 10 suspicious nodes from {start_node}:")
        for node, distance in suspicious_nodes[:10]:
            node_type = G.nodes[node].get('type', 'unknown')
            print(f"  Node: {node} ({node_type}), Distance: {distance}")
    else:
        print("No suspicious nodes found.")
    
    # Find cycles
    print("\n2. BFS Cycle Detection:")
    cycles = bfs_find_cycles(G, start_node)
    
    if cycles:
        print(f"\nFound {len(cycles)} cycles. First 5 cycles:")
        for i, cycle in enumerate(cycles[:5]):
            print(f"  Cycle {i+1}: {' -> '.join(cycle)}")
    else:
        print("No cycles found.")
    
    # Detect money laundering
    print("\n3. Money Laundering Detection:")
    money_laundering_paths = bfs_detect_money_laundering(G, start_node, amount_threshold=5000)
    
    if money_laundering_paths:
        print(f"\nFound {len(money_laundering_paths)} potential money laundering paths.")
        print("Top 5 paths by total amount:")
        for i, path_info in enumerate(sorted(money_laundering_paths, 
                                            key=lambda x: x['total_amount'], 
                                            reverse=True)[:5]):
            print(f"  Path {i+1}: {' -> '.join(path_info['path'])}")
            print(f"    Total amount: ${path_info['total_amount']:.2f}, Length: {path_info['length']}")
    else:
        print("No money laundering patterns detected.")
    
    # Analyze network connectivity
    print("\n4. Network Connectivity Analysis:")
    connectivity_analysis = bfs_analyze_network_connectivity(G)
    
    print(f"\nConnectivity Analysis Results:")
    print(f"  Total nodes: {connectivity_analysis['total_nodes']}")
    print(f"  Connected components: {connectivity_analysis['total_components']}")
    print(f"  Largest component: {connectivity_analysis['largest_component_size']} nodes")
    print(f"  Isolated nodes: {connectivity_analysis['isolated_nodes']}")
    
    print("\n" + "=" * 60)
    print("BFS ANALYSIS COMPLETED!")
    print("=" * 60)
    print("\nKey Insights:")
    print("  1. BFS helps identify suspicious nodes within certain distance")
    print("  2. Cycle detection can reveal circular transaction patterns")
    print("  3. Money laundering detection identifies high-value transaction chains")
    print("  4. Network connectivity analysis shows transaction network structure")

if __name__ == "__main__":
    main()