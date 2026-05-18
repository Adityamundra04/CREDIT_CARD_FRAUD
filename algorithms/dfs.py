"""
Depth-First Search (DFS) for fraud detection in transaction graphs.
DAA College Project - Design and Analysis of Algorithms
"""

import json
from typing import Dict, List, Tuple, Set
import networkx as nx

def load_graph_data(filepath: str = 'graph/graph_data.json') -> Dict:
    """
    Load graph data from JSON file.
    
    Args:
        filepath: Path to graph data JSON file
    
    Returns:
        Dictionary with graph data
    """
    try:
        with open(filepath, 'r') as f:
            graph_data = json.load(f)
        print(f"Loaded graph data from {filepath}")
        return graph_data
    except FileNotFoundError:
        print(f"Error: {filepath} not found.")
        print("Please run graph/transaction_graph.py first to generate graph data.")
        return None

def create_adjacency_list(graph_data: Dict) -> Dict[str, List[str]]:
    """
    Create adjacency list from graph data.
    
    Args:
        graph_data: Dictionary with graph data
    
    Returns:
        Adjacency list representation
    """
    adjacency_list = {}
    
    for edge in graph_data['edges']:
        source = edge['source']
        target = edge['target']
        
        if source not in adjacency_list:
            adjacency_list[source] = []
        if target not in adjacency_list:
            adjacency_list[target] = []
        
        adjacency_list[source].append(target)
    
    return adjacency_list

def dfs_fraud_detection(graph: Dict[str, List[str]], start_node: str, max_depth: int = 3) -> List[List[str]]:
    """
    Perform DFS to detect suspicious transaction patterns.
    
    Args:
        graph: Transaction graph (adjacency list)
        start_node: Starting node for DFS
        max_depth: Maximum depth to search
    
    Returns:
        List of suspicious paths
    """
    print(f"Running DFS from node {start_node} with max depth {max_depth}...")
    
    suspicious_paths = []
    visited = set()
    
    def dfs(node: str, depth: int, path: List[str]):
        if depth > max_depth or node in visited:
            return
            
        visited.add(node)
        current_path = path + [node]
        
        # Check if current path is suspicious
        if depth > 0 and len(current_path) > 2:
            suspicious_paths.append(current_path.copy())
        
        # Recursively visit neighbors
        for neighbor in graph.get(node, []):
            dfs(neighbor, depth + 1, current_path)
    
    dfs(start_node, 0, [])
    print(f"DFS completed. Found {len(suspicious_paths)} suspicious paths.")
    return suspicious_paths

def dfs_find_connected_components(graph: Dict[str, List[str]]) -> List[List[str]]:
    """
    Find connected components in transaction graph using DFS.
    
    Args:
        graph: Transaction graph
    
    Returns:
        List of connected components
    """
    print("Finding connected components using DFS...")
    
    visited = set()
    components = []
    
    def dfs_component(node: str, component: List[str]):
        if node in visited:
            return
            
        visited.add(node)
        component.append(node)
        
        for neighbor in graph.get(node, []):
            dfs_component(neighbor, component)
    
    for node in graph:
        if node not in visited:
            component = []
            dfs_component(node, component)
            components.append(component)
    
    print(f"Found {len(components)} connected components.")
    return components

def dfs_detect_money_laundering(graph_data: Dict, start_node: str, threshold_amount: float = 10000) -> List[Dict]:
    """
    Detect potential money laundering patterns using DFS.
    
    Args:
        graph_data: Graph data with edge attributes
        start_node: Starting node
        threshold_amount: Amount threshold for suspicion
    
    Returns:
        List of suspicious money laundering paths
    """
    print(f"Detecting money laundering patterns from node {start_node}...")
    
    # Create adjacency list with amounts
    adjacency_with_amounts = {}
    for edge in graph_data['edges']:
        source = edge['source']
        target = edge['target']
        amount = edge.get('amount', 0)
        
        if source not in adjacency_with_amounts:
            adjacency_with_amounts[source] = []
        
        adjacency_with_amounts[source].append((target, amount))
    
    suspicious_paths = []
    visited = set()
    
    def dfs_money(node: str, path: List[str], total_amount: float):
        if node in visited:
            return
            
        visited.add(node)
        current_path = path + [node]
        
        # Check if path shows money laundering pattern
        if len(current_path) >= 3 and total_amount > threshold_amount:
            suspicious_paths.append({
                'path': current_path.copy(),
                'total_amount': total_amount,
                'length': len(current_path)
            })
        
        # Recursively visit neighbors
        for neighbor, amount in adjacency_with_amounts.get(node, []):
            dfs_money(neighbor, current_path, total_amount + amount)
    
    dfs_money(start_node, [], 0)
    print(f"Found {len(suspicious_paths)} potential money laundering paths.")
    return suspicious_paths

def dfs_find_all_paths(graph: Dict[str, List[str]], start: str, end: str, max_length: int = 5) -> List[List[str]]:
    """
    Find all paths between two nodes using DFS.
    
    Args:
        graph: Transaction graph
        start: Starting node
        end: Ending node
        max_length: Maximum path length
    
    Returns:
        List of all paths from start to end
    """
    print(f"Finding all paths from {start} to {end} (max length: {max_length})...")
    
    all_paths = []
    
    def dfs_paths(current: str, path: List[str], visited: Set[str]):
        if len(path) > max_length:
            return
            
        if current == end:
            all_paths.append(path.copy())
            return
        
        visited.add(current)
        
        for neighbor in graph.get(current, []):
            if neighbor not in visited:
                dfs_paths(neighbor, path + [neighbor], visited.copy())
    
    dfs_paths(start, [start], set())
    print(f"Found {len(all_paths)} paths from {start} to {end}.")
    return all_paths

def dfs_analyze_transaction_flow(graph_data: Dict, start_node: str) -> Dict:
    """
    Analyze transaction flow using DFS.
    
    Args:
        graph_data: Graph data
        start_node: Starting node
    
    Returns:
        Dictionary with flow analysis
    """
    print(f"Analyzing transaction flow from node {start_node}...")
    
    adjacency_list = create_adjacency_list(graph_data)
    visited = set()
    flow_data = {
        'total_reachable': 0,
        'max_depth': 0,
        'branching_factors': [],
        'transaction_chains': []
    }
    
    def dfs_flow(node: str, depth: int, chain: List[str]):
        if node in visited:
            return
            
        visited.add(node)
        flow_data['total_reachable'] += 1
        flow_data['max_depth'] = max(flow_data['max_depth'], depth)
        
        current_chain = chain + [node]
        
        # Record transaction chains of length >= 3
        if len(current_chain) >= 3:
            flow_data['transaction_chains'].append(current_chain.copy())
        
        # Get neighbors
        neighbors = adjacency_list.get(node, [])
        flow_data['branching_factors'].append(len(neighbors))
        
        # Recursively visit neighbors
        for neighbor in neighbors:
            dfs_flow(neighbor, depth + 1, current_chain)
    
    dfs_flow(start_node, 0, [])
    
    # Calculate statistics
    if flow_data['branching_factors']:
        flow_data['avg_branching_factor'] = sum(flow_data['branching_factors']) / len(flow_data['branching_factors'])
        flow_data['max_branching_factor'] = max(flow_data['branching_factors'])
    else:
        flow_data['avg_branching_factor'] = 0
        flow_data['max_branching_factor'] = 0
    
    print(f"Flow analysis completed. Reachable nodes: {flow_data['total_reachable']}")
    return flow_data

def main():
    """Main function for DFS algorithm demonstration."""
    print("=" * 60)
    print("DEPTH-FIRST SEARCH (DFS) FOR FRAUD DETECTION")
    print("DAA College Project - Design and Analysis of Algorithms")
    print("=" * 60)
    
    # Load graph data
    graph_data = load_graph_data()
    if graph_data is None:
        return
    
    # Create adjacency list
    adjacency_list = create_adjacency_list(graph_data)
    
    # Get a starting node (use first node in graph)
    if not adjacency_list:
        print("Error: Graph is empty.")
        return
    
    start_node = list(adjacency_list.keys())[0]
    print(f"Using start node: {start_node}")
    
    # Run DFS for fraud detection
    print("\n1. DFS Fraud Detection:")
    suspicious_paths = dfs_fraud_detection(adjacency_list, start_node, max_depth=3)
    
    if suspicious_paths:
        print(f"\nFound {len(suspicious_paths)} suspicious paths.")
        print("First 5 suspicious paths:")
        for i, path in enumerate(suspicious_paths[:5]):
            print(f"  Path {i+1}: {' -> '.join(path)}")
    else:
        print("No suspicious paths found.")
    
    # Find connected components
    print("\n2. DFS Connected Components:")
    components = dfs_find_connected_components(adjacency_list)
    
    print(f"\nFound {len(components)} connected components.")
    print("Component sizes:")
    for i, component in enumerate(components[:10]):  # Show first 10
        print(f"  Component {i+1}: {len(component)} nodes")
    
    if len(components) > 10:
        print(f"  ... and {len(components) - 10} more components")
    
    # Detect money laundering
    print("\n3. Money Laundering Detection:")
    money_laundering_paths = dfs_detect_money_laundering(graph_data, start_node, threshold_amount=5000)
    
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
    
    # Find all paths between two nodes
    print("\n4. Find All Paths:")
    if len(adjacency_list) >= 2:
        nodes = list(adjacency_list.keys())
        node1, node2 = nodes[0], nodes[min(1, len(nodes)-1)]
        
        all_paths = dfs_find_all_paths(adjacency_list, node1, node2, max_length=4)
        
        if all_paths:
            print(f"\nFound {len(all_paths)} paths from {node1} to {node2}.")
            print("First 5 paths:")
            for i, path in enumerate(all_paths[:5]):
                print(f"  Path {i+1}: {' -> '.join(path)}")
        else:
            print(f"No paths found from {node1} to {node2}.")
    
    # Analyze transaction flow
    print("\n5. Transaction Flow Analysis:")
    flow_analysis = dfs_analyze_transaction_flow(graph_data, start_node)
    
    print(f"\nFlow Analysis Results for {start_node}:")
    print(f"  Total reachable nodes: {flow_analysis['total_reachable']}")
    print(f"  Maximum depth: {flow_analysis['max_depth']}")
    print(f"  Average branching factor: {flow_analysis['avg_branching_factor']:.2f}")
    print(f"  Maximum branching factor: {flow_analysis['max_branching_factor']}")
    print(f"  Transaction chains found: {len(flow_analysis['transaction_chains'])}")
    
    print("\n" + "=" * 60)
    print("DFS ANALYSIS COMPLETED!")
    print("=" * 60)
    print("\nKey Insights:")
    print("  1. DFS explores deep transaction chains for pattern detection")
    print("  2. Connected components reveal isolated transaction groups")
    print("  3. Money laundering detection identifies complex transaction networks")
    print("  4. Path finding helps understand transaction routes")
    print("  5. Flow analysis shows transaction propagation patterns")

if __name__ == "__main__":
    main()