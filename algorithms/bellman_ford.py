"""
Bellman-Ford algorithm for detecting negative cycles in transaction graphs.
DAA College Project - Design and Analysis of Algorithms
"""

import json
from typing import Dict, List, Tuple, Optional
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

def create_weighted_graph_with_negatives(graph_data: Dict) -> Dict[str, List[Tuple[str, float]]]:
    """
    Create weighted adjacency list with potential negative weights.
    
    Args:
        graph_data: Dictionary with graph data
    
    Returns:
        Weighted adjacency list {node: [(neighbor, weight), ...]}
    """
    weighted_graph = {}
    
    for edge in graph_data['edges']:
        source = edge['source']
        target = edge['target']
        amount = edge.get('amount', 1.0)
        is_fraud = edge.get('is_fraud', 0)
        
        # Create weights that could be negative for fraud patterns
        # Negative weights might represent "profit" from fraud or circular transactions
        if is_fraud == 1:
            # Fraud transactions get negative weight (representing "cost" or "risk")
            weight = -amount * 0.1  # Negative weight for fraud
        else:
            # Normal transactions get positive weight
            weight = amount
        
        if source not in weighted_graph:
            weighted_graph[source] = []
        
        weighted_graph[source].append((target, weight))
        
        # Ensure target node exists in graph
        if target not in weighted_graph:
            weighted_graph[target] = []
    
    return weighted_graph

def bellman_ford(graph: Dict[str, List[Tuple[str, float]]], start: str) -> Tuple[Dict[str, float], Dict[str, str]]:
    """
    Bellman-Ford algorithm for shortest paths with negative weights.
    
    Args:
        graph: Weighted transaction graph {node: [(neighbor, weight), ...]}
        start: Starting node
    
    Returns:
        Tuple of (distances, predecessors)
    """
    print(f"Running Bellman-Ford algorithm from node {start}...")
    
    distances = {node: float('inf') for node in graph}
    predecessors = {node: None for node in graph}
    distances[start] = 0
    
    # Get all edges
    edges = []
    for node in graph:
        for neighbor, weight in graph.get(node, []):
            edges.append((node, neighbor, weight))
    
    # Relax edges |V| - 1 times
    for i in range(len(graph) - 1):
        updated = False
        for u, v, w in edges:
            if distances[u] + w < distances[v]:
                distances[v] = distances[u] + w
                predecessors[v] = u
                updated = True
        
        if not updated:
            print(f"  Convergence reached after {i+1} iterations.")
            break
    
    print(f"Bellman-Ford completed after {len(graph) - 1} iterations.")
    return distances, predecessors

def detect_negative_cycles(graph: Dict[str, List[Tuple[str, float]]]) -> List[List[str]]:
    """
    Detect negative cycles in transaction graph.
    
    Args:
        graph: Weighted transaction graph
    
    Returns:
        List of negative cycles found
    """
    print("Detecting negative cycles using Bellman-Ford...")
    
    negative_cycles = []
    
    # Get all edges
    edges = []
    for node in graph:
        for neighbor, weight in graph.get(node, []):
            edges.append((node, neighbor, weight))
    
    # Run Bellman-Ford from each node to detect cycles
    for start_node in graph:
        distances = {node: float('inf') for node in graph}
        predecessors = {node: None for node in graph}
        distances[start_node] = 0
        
        # Relax edges |V| - 1 times
        for _ in range(len(graph) - 1):
            for u, v, w in edges:
                if distances[u] + w < distances[v]:
                    distances[v] = distances[u] + w
                    predecessors[v] = u
        
        # Check for negative cycles
        for u, v, w in edges:
            if distances[u] + w < distances[v]:
                # Found negative cycle, trace it
                cycle = trace_cycle(u, v, predecessors)
                if cycle and cycle not in negative_cycles:
                    negative_cycles.append(cycle)
    
    print(f"Found {len(negative_cycles)} negative cycles.")
    return negative_cycles

def trace_cycle(start: str, end: str, predecessors: Dict[str, str]) -> Optional[List[str]]:
    """
    Trace cycle from start to end using predecessors.
    
    Args:
        start: Start node
        end: End node
        predecessors: Predecessor dictionary
    
    Returns:
        Cycle path or None
    """
    visited = set()
    cycle = []
    current = end
    
    while current and current not in visited:
        visited.add(current)
        cycle.append(current)
        current = predecessors[current]
        
        if current == start:
            cycle.append(start)
            return cycle[::-1]
    
    return None

def bellman_ford_fraud_detection(graph: Dict[str, List[Tuple[str, float]]], 
                               start: str, 
                               threshold: float) -> List[Tuple[str, float]]:
    """
    Detect suspicious transaction patterns using Bellman-Ford.
    
    Args:
        graph: Weighted transaction graph
        start: Starting node
        threshold: Distance threshold for suspicion (negative distances are suspicious)
    
    Returns:
        List of suspicious nodes and their distances
    """
    print(f"Detecting suspicious transactions from {start}...")
    
    distances, _ = bellman_ford(graph, start)
    suspicious_nodes = []
    
    for node, distance in distances.items():
        if node != start and distance < threshold:
            suspicious_nodes.append((node, distance))
    
    print(f"Found {len(suspicious_nodes)} suspicious nodes.")
    return sorted(suspicious_nodes, key=lambda x: x[1])

def detect_circular_transfers(graph: Dict[str, List[Tuple[str, float]]]) -> List[Dict]:
    """
    Detect circular money transfers (potential money laundering).
    
    Args:
        graph: Weighted transaction graph
    
    Returns:
        List of circular transfer patterns
    """
    print("Detecting circular money transfers...")
    
    circular_patterns = []
    negative_cycles = detect_negative_cycles(graph)
    
    for cycle in negative_cycles:
        if len(cycle) >= 3:
            # Calculate total weight in cycle
            total_weight = 0
            for i in range(len(cycle) - 1):
                u = cycle[i]
                v = cycle[i + 1]
                
                # Find the weight between u and v
                for neighbor, weight in graph.get(u, []):
                    if neighbor == v:
                        total_weight += weight
                        break
            
            circular_patterns.append({
                'cycle': cycle,
                'total_weight': total_weight,
                'length': len(cycle),
                'is_negative': total_weight < 0
            })
    
    print(f"Found {len(circular_patterns)} circular transfer patterns.")
    return circular_patterns

def analyze_fraud_network(graph: Dict[str, List[Tuple[str, float]]]) -> Dict:
    """
    Analyze fraud network using Bellman-Ford algorithm.
    
    Args:
        graph: Weighted transaction graph
    
    Returns:
        Dictionary with fraud network analysis
    """
    print("Analyzing fraud network structure...")
    
    analysis = {
        'total_nodes': len(graph),
        'negative_edges': 0,
        'positive_edges': 0,
        'suspicious_nodes': [],
        'fraud_clusters': []
    }
    
    # Count edge types
    for node in graph:
        for _, weight in graph.get(node, []):
            if weight < 0:
                analysis['negative_edges'] += 1
            else:
                analysis['positive_edges'] += 1
    
    # Find nodes with many negative outgoing edges
    for node in graph:
        negative_outgoing = sum(1 for _, weight in graph.get(node, []) if weight < 0)
        if negative_outgoing > 0:
            analysis['suspicious_nodes'].append({
                'node': node,
                'negative_outgoing': negative_outgoing,
                'total_outgoing': len(graph.get(node, []))
            })
    
    # Sort suspicious nodes
    analysis['suspicious_nodes'].sort(key=lambda x: x['negative_outgoing'], reverse=True)
    
    # Detect fraud clusters (connected components with negative edges)
    visited = set()
    
    def dfs_fraud_cluster(node: str, cluster: List[str]):
        if node in visited:
            return
        
        visited.add(node)
        cluster.append(node)
        
        for neighbor, weight in graph.get(node, []):
            if weight < 0:  # Only follow negative edges for fraud clusters
                dfs_fraud_cluster(neighbor, cluster)
    
    for node in graph:
        if node not in visited:
            cluster = []
            dfs_fraud_cluster(node, cluster)
            if len(cluster) >= 2:  # Only consider clusters with at least 2 nodes
                analysis['fraud_clusters'].append(cluster)
    
    print(f"Fraud network analysis completed.")
    return analysis

def main():
    """Main function for Bellman-Ford algorithm demonstration."""
    print("=" * 60)
    print("BELLMAN-FORD ALGORITHM FOR FRAUD DETECTION")
    print("DAA College Project - Design and Analysis of Algorithms")
    print("=" * 60)
    
    # Load graph data
    graph_data = load_graph_data()
    if graph_data is None:
        return
    
    # Create weighted graph with potential negative weights
    weighted_graph = create_weighted_graph_with_negatives(graph_data)
    
    # Get a starting node
    if not weighted_graph:
        print("Error: Graph is empty.")
        return
    
    start_node = list(weighted_graph.keys())[0]
    print(f"Using start node: {start_node}")
    
    # Run Bellman-Ford algorithm
    print("\n1. Bellman-Ford Shortest Paths:")
    distances, predecessors = bellman_ford(weighted_graph, start_node)
    
    # Show nodes with negative distances (potentially suspicious)
    negative_nodes = [(node, dist) for node, dist in distances.items() 
                     if dist < 0 and node != start_node]
    
    if negative_nodes:
        print(f"\nFound {len(negative_nodes)} nodes with negative distance (potentially suspicious):")
        for i, (node, distance) in enumerate(sorted(negative_nodes, key=lambda x: x[1])[:10]):
            print(f"  {i+1}. {node}: distance = {distance:.2f}")
    else:
        print("No nodes with negative distance found.")
    
    # Detect negative cycles
    print("\n2. Negative Cycle Detection:")
    negative_cycles = detect_negative_cycles(weighted_graph)
    
    if negative_cycles:
        print(f"\nFound {len(negative_cycles)} negative cycles:")
        for i, cycle in enumerate(negative_cycles[:5]):
            print(f"  Cycle {i+1}: {' -> '.join(cycle)}")
            
            # Calculate cycle weight
            total_weight = 0
            for j in range(len(cycle) - 1):
                u = cycle[j]
                v = cycle[j + 1]
                for neighbor, weight in weighted_graph.get(u, []):
                    if neighbor == v:
                        total_weight += weight
                        break
            
            print(f"    Total weight: {total_weight:.2f}, Length: {len(cycle)}")
    else:
        print("No negative cycles found.")
    
    # Fraud detection with threshold
    print("\n3. Fraud Detection with Bellman-Ford:")
    threshold = 0  # Negative distances are suspicious
    suspicious = bellman_ford_fraud_detection(weighted_graph, start_node, threshold)
    
    if suspicious:
        print(f"\nFound {len(suspicious)} suspicious transactions:")
        for i, (node, distance) in enumerate(suspicious[:10]):
            print(f"  {i+1}. {node}: distance = {distance:.2f}")
    else:
        print("No suspicious transactions found.")
    
    # Detect circular transfers
    print("\n4. Circular Transfer Detection:")
    circular_transfers = detect_circular_transfers(weighted_graph)
    
    if circular_transfers:
        print(f"\nFound {len(circular_transfers)} circular transfer patterns:")
        for i, pattern in enumerate(circular_transfers[:5]):
            print(f"  Pattern {i+1}: {' -> '.join(pattern['cycle'])}")
            print(f"    Total weight: {pattern['total_weight']:.2f}")
            print(f"    Length: {pattern['length']}")
            print(f"    Is negative: {pattern['is_negative']}")
    else:
        print("No circular transfer patterns found.")
    
    # Analyze fraud network
    print("\n5. Fraud Network Analysis:")
    fraud_analysis = analyze_fraud_network(weighted_graph)
    
    print(f"\nFraud Network Analysis Results:")
    print(f"  Total nodes: {fraud_analysis['total_nodes']}")
    print(f"  Negative edges: {fraud_analysis['negative_edges']}")
    print(f"  Positive edges: {fraud_analysis['positive_edges']}")
    print(f"  Fraud clusters: {len(fraud_analysis['fraud_clusters'])}")
    
    if fraud_analysis['suspicious_nodes']:
        print(f"\nTop 5 suspicious nodes (by negative outgoing edges):")
        for i, node_info in enumerate(fraud_analysis['suspicious_nodes'][:5]):
            print(f"  {i+1}. {node_info['node']}: {node_info['negative_outgoing']} negative edges "
                  f"({node_info['negative_outgoing']/node_info['total_outgoing']*100:.1f}%)")
    
    print("\n" + "=" * 60)
    print("BELLMAN-FORD ALGORITHM ANALYSIS COMPLETED!")
    print("=" * 60)
    print("\nKey Insights:")
    print("  1. Bellman-Ford handles negative weights for fraud detection")
    print("  2. Negative cycles indicate circular transaction patterns")
    print("  3. Negative distances suggest suspicious transaction paths")
    print("  4. Circular transfers may indicate money laundering")
    print("  5. Fraud network analysis identifies suspicious clusters")

if __name__ == "__main__":
    main()