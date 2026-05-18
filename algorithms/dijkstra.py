"""
Dijkstra's algorithm for finding shortest paths in weighted transaction graphs.
DAA College Project - Design and Analysis of Algorithms
"""

import json
import heapq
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

def create_weighted_graph(graph_data: Dict) -> Dict[str, List[Tuple[str, float]]]:
    """
    Create weighted adjacency list from graph data.
    
    Args:
        graph_data: Dictionary with graph data
    
    Returns:
        Weighted adjacency list {node: [(neighbor, weight), ...]}
    """
    weighted_graph = {}
    
    for edge in graph_data['edges']:
        source = edge['source']
        target = edge['target']
        amount = edge.get('amount', 1.0)  # Default weight of 1 if amount not available
        
        # Use inverse of amount as weight (smaller amount = shorter path)
        # Or use amount directly depending on the analysis goal
        weight = amount  # Using amount directly for this example
        
        if source not in weighted_graph:
            weighted_graph[source] = []
        
        weighted_graph[source].append((target, weight))
        
        # Ensure target node exists in graph even if no outgoing edges
        if target not in weighted_graph:
            weighted_graph[target] = []
    
    return weighted_graph

def dijkstra_shortest_paths(graph: Dict[str, List[Tuple[str, float]]], start: str) -> Dict[str, float]:
    """
    Find shortest paths from start node to all other nodes.
    
    Args:
        graph: Weighted transaction graph {node: [(neighbor, weight), ...]}
        start: Starting node
    
    Returns:
        Dictionary of shortest distances to each node
    """
    print(f"Running Dijkstra's algorithm from node {start}...")
    
    distances = {node: float('inf') for node in graph}
    distances[start] = 0
    priority_queue = [(0, start)]
    
    while priority_queue:
        current_distance, current_node = heapq.heappop(priority_queue)
        
        if current_distance > distances[current_node]:
            continue
            
        for neighbor, weight in graph.get(current_node, []):
            distance = current_distance + weight
            
            if distance < distances[neighbor]:
                distances[neighbor] = distance
                heapq.heappush(priority_queue, (distance, neighbor))
    
    print(f"Dijkstra's algorithm completed. Calculated distances to {len(distances)} nodes.")
    return distances

def dijkstra_fraud_detection(graph: Dict[str, List[Tuple[str, float]]], 
                           start: str, 
                           threshold: float) -> List[Tuple[str, float]]:
    """
    Detect suspicious transaction paths using Dijkstra's algorithm.
    
    Args:
        graph: Weighted transaction graph
        start: Starting node
        threshold: Distance threshold for suspicion
    
    Returns:
        List of suspicious nodes and their distances
    """
    print(f"Detecting suspicious transactions from {start} with threshold {threshold}...")
    
    distances = dijkstra_shortest_paths(graph, start)
    suspicious_nodes = []
    
    for node, distance in distances.items():
        if node != start and distance < threshold:
            suspicious_nodes.append((node, distance))
    
    print(f"Found {len(suspicious_nodes)} suspicious nodes within threshold {threshold}.")
    return sorted(suspicious_nodes, key=lambda x: x[1])

def dijkstra_find_central_nodes(graph: Dict[str, List[Tuple[str, float]]]) -> List[Tuple[str, float]]:
    """
    Find central nodes in transaction graph using Dijkstra's algorithm.
    
    Args:
        graph: Weighted transaction graph
    
    Returns:
        List of nodes sorted by centrality (average shortest path length)
    """
    print("Finding central nodes using Dijkstra's algorithm...")
    
    centrality_scores = {}
    total_nodes = len(graph)
    
    for i, node in enumerate(graph):
        if i % 10 == 0:  # Progress indicator
            print(f"  Processing node {i+1}/{total_nodes}...")
        
        distances = dijkstra_shortest_paths(graph, node)
        valid_distances = [d for d in distances.values() if d != float('inf')]
        
        if valid_distances:
            centrality_scores[node] = sum(valid_distances) / len(valid_distances)
        else:
            centrality_scores[node] = float('inf')
    
    # Sort by centrality (lower score = more central)
    sorted_centrality = sorted(centrality_scores.items(), key=lambda x: x[1])
    
    print(f"Centrality analysis completed for {total_nodes} nodes.")
    return sorted_centrality

def dijkstra_detect_rapid_transfers(graph: Dict[str, List[Tuple[str, float]]], 
                                  time_window: float) -> List[Dict]:
    """
    Detect rapid money transfers using Dijkstra's algorithm.
    
    Args:
        graph: Weighted transaction graph (weights represent time)
        time_window: Time window for rapid transfers
    
    Returns:
        List of rapid transfer paths
    """
    print(f"Detecting rapid transfers within time window {time_window}...")
    
    rapid_paths = []
    
    for i, start_node in enumerate(graph):
        if i % 20 == 0:  # Progress indicator
            print(f"  Processing start node {i+1}/{len(graph)}...")
        
        distances = dijkstra_shortest_paths(graph, start_node)
        
        for end_node, total_time in distances.items():
            if end_node != start_node and total_time <= time_window:
                # Reconstruct path
                path = reconstruct_path(graph, start_node, end_node, distances)
                if path:
                    rapid_paths.append({
                        'path': path,
                        'total_time': total_time,
                        'start': start_node,
                        'end': end_node,
                        'hops': len(path) - 1
                    })
    
    print(f"Found {len(rapid_paths)} rapid transfer paths within time window {time_window}.")
    return rapid_paths

def reconstruct_path(graph: Dict[str, List[Tuple[str, float]]], 
                    start: str, 
                    end: str, 
                    distances: Dict[str, float]) -> Optional[List[str]]:
    """
    Reconstruct shortest path from start to end.
    
    Args:
        graph: Weighted transaction graph
        start: Starting node
        end: Ending node
        distances: Shortest distances from start
    
    Returns:
        Shortest path from start to end, or None if no path exists
    """
    if distances[end] == float('inf'):
        return None
    
    path = [end]
    current = end
    
    while current != start:
        found = False
        for neighbor, weight in graph.get(current, []):
            if distances[current] == distances[neighbor] + weight:
                path.append(neighbor)
                current = neighbor
                found = True
                break
        
        if not found:
            return None
    
    return path[::-1]

def dijkstra_analyze_transaction_efficiency(graph: Dict[str, List[Tuple[str, float]]]) -> Dict:
    """
    Analyze transaction efficiency using Dijkstra's algorithm.
    
    Args:
        graph: Weighted transaction graph
    
    Returns:
        Dictionary with efficiency analysis
    """
    print("Analyzing transaction efficiency...")
    
    efficiency_metrics = {
        'total_nodes': len(graph),
        'reachable_pairs': 0,
        'total_path_length': 0,
        'average_path_length': 0,
        'diameter': 0,
        'efficient_paths': []
    }
    
    # Sample nodes for efficiency analysis (limit to first 20 for performance)
    sample_nodes = list(graph.keys())[:min(20, len(graph))]
    
    for i, start_node in enumerate(sample_nodes):
        distances = dijkstra_shortest_paths(graph, start_node)
        
        for end_node, distance in distances.items():
            if end_node != start_node and distance != float('inf'):
                efficiency_metrics['reachable_pairs'] += 1
                efficiency_metrics['total_path_length'] += distance
                efficiency_metrics['diameter'] = max(efficiency_metrics['diameter'], distance)
                
                # Record efficient paths (short distance for high amount)
                if distance < 100:  # Threshold for efficiency
                    path = reconstruct_path(graph, start_node, end_node, distances)
                    if path:
                        efficiency_metrics['efficient_paths'].append({
                            'start': start_node,
                            'end': end_node,
                            'distance': distance,
                            'path': path
                        })
    
    if efficiency_metrics['reachable_pairs'] > 0:
        efficiency_metrics['average_path_length'] = (
            efficiency_metrics['total_path_length'] / efficiency_metrics['reachable_pairs']
        )
    
    print(f"Efficiency analysis completed for {len(sample_nodes)} sample nodes.")
    return efficiency_metrics

def main():
    """Main function for Dijkstra's algorithm demonstration."""
    print("=" * 60)
    print("DIJKSTRA'S ALGORITHM FOR FRAUD DETECTION")
    print("DAA College Project - Design and Analysis of Algorithms")
    print("=" * 60)
    
    # Load graph data
    graph_data = load_graph_data()
    if graph_data is None:
        return
    
    # Create weighted graph
    weighted_graph = create_weighted_graph(graph_data)
    
    # Get a starting node
    if not weighted_graph:
        print("Error: Graph is empty.")
        return
    
    start_node = list(weighted_graph.keys())[0]
    print(f"Using start node: {start_node}")
    
    # Run Dijkstra's algorithm
    print("\n1. Shortest Paths from Start Node:")
    distances = dijkstra_shortest_paths(weighted_graph, start_node)
    
    # Show closest nodes
    closest_nodes = sorted([(node, dist) for node, dist in distances.items() 
                          if dist != float('inf') and node != start_node], 
                         key=lambda x: x[1])
    
    print(f"\nTop 10 closest nodes to {start_node}:")
    for i, (node, distance) in enumerate(closest_nodes[:10]):
        print(f"  {i+1}. {node}: distance = {distance:.2f}")
    
    # Fraud detection with threshold
    print("\n2. Fraud Detection with Distance Threshold:")
    threshold = 1000  # Example threshold
    suspicious = dijkstra_fraud_detection(weighted_graph, start_node, threshold)
    
    if suspicious:
        print(f"\nFound {len(suspicious)} suspicious nodes within threshold {threshold}:")
        for i, (node, distance) in enumerate(suspicious[:10]):
            print(f"  {i+1}. {node}: distance = {distance:.2f}")
    else:
        print(f"No suspicious nodes found within threshold {threshold}.")
    
    # Find central nodes
    print("\n3. Centrality Analysis:")
    central_nodes = dijkstra_find_central_nodes(weighted_graph)
    
    print(f"\nTop 10 most central nodes (lowest average distance):")
    for i, (node, centrality) in enumerate(central_nodes[:10]):
        if centrality != float('inf'):
            print(f"  {i+1}. {node}: average distance = {centrality:.2f}")
    
    # Detect rapid transfers
    print("\n4. Rapid Transfer Detection:")
    time_window = 500  # Example time window
    rapid_transfers = dijkstra_detect_rapid_transfers(weighted_graph, time_window)
    
    if rapid_transfers:
        print(f"\nFound {len(rapid_transfers)} rapid transfers within time window {time_window}.")
        print("Top 5 rapid transfers:")
        for i, transfer in enumerate(rapid_transfers[:5]):
            print(f"  {i+1}. {transfer['start']} -> {transfer['end']}")
            print(f"     Time: {transfer['total_time']:.2f}, Hops: {transfer['hops']}")
            print(f"     Path: {' -> '.join(transfer['path'])}")
    else:
        print(f"No rapid transfers found within time window {time_window}.")
    
    # Analyze transaction efficiency
    print("\n5. Transaction Efficiency Analysis:")
    efficiency = dijkstra_analyze_transaction_efficiency(weighted_graph)
    
    print(f"\nEfficiency Metrics:")
    print(f"  Total nodes analyzed: {efficiency['total_nodes']}")
    print(f"  Reachable node pairs: {efficiency['reachable_pairs']}")
    print(f"  Average path length: {efficiency['average_path_length']:.2f}")
    print(f"  Network diameter: {efficiency['diameter']:.2f}")
    print(f"  Efficient paths found: {len(efficiency['efficient_paths'])}")
    
    print("\n" + "=" * 60)
    print("DIJKSTRA'S ALGORITHM ANALYSIS COMPLETED!")
    print("=" * 60)
    print("\nKey Insights:")
    print("  1. Dijkstra's algorithm finds shortest transaction paths")
    print("  2. Distance thresholds help identify suspicious transactions")
    print("  3. Centrality analysis identifies key nodes in transaction network")
    print("  4. Rapid transfer detection finds quick money movement")
    print("  5. Efficiency analysis evaluates transaction network performance")

if __name__ == "__main__":
    main()