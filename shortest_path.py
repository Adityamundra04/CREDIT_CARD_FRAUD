"""
Shortest Path Algorithms for Fraud Detection
Implements Dijkstra and Bellman-Ford from scratch for analyzing fraud networks.
"""

import heapq
import pickle
from collections import defaultdict
from typing import Tuple, List, Dict, Set


def dijkstra_risk_path(G, source, target) -> Tuple[List, float, int]:
    """
    Dijkstra's algorithm to find the path with MAXIMUM total transaction amount (highest financial risk).
    
    Since Dijkstra finds minimum paths, we negate edge weights (amounts).
    Edge weight = transaction amount (negated for max-finding).
    
    Args:
        G: NetworkX graph with 'amount' attribute on edges
        source: Starting card node
        target: Destination card node
    
    Returns:
        path: List of nodes from source to target
        total_risk_amount: Sum of transaction amounts on the path
        number_of_hops: Number of edges in the path
    
    Time Complexity: O((V + E) log V) where V = vertices, E = edges
    Space Complexity: O(V)
    """
    
    # Initialize distances with infinity, except source
    distances = {node: float('inf') for node in G.nodes()}
    distances[source] = 0
    
    # Track predecessors for path reconstruction
    predecessors = {node: None for node in G.nodes()}
    
    # Min-heap: (distance, node)
    # We use negative distances because we want maximum, but Dijkstra finds minimum
    heap = [(0, source)]
    visited = set()
    
    while heap:
        current_dist, current_node = heapq.heappop(heap)
        
        # Skip if already visited
        if current_node in visited:
            continue
        
        visited.add(current_node)
        
        # Early termination if we reached target
        if current_node == target:
            break
        
        # Relax edges
        for neighbor in G.neighbors(current_node):
            if neighbor not in visited:
                # Get edge weight (amount) and negate it for max-finding
                edge_data = G[current_node][neighbor]
                amount = edge_data.get('amount', 0)
                negated_weight = -amount  # Negate for maximum
                
                new_dist = current_dist + negated_weight
                
                # If we found a shorter path (more negative = higher actual amount)
                if new_dist < distances[neighbor]:
                    distances[neighbor] = new_dist
                    predecessors[neighbor] = current_node
                    heapq.heappush(heap, (new_dist, neighbor))
    
    # Reconstruct path
    path = []
    current = target
    while current is not None:
        path.append(current)
        current = predecessors[current]
    path.reverse()
    
    # Calculate total risk amount (negate back to positive)
    total_risk_amount = -distances[target] if distances[target] != float('inf') else 0
    
    # Calculate number of hops
    number_of_hops = len(path) - 1 if len(path) > 0 else 0
    
    return path, total_risk_amount, number_of_hops


def bellman_ford_fraud(G, source, max_iterations=None, sample_edges=False) -> Tuple[Dict, bool, Set]:
    """
    Bellman-Ford algorithm to detect negative-weight cycles (cyclic fraud rings).
    
    Edge weights:
        - +amount if fraud=1 (fraudulent transaction)
        - -amount if fraud=0 (legitimate transaction)
    
    This allows detection of fraud cycles where fraudsters create rings of transactions.
    
    Args:
        G: NetworkX graph with 'amount' and 'fraud' attributes on edges
        source: Starting card node
        max_iterations: Limit iterations for large graphs (default: min(V-1, 50))
        sample_edges: If True, sample edges for faster computation on large graphs
    
    Returns:
        distances: Dict mapping each node to shortest distance from source
        negative_cycle_detected: Boolean indicating if a negative cycle exists
        cycle_nodes: Set of nodes involved in negative cycle (empty if none)
    
    Time Complexity: O(V * E) where V = vertices, E = edges (or O(V * E_sampled) if sampled)
    Space Complexity: O(V)
    """
    
    # Initialize distances
    distances = {node: float('inf') for node in G.nodes()}
    distances[source] = 0
    
    # Track predecessors for cycle detection
    predecessors = {node: None for node in G.nodes()}
    
    # Get edges - sample if graph is very large
    edges_list = list(G.edges(data=True))
    num_vertices = G.number_of_nodes()
    num_edges = len(edges_list)
    
    # For very large graphs, sample edges
    if sample_edges and num_edges > 50000:
        import random
        edges_list = random.sample(edges_list, min(50000, num_edges))
    
    # Relaxation phase: limited iterations
    if max_iterations is None:
        max_iterations = min(num_vertices - 1, 50)
    
    for iteration in range(max_iterations):
        relaxed = False
        for u, v, data in edges_list:
            amount = data.get('amount', 0)
            fraud = data.get('fraud', 0)
            
            # Weight: +amount if fraud, -amount if legitimate
            weight = amount if fraud == 1 else -amount
            
            # Relax edge (u, v)
            if distances[u] != float('inf') and distances[u] + weight < distances[v]:
                distances[v] = distances[u] + weight
                predecessors[v] = u
                relaxed = True
            
            # Relax edge (v, u) - undirected graph
            if distances[v] != float('inf') and distances[v] + weight < distances[u]:
                distances[u] = distances[v] + weight
                predecessors[u] = v
                relaxed = True
        
        # Early termination if no relaxations occurred
        if not relaxed:
            break
    
    # Detection phase: Check for negative cycles (use full edge list)
    negative_cycle_detected = False
    cycle_nodes = set()
    
    for u, v, data in G.edges(data=True):
        amount = data.get('amount', 0)
        fraud = data.get('fraud', 0)
        weight = amount if fraud == 1 else -amount
        
        # Check if edge can still be relaxed (indicates negative cycle)
        if distances[u] != float('inf') and distances[u] + weight < distances[v]:
            negative_cycle_detected = True
            cycle_nodes.add(u)
            cycle_nodes.add(v)
        
        if distances[v] != float('inf') and distances[v] + weight < distances[u]:
            negative_cycle_detected = True
            cycle_nodes.add(u)
            cycle_nodes.add(v)
    
    return distances, negative_cycle_detected, cycle_nodes


def compare_paths(G, card1, card2):
    """
    Run both Dijkstra and Bellman-Ford algorithms between two cards and compare results.
    
    Args:
        G: NetworkX fraud graph
        card1: First card node
        card2: Second card node
    """
    
    print("\n" + "="*80)
    print(f"COMPARING SHORTEST PATH ALGORITHMS: {card1} → {card2}")
    print("="*80)
    
    # Run Dijkstra
    print("\n[1] DIJKSTRA'S ALGORITHM (Maximum Risk Path)")
    print("-" * 80)
    dijkstra_path, dijkstra_risk, dijkstra_hops = dijkstra_risk_path(G, card1, card2)
    
    if dijkstra_path and dijkstra_path[0] == card1:
        print(f"Path found: {' → '.join(dijkstra_path)}")
        print(f"Total Risk Amount: ${dijkstra_risk:.2f}")
        print(f"Number of Hops: {dijkstra_hops}")
    else:
        print(f"No path found between {card1} and {card2}")
    
    # Run Bellman-Ford with sampling
    print("\n[2] BELLMAN-FORD ALGORITHM (Fraud Cycle Detection)")
    print("-" * 80)
    print("Running with edge sampling for large graph...")
    distances, cycle_detected, cycle_nodes = bellman_ford_fraud(G, card1, sample_edges=True)
    
    if card2 in distances and distances[card2] != float('inf'):
        print(f"Shortest distance from {card1} to {card2}: {distances[card2]:.2f}")
    else:
        print(f"Node {card2} not reachable from {card1}")
    
    if cycle_detected:
        print(f"⚠️  NEGATIVE CYCLE DETECTED (Fraud Ring)!")
        cycle_list = list(cycle_nodes)[:5]
        print(f"Sample nodes in cycle: {cycle_list}...")
        print(f"Total nodes in cycle: {len(cycle_nodes)}")
    else:
        print(f"✓ No negative cycles detected")
    
    # Comparison and explanation
    print("\n" + "="*80)
    print("ALGORITHM COMPARISON & USE CASES")
    print("="*80)
    
    print("""
DIJKSTRA'S ALGORITHM:
  ✓ Use when: Finding the path with MAXIMUM financial risk
  ✓ Finds: Single-source shortest paths (or longest in our case)
  ✓ Handles: Only non-negative weights (we negate amounts)
  ✓ Time: O((V + E) log V) - FASTER
  ✓ Best for: Identifying high-value fraud chains, risk assessment
  
  Example: "Which path from Card A to Card B has the highest total transaction amount?"
  
BELLMAN-FORD ALGORITHM:
  ✓ Use when: Detecting NEGATIVE CYCLES (fraud rings)
  ✓ Finds: Single-source shortest paths with cycle detection
  ✓ Handles: Negative weights (fraud transactions are negative)
  ✓ Time: O(V * E) - SLOWER but more powerful
  ✓ Best for: Detecting cyclic fraud patterns, money laundering rings
  
  Example: "Are there circular fraud patterns where fraudsters create transaction loops?"
  
KEY DIFFERENCE:
  • Dijkstra: Greedy approach, assumes no negative cycles, optimal for DAGs
  • Bellman-Ford: Dynamic programming, detects negative cycles, works with negative weights
  
FRAUD DETECTION CONTEXT:
  • Dijkstra finds high-risk linear paths (card A → merchant → card B)
  • Bellman-Ford finds fraud rings (card A → merchant → card B → back to A)
  • Use BOTH: Dijkstra for risk scoring, Bellman-Ford for ring detection
""")


def main():
    """Load graph and run all algorithms."""
    
    print("\n" + "="*80)
    print("FRAUD DETECTION: SHORTEST PATH ANALYSIS")
    print("="*80)
    
    # Load the fraud graph
    print("\nLoading fraud graph from data/fraud_graph.gpickle...")
    with open('data/fraud_graph.gpickle', 'rb') as f:
        G = pickle.load(f)
    
    print(f"✓ Graph loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    # Find two fraud-related cards
    # Get cards with highest fraud probability
    fraud_cards = []
    for node in G.nodes():
        if node.startswith('CARD_'):
            # Check edges for fraud
            fraud_edges = [data for _, _, data in G.edges(node, data=True) if data.get('fraud', 0) == 1]
            if fraud_edges:
                fraud_cards.append((node, len(fraud_edges)))
    
    if len(fraud_cards) < 2:
        print("Not enough fraud cards found. Using first two cards.")
        card1, card2 = list(G.nodes())[:2]
    else:
        # Sort by fraud count and pick top 2
        fraud_cards.sort(key=lambda x: x[1], reverse=True)
        card1 = fraud_cards[0][0]
        card2 = fraud_cards[1][0]
    
    print(f"\nSelected cards for analysis:")
    print(f"  Card 1: {card1}")
    print(f"  Card 2: {card2}")
    
    # Run comparison
    compare_paths(G, card1, card2)
    
    print("\n" + "="*80)
    print("Analysis complete!")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
