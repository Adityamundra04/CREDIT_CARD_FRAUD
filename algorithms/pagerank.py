"""
PageRank algorithm for identifying important/suspicious nodes in transaction graphs.
DAA College Project - Design and Analysis of Algorithms
"""

import json
import numpy as np
from typing import Dict, List, Tuple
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

def pagerank(graph: Dict[str, List[str]], 
            damping_factor: float = 0.85, 
            max_iterations: int = 100,
            tolerance: float = 1e-6) -> Dict[str, float]:
    """
    Compute PageRank scores for nodes in transaction graph.
    
    Args:
        graph: Transaction graph {node: [neighbors, ...]}
        damping_factor: Probability of following links (default: 0.85)
        max_iterations: Maximum number of iterations
        tolerance: Convergence tolerance
    
    Returns:
        Dictionary of PageRank scores for each node
    """
    print("Computing PageRank scores...")
    
    # Get all nodes
    nodes = list(graph.keys())
    node_index = {node: i for i, node in enumerate(nodes)}
    n = len(nodes)
    
    # Initialize PageRank vector
    pr = np.ones(n) / n
    
    # Create transition matrix
    M = np.zeros((n, n))
    
    for node, neighbors in graph.items():
        i = node_index[node]
        if neighbors:
            # Distribute rank equally among outgoing links
            for neighbor in neighbors:
                if neighbor in node_index:
                    j = node_index[neighbor]
                    M[j, i] = 1.0 / len(neighbors)
        else:
            # Handle dangling nodes (no outgoing links)
            M[:, i] = 1.0 / n
    
    # Add damping factor
    M = damping_factor * M + (1 - damping_factor) / n
    
    # Power iteration
    for iteration in range(max_iterations):
        new_pr = M @ pr
        
        # Check convergence
        if np.linalg.norm(new_pr - pr, 1) < tolerance:
            print(f"PageRank converged after {iteration + 1} iterations")
            break
        
        pr = new_pr
    
    # Convert back to dictionary
    pagerank_scores = {node: pr[i] for node, i in node_index.items()}
    
    print(f"PageRank computation completed for {n} nodes.")
    return pagerank_scores

def identify_suspicious_accounts(graph: Dict[str, List[str]], 
                               pagerank_scores: Dict[str, float],
                               threshold: float = 0.1) -> List[Tuple[str, float]]:
    """
    Identify suspicious accounts based on PageRank scores.
    
    Args:
        graph: Transaction graph
        pagerank_scores: PageRank scores for each node
        threshold: Score threshold for suspicion
    
    Returns:
        List of suspicious accounts and their scores
    """
    print(f"Identifying suspicious accounts (threshold: {threshold})...")
    
    suspicious_accounts = []
    
    for node, score in pagerank_scores.items():
        if score > threshold:
            suspicious_accounts.append((node, score))
    
    print(f"Found {len(suspicious_accounts)} suspicious accounts above threshold.")
    return sorted(suspicious_accounts, key=lambda x: x[1], reverse=True)

def pagerank_with_weights(graph_data: Dict,
                         damping_factor: float = 0.85,
                         max_iterations: int = 100,
                         tolerance: float = 1e-6) -> Dict[str, float]:
    """
    Compute weighted PageRank for transaction graphs.
    
    Args:
        graph_data: Graph data with edge attributes
        damping_factor: Probability of following links
        max_iterations: Maximum number of iterations
        tolerance: Convergence tolerance
    
    Returns:
        Dictionary of weighted PageRank scores
    """
    print("Computing weighted PageRank scores...")
    
    # Create weighted adjacency list
    weighted_adjacency = {}
    for edge in graph_data['edges']:
        source = edge['source']
        target = edge['target']
        amount = edge.get('amount', 1.0)  # Default weight
        
        if source not in weighted_adjacency:
            weighted_adjacency[source] = []
        
        weighted_adjacency[source].append((target, amount))
    
    # Get all nodes
    nodes = list(weighted_adjacency.keys())
    # Add nodes that only appear as targets
    for edge in graph_data['edges']:
        if edge['target'] not in nodes:
            nodes.append(edge['target'])
            weighted_adjacency[edge['target']] = []  # Empty list for nodes with no outgoing edges
    
    node_index = {node: i for i, node in enumerate(nodes)}
    n = len(nodes)
    
    # Initialize PageRank vector
    pr = np.ones(n) / n
    
    # Create weighted transition matrix
    M = np.zeros((n, n))
    
    for node, neighbors in weighted_adjacency.items():
        i = node_index[node]
        if neighbors:
            total_weight = sum(weight for _, weight in neighbors)
            
            for neighbor, weight in neighbors:
                if neighbor in node_index:
                    j = node_index[neighbor]
                    M[j, i] = weight / total_weight
        else:
            # Handle dangling nodes
            M[:, i] = 1.0 / n
    
    # Add damping factor
    M = damping_factor * M + (1 - damping_factor) / n
    
    # Power iteration
    for iteration in range(max_iterations):
        new_pr = M @ pr
        
        if np.linalg.norm(new_pr - pr, 1) < tolerance:
            print(f"Weighted PageRank converged after {iteration + 1} iterations")
            break
        
        pr = new_pr
    
    # Convert back to dictionary
    pagerank_scores = {node: pr[i] for node, i in node_index.items()}
    
    print(f"Weighted PageRank computation completed for {n} nodes.")
    return pagerank_scores

def detect_money_mules(graph: Dict[str, List[str]], 
                      pagerank_scores: Dict[str, float]) -> List[Dict]:
    """
    Detect potential money mules using PageRank and degree analysis.
    
    Args:
        graph: Transaction graph
        pagerank_scores: PageRank scores
    
    Returns:
        List of potential money mules
    """
    print("Detecting potential money mules...")
    
    # Calculate in-degree and out-degree
    in_degree = {node: 0 for node in graph}
    out_degree = {node: len(neighbors) for node, neighbors in graph.items()}
    
    for node, neighbors in graph.items():
        for neighbor in neighbors:
            in_degree[neighbor] = in_degree.get(neighbor, 0) + 1
    
    money_mules = []
    
    for node in graph:
        score = pagerank_scores.get(node, 0)
        in_deg = in_degree.get(node, 0)
        out_deg = out_degree.get(node, 0)
        
        # Money mule characteristics:
        # 1. High PageRank (central in network)
        # 2. High in-degree (receiving from many)
        # 3. High out-degree (sending to many)
        # 4. Balanced in/out ratio
        if (score > 0.05 and 
            in_deg > 3 and 
            out_deg > 3 and
            0.5 <= in_deg / max(out_deg, 1) <= 2.0):
            
            money_mules.append({
                'node': node,
                'pagerank': score,
                'in_degree': in_deg,
                'out_degree': out_deg,
                'ratio': in_deg / max(out_deg, 1),
                'total_degree': in_deg + out_deg
            })
    
    print(f"Found {len(money_mules)} potential money mules.")
    return sorted(money_mules, key=lambda x: x['pagerank'], reverse=True)

def analyze_network_hubs(graph: Dict[str, List[str]], 
                        pagerank_scores: Dict[str, float]) -> Dict:
    """
    Analyze network hubs using PageRank.
    
    Args:
        graph: Transaction graph
        pagerank_scores: PageRank scores
    
    Returns:
        Dictionary with hub analysis
    """
    print("Analyzing network hubs...")
    
    hub_analysis = {
        'total_nodes': len(graph),
        'hubs': [],
        'authorities': [],
        'isolated_nodes': 0
    }
    
    # Calculate degrees
    in_degree = {node: 0 for node in graph}
    out_degree = {node: len(neighbors) for node, neighbors in graph.items()}
    
    for node, neighbors in graph.items():
        for neighbor in neighbors:
            in_degree[neighbor] = in_degree.get(neighbor, 0) + 1
    
    # Identify hubs (high out-degree, high PageRank)
    for node in graph:
        score = pagerank_scores.get(node, 0)
        out_deg = out_degree.get(node, 0)
        in_deg = in_degree.get(node, 0)
        
        if out_deg > 5 and score > 0.05:
            hub_analysis['hubs'].append({
                'node': node,
                'pagerank': score,
                'out_degree': out_deg,
                'in_degree': in_deg,
                'hub_score': score * out_deg
            })
        
        # Identify authorities (high in-degree, high PageRank)
        if in_deg > 5 and score > 0.05:
            hub_analysis['authorities'].append({
                'node': node,
                'pagerank': score,
                'in_degree': in_deg,
                'out_degree': out_deg,
                'authority_score': score * in_deg
            })
        
        # Count isolated nodes
        if in_deg == 0 and out_deg == 0:
            hub_analysis['isolated_nodes'] += 1
    
    # Sort hubs and authorities
    hub_analysis['hubs'].sort(key=lambda x: x['hub_score'], reverse=True)
    hub_analysis['authorities'].sort(key=lambda x: x['authority_score'], reverse=True)
    
    print(f"Hub analysis completed. Found {len(hub_analysis['hubs'])} hubs and "
          f"{len(hub_analysis['authorities'])} authorities.")
    
    return hub_analysis

def main():
    """Main function for PageRank algorithm demonstration."""
    print("=" * 60)
    print("PAGERANK ALGORITHM FOR FRAUD DETECTION")
    print("DAA College Project - Design and Analysis of Algorithms")
    print("=" * 60)
    
    # Load graph data
    graph_data = load_graph_data()
    if graph_data is None:
        return
    
    # Create adjacency list
    adjacency_list = create_adjacency_list(graph_data)
    
    if not adjacency_list:
        print("Error: Graph is empty.")
        return
    
    # Compute PageRank
    print("\n1. Computing PageRank Scores:")
    pagerank_scores = pagerank(adjacency_list)
    
    # Show top nodes by PageRank
    top_nodes = sorted(pagerank_scores.items(), key=lambda x: x[1], reverse=True)[:10]
    
    print(f"\nTop 10 nodes by PageRank:")
    for i, (node, score) in enumerate(top_nodes):
        print(f"  {i+1}. {node}: PageRank = {score:.6f}")
    
    # Identify suspicious accounts
    print("\n2. Identifying Suspicious Accounts:")
    threshold = 0.001  # Adjust based on your data
    suspicious_accounts = identify_suspicious_accounts(adjacency_list, pagerank_scores, threshold)
    
    if suspicious_accounts:
        print(f"\nFound {len(suspicious_accounts)} suspicious accounts (threshold: {threshold}):")
        for i, (node, score) in enumerate(suspicious_accounts[:10]):
            print(f"  {i+1}. {node}: PageRank = {score:.6f}")
    else:
        print(f"No suspicious accounts found above threshold {threshold}.")
    
    # Compute weighted PageRank
    print("\n3. Computing Weighted PageRank:")
    weighted_scores = pagerank_with_weights(graph_data)
    
    top_weighted = sorted(weighted_scores.items(), key=lambda x: x[1], reverse=True)[:10]
    
    print(f"\nTop 10 nodes by Weighted PageRank:")
    for i, (node, score) in enumerate(top_weighted):
        print(f"  {i+1}. {node}: Weighted PageRank = {score:.6f}")
    
    # Detect money mules
    print("\n4. Detecting Potential Money Mules:")
    money_mules = detect_money_mules(adjacency_list, pagerank_scores)
    
    if money_mules:
        print(f"\nFound {len(money_mules)} potential money mules:")
        for i, mule in enumerate(money_mules[:10]):
            print(f"  {i+1}. {mule['node']}:")
            print(f"     PageRank: {mule['pagerank']:.6f}")
            print(f"     In-degree: {mule['in_degree']}, Out-degree: {mule['out_degree']}")
            print(f"     Ratio: {mule['ratio']:.2f}")
    else:
        print("No potential money mules detected.")
    
    # Analyze network hubs
    print("\n5. Analyzing Network Hubs:")
    hub_analysis = analyze_network_hubs(adjacency_list, pagerank_scores)
    
    print(f"\nNetwork Hub Analysis Results:")
    print(f"  Total nodes: {hub_analysis['total_nodes']}")
    print(f"  Hubs found: {len(hub_analysis['hubs'])}")
    print(f"  Authorities found: {len(hub_analysis['authorities'])}")
    print(f"  Isolated nodes: {hub_analysis['isolated_nodes']}")
    
    if hub_analysis['hubs']:
        print(f"\nTop 5 Hubs (by hub score):")
        for i, hub in enumerate(hub_analysis['hubs'][:5]):
            print(f"  {i+1}. {hub['node']}: hub score = {hub['hub_score']:.4f}, "
                  f"out-degree = {hub['out_degree']}")
    
    if hub_analysis['authorities']:
        print(f"\nTop 5 Authorities (by authority score):")
        for i, auth in enumerate(hub_analysis['authorities'][:5]):
            print(f"  {i+1}. {auth['node']}: authority score = {auth['authority_score']:.4f}, "
                  f"in-degree = {auth['in_degree']}")
    
    print("\n" + "=" * 60)
    print("PAGERANK ANALYSIS COMPLETED!")
    print("=" * 60)
    print("\nKey Insights:")
    print("  1. PageRank identifies important nodes in transaction network")
    print("  2. High PageRank nodes may be suspicious or central")
    print("  3. Weighted PageRank considers transaction amounts")
    print("  4. Money mules show balanced in/out degree with high centrality")
    print("  5. Hub analysis reveals key players in fraud network")

if __name__ == "__main__":
    main()