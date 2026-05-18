"""
Adapter script to run DAA algorithms with your transaction graph.
"""

import networkx as nx
import pickle

def load_graph():
    """Load the transaction graph."""
    try:
        G = nx.read_gpickle('data/fraud_graph.gpickle')
        print("✓ Graph loaded using nx.read_gpickle")
    except AttributeError:
        with open('data/fraud_graph.gpickle', 'rb') as f:
            G = pickle.load(f)
        print("✓ Graph loaded using pickle")
    
    print(f"  Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
    return G

def run_bfs_demo(G):
    """Run BFS algorithm demo."""
    print("\n" + "=" * 60)
    print("BFS ALGORITHM DEMO")
    print("=" * 60)
    
    # Get a starting node
    merchant_nodes = [n for n, d in G.nodes(data=True) if d.get('type') == 'merchant']
    if not merchant_nodes:
        print("No merchant nodes found")
        return
    
    start_node = merchant_nodes[0]
    print(f"Starting BFS from merchant: {start_node}")
    
    # Simple BFS implementation
    from collections import deque
    
    visited = set()
    queue = deque([(start_node, 0)])  # (node, distance)
    max_depth = 2
    
    print(f"\nBFS traversal (max depth: {max_depth}):")
    
    while queue:
        node, depth = queue.popleft()
        
        if node in visited or depth > max_depth:
            continue
            
        visited.add(node)
        node_type = G.nodes[node].get('type', 'unknown')
        print(f"  Depth {depth}: {node} ({node_type})")
        
        # Add neighbors to queue
        if depth < max_depth:
            for neighbor in G.neighbors(node):
                if neighbor not in visited:
                    queue.append((neighbor, depth + 1))
    
    print(f"\nTotal nodes visited: {len(visited)}")

def run_dfs_demo(G):
    """Run DFS algorithm demo."""
    print("\n" + "=" * 60)
    print("DFS ALGORITHM DEMO")
    print("=" * 60)
    
    # Get a starting node
    card_nodes = [n for n, d in G.nodes(data=True) if d.get('type') == 'card']
    if not card_nodes:
        print("No card nodes found")
        return
    
    start_node = card_nodes[0]
    print(f"Starting DFS from card: {start_node}")
    
    # Simple DFS implementation
    visited = set()
    stack = [(start_node, 0, [start_node])]  # (node, depth, path)
    max_depth = 3
    
    print(f"\nDFS traversal (max depth: {max_depth}):")
    
    while stack:
        node, depth, path = stack.pop()
        
        if node in visited or depth > max_depth:
            continue
            
        visited.add(node)
        node_type = G.nodes[node].get('type', 'unknown')
        
        # Check for suspicious paths (connected to multiple merchants)
        if len(path) >= 3:
            print(f"  Path found (length {len(path)}): {' -> '.join(path)}")
        
        # Add neighbors to stack
        if depth < max_depth:
            for neighbor in G.neighbors(node):
                if neighbor not in visited:
                    stack.append((neighbor, depth + 1, path + [neighbor]))
    
    print(f"\nTotal nodes visited: {len(visited)}")

def analyze_fraud_patterns(G):
    """Analyze fraud patterns in the graph."""
    print("\n" + "=" * 60)
    print("FRAUD PATTERN ANALYSIS")
    print("=" * 60)
    
    # Find fraud edges
    fraud_edges = []
    for u, v, data in G.edges(data=True):
        if data.get('fraud', 0) == 1:
            fraud_edges.append((u, v, data))
    
    print(f"Found {len(fraud_edges)} fraud transactions")
    
    if fraud_edges:
        print("\nSample fraud transactions:")
        for i, (u, v, data) in enumerate(fraud_edges[:5]):
            amount = data.get('amount', 0)
            print(f"  {i+1}. {u} -> {v}: ${amount:.2f}")
        
        # Analyze fraud merchants
        fraud_merchants = {}
        for u, v, data in fraud_edges:
            # Determine which node is the merchant
            if G.nodes[u].get('type') == 'merchant':
                merchant = u
                card = v
            else:
                merchant = v
                card = u
            
            if merchant not in fraud_merchants:
                fraud_merchants[merchant] = []
            fraud_merchants[merchant].append((card, data.get('amount', 0)))
        
        print(f"\nMerchants with fraud transactions: {len(fraud_merchants)}")
        
        if fraud_merchants:
            print("\nTop merchants by fraud count:")
            sorted_merchants = sorted(fraud_merchants.items(), 
                                     key=lambda x: len(x[1]), 
                                     reverse=True)
            
            for i, (merchant, transactions) in enumerate(sorted_merchants[:5]):
                total_amount = sum(amount for _, amount in transactions)
                print(f"  {i+1}. {merchant}: {len(transactions)} fraud transactions, "
                      f"total: ${total_amount:.2f}")

def main():
    """Main function to run all algorithm demos."""
    print("=" * 60)
    print("DAA ALGORITHMS DEMONSTRATION")
    print("DAA College Project - Design and Analysis of Algorithms")
    print("=" * 60)
    
    # Load graph
    G = load_graph()
    
    # Run algorithm demos
    run_bfs_demo(G)
    run_dfs_demo(G)
    analyze_fraud_patterns(G)
    
    print("\n" + "=" * 60)
    print("ALGORITHM DEMOS COMPLETED!")
    print("=" * 60)
    
    print("\nYou have successfully:")
    print("  1. Created a transaction graph from Kaggle data")
    print("  2. Implemented BFS for graph traversal")
    print("  3. Implemented DFS for path finding")
    print("  4. Analyzed fraud patterns in the network")
    
    print("\nTo run other algorithms (Dijkstra, Bellman-Ford, etc.):")
    print("  Update the algorithm scripts to load your graph:")
    print("  G = nx.read_gpickle('data/fraud_graph.gpickle')")

if __name__ == "__main__":
    main()