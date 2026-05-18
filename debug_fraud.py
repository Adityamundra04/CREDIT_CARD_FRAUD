"""Debug script to check fraud edges."""

import pickle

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

def check_fraud_edges(G, node: str):
    """Check fraud edges for a specific node."""
    print(f"\nChecking fraud edges for node: {node}")
    
    fraud_edges = []
    for neighbor in G.neighbors(node):
        edge_data = G.get_edge_data(node, neighbor)
        if edge_data.get('fraud', 0) == 1:
            fraud_edges.append((neighbor, edge_data.get('amount', 0)))
    
    print(f"  Node type: {G.nodes[node].get('type', 'unknown')}")
    print(f"  Total neighbors: {len(list(G.neighbors(node)))}")
    print(f"  Fraud edges: {len(fraud_edges)}")
    
    if fraud_edges:
        print("  Fraud connections:")
        for neighbor, amount in fraud_edges[:5]:  # Show first 5
            neighbor_type = G.nodes[neighbor].get('type', 'unknown')
            print(f"    -> {neighbor} ({neighbor_type}): ${amount:.2f}")
    else:
        print("  No fraud edges found for this node")
    
    return fraud_edges

def find_nodes_with_fraud(G, limit: int = 10):
    """Find nodes that have fraud edges."""
    print("\n" + "="*60)
    print("NODES WITH FRAUD EDGES")
    print("="*60)
    
    nodes_with_fraud = []
    for node in G.nodes():
        for neighbor in G.neighbors(node):
            edge_data = G.get_edge_data(node, neighbor)
            if edge_data.get('fraud', 0) == 1:
                nodes_with_fraud.append(node)
                break  # Found at least one fraud edge
    
    print(f"Total nodes with fraud edges: {len(nodes_with_fraud)}")
    
    # Show first few nodes
    for i, node in enumerate(nodes_with_fraud[:limit]):
        node_type = G.nodes[node].get('type', 'unknown')
        print(f"{i+1}. {node} ({node_type})")
    
    return nodes_with_fraud

def main():
    """Main debug function."""
    G = load_graph()
    if G is None:
        return
    
    # Find first fraud node
    nodes_with_fraud = find_nodes_with_fraud(G, 20)
    
    if nodes_with_fraud:
        # Check the first few nodes
        for node in nodes_with_fraud[:5]:
            check_fraud_edges(G, node)
            
            # Also check neighbors of this node
            print("  Checking neighbors for fraud edges...")
            for neighbor in G.neighbors(node):
                neighbor_fraud_edges = []
                for neighbor2 in G.neighbors(neighbor):
                    edge_data = G.get_edge_data(neighbor, neighbor2)
                    if edge_data.get('fraud', 0) == 1:
                        neighbor_fraud_edges.append((neighbor2, edge_data.get('amount', 0)))
                
                if neighbor_fraud_edges:
                    print(f"    Neighbor {neighbor} has {len(neighbor_fraud_edges)} fraud edges")
                    for n2, amount in neighbor_fraud_edges[:2]:
                        print(f"      -> {n2}: ${amount:.2f}")
            print()

if __name__ == "__main__":
    main()