"""Test script to load and verify the graph."""

import pickle
import networkx as nx

def test_graph_load():
    print("Testing graph loading...")
    
    try:
        # Try pickle first
        with open('data/fraud_graph.gpickle', 'rb') as f:
            G = pickle.load(f)
        print(f"✓ Graph loaded using pickle")
        print(f"  Nodes: {G.number_of_nodes()}")
        print(f"  Edges: {G.number_of_edges()}")
        
        # Check node types
        card_nodes = [n for n, d in G.nodes(data=True) if d.get('type') == 'card']
        merchant_nodes = [n for n, d in G.nodes(data=True) if d.get('type') == 'merchant']
        print(f"  Card nodes: {len(card_nodes)}")
        print(f"  Merchant nodes: {len(merchant_nodes)}")
        
        # Check fraud edges
        fraud_edges = sum(1 for _, _, data in G.edges(data=True) if data.get('fraud', 0) == 1)
        print(f"  Fraud edges: {fraud_edges}")
        
        return True
        
    except Exception as e:
        print(f"✗ Error loading graph: {e}")
        return False

if __name__ == "__main__":
    test_graph_load()