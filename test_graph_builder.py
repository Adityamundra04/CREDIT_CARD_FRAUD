"""
Test script for Graph Builder
Creates a small sample dataset and tests the graph building functionality.
"""

import pandas as pd
import networkx as nx
import os

def create_sample_data():
    """Create a small sample dataset for testing."""
    print("Creating sample transaction data...")
    
    # Create sample data
    data = {
        'card_id': [1001, 1001, 1002, 1002, 1003, 1003, 1004, 1004, 1005, 1005],
        'merchant_id': [5001, 5002, 5001, 5003, 5002, 5004, 5003, 5005, 5004, 5005],
        'amount': [50.0, 120.0, 75.0, 200.0, 30.0, 150.0, 80.0, 300.0, 25.0, 500.0],
        'is_fraud': [0, 1, 0, 0, 0, 1, 0, 0, 0, 1],
        'hour_of_day': [10, 3, 14, 20, 9, 2, 16, 22, 11, 1],
        'fraud_probability': [0.1, 0.8, 0.2, 0.3, 0.1, 0.9, 0.2, 0.4, 0.1, 0.95]
    }
    
    df = pd.DataFrame(data)
    
    # Save to CSV
    os.makedirs('data', exist_ok=True)
    sample_path = 'data/sample_transactions.csv'
    df.to_csv(sample_path, index=False)
    
    print(f"Sample data created with {len(df)} transactions")
    print(f"Saved to: {sample_path}")
    
    return df, sample_path

def test_graph_building(df):
    """Test graph building with sample data."""
    print("\n" + "=" * 60)
    print("TESTING GRAPH BUILDING")
    print("=" * 60)
    
    # Create graph
    G = nx.Graph()
    
    # Add nodes
    for card_id in df['card_id'].unique():
        G.add_node(f"card_{card_id}", type='card', id=card_id)
    
    for merchant_id in df['merchant_id'].unique():
        G.add_node(f"merchant_{merchant_id}", type='merchant', id=merchant_id)
    
    # Add edges
    fraud_edges = 0
    for _, row in df.iterrows():
        card_node = f"card_{row['card_id']}"
        merchant_node = f"merchant_{row['merchant_id']}"
        
        edge_attrs = {
            'amount': float(row['amount']),
            'fraud': int(row['is_fraud']),
            'hour_of_day': int(row['hour_of_day']),
            'fraud_probability': float(row['fraud_probability'])
        }
        
        G.add_edge(card_node, merchant_node, **edge_attrs)
        
        if row['is_fraud'] == 1:
            fraud_edges += 1
    
    # Print results
    print(f"Graph created successfully!")
    print(f"Number of nodes: {G.number_of_nodes()}")
    print(f"Number of edges: {G.number_of_edges()}")
    print(f"Number of fraud edges: {fraud_edges} ({fraud_edges/G.number_of_edges()*100:.1f}%)")
    
    # Print node types
    card_nodes = [n for n, d in G.nodes(data=True) if d.get('type') == 'card']
    merchant_nodes = [n for n, d in G.nodes(data=True) if d.get('type') == 'merchant']
    print(f"Card nodes: {len(card_nodes)}")
    print(f"Merchant nodes: {len(merchant_nodes)}")
    
    # Find top merchants by degree
    print("\nTop merchants by degree:")
    merchant_degrees = []
    for node in merchant_nodes:
        degree = G.degree(node)
        merchant_id = G.nodes[node].get('id', 'Unknown')
        merchant_degrees.append((merchant_id, degree))
    
    merchant_degrees.sort(key=lambda x: x[1], reverse=True)
    
    for i, (merchant_id, degree) in enumerate(merchant_degrees[:5]):
        print(f"  {i+1}. Merchant {merchant_id}: {degree} connections")
    
    # Save graph
    print("\nSaving graph...")
    save_path = 'data/sample_fraud_graph.gpickle'
    nx.write_gpickle(G, save_path)
    print(f"Graph saved to: {save_path}")
    
    # Load and verify
    print("\nLoading graph to verify...")
    G_loaded = nx.read_gpickle(save_path)
    print(f"Loaded graph has {G_loaded.number_of_nodes()} nodes and {G_loaded.number_of_edges()} edges")
    
    return G

def main():
    """Main test function."""
    print("=" * 60)
    print("GRAPH BUILDER TEST SCRIPT")
    print("DAA College Project - Design and Analysis of Algorithms")
    print("=" * 60)
    
    # Create sample data
    df, sample_path = create_sample_data()
    
    # Test graph building
    G = test_graph_building(df)
    
    print("\n" + "=" * 60)
    print("TEST COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    
    print("\nSample graph structure:")
    print("Nodes (first 5):")
    for i, node in enumerate(list(G.nodes())[:5]):
        print(f"  {node}: {G.nodes[node]}")
    
    print("\nEdges (first 5):")
    for i, edge in enumerate(list(G.edges(data=True))[:5]):
        print(f"  {edge[0]} -- {edge[1]}: {edge[2]}")
    
    print("\nTo test with your actual data:")
    print("  1. Ensure your data/transactions_clean.csv file exists")
    print("  2. Run: python graph_builder.py")
    print("  3. Or for large files: python graph_builder_efficient.py")

if __name__ == "__main__":
    main()