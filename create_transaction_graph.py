"""
Create Transaction Graph from Kaggle Credit Card Dataset
DAA College Project - Design and Analysis of Algorithms

Since the Kaggle dataset doesn't have card_id and merchant_id columns,
this script creates synthetic transaction data and builds a graph.
"""

import pandas as pd
import networkx as nx
import numpy as np
import time
import os

def create_synthetic_transaction_data(df: pd.DataFrame, 
                                     n_cards: int = 1000,
                                     n_merchants: int = 100) -> pd.DataFrame:
    """
    Create synthetic transaction data from Kaggle dataset.
    
    Args:
        df: Kaggle dataset DataFrame
        n_cards: Number of synthetic card IDs
        n_merchants: Number of synthetic merchant IDs
    
    Returns:
        DataFrame with synthetic transaction data
    """
    print("Creating synthetic transaction data...")
    
    # Create synthetic card and merchant IDs
    card_ids = [f"CARD_{i:06d}" for i in range(1, n_cards + 1)]
    merchant_ids = [f"MERCH_{i:04d}" for i in range(1, n_merchants + 1)]
    
    # Create transaction data
    transactions = []
    
    for idx, row in df.iterrows():
        # Assign random card and merchant for each transaction
        card_id = np.random.choice(card_ids)
        merchant_id = np.random.choice(merchant_ids)
        
        transaction = {
            'card_id': card_id,
            'merchant_id': merchant_id,
            'amount': row['Amount'],
            'is_fraud': row['Class'],
            'hour_of_day': row.get('hour_of_day', idx % 24),
            'fraud_probability': row.get('fraud_probability', 0.0)
        }
        
        # Add V features if needed
        for i in range(1, 29):
            if f'V{i}' in df.columns:
                transaction[f'V{i}'] = row[f'V{i}']
        
        transactions.append(transaction)
        
        # Progress indicator
        if (idx + 1) % 10000 == 0:
            print(f"  Created {idx + 1:,} synthetic transactions...")
    
    transaction_df = pd.DataFrame(transactions)
    print(f"✓ Created {len(transaction_df):,} synthetic transactions")
    print(f"  Cards: {n_cards}, Merchants: {n_merchants}")
    
    return transaction_df

def build_graph_from_synthetic_data(df: pd.DataFrame) -> nx.Graph:
    """
    Build NetworkX graph from synthetic transaction data.
    
    Args:
        df: DataFrame with synthetic transaction data
    
    Returns:
        NetworkX graph
    """
    print("\nBuilding transaction graph...")
    start_time = time.time()
    
    G = nx.Graph()
    
    # Add nodes
    unique_cards = df['card_id'].unique()
    unique_merchants = df['merchant_id'].unique()
    
    print(f"  Adding {len(unique_cards):,} card nodes...")
    for card_id in unique_cards:
        G.add_node(card_id, type='card', id=card_id)
    
    print(f"  Adding {len(unique_merchants):,} merchant nodes...")
    for merchant_id in unique_merchants:
        G.add_node(merchant_id, type='merchant', id=merchant_id)
    
    # Add edges
    print(f"  Adding {len(df):,} edges...")
    fraud_edges = 0
    
    for idx, row in df.iterrows():
        card_node = row['card_id']
        merchant_node = row['merchant_id']
        
        edge_attrs = {
            'amount': float(row['amount']),
            'fraud': int(row['is_fraud']),
            'transaction_id': idx
        }
        
        # Add optional attributes
        if 'hour_of_day' in row:
            edge_attrs['hour_of_day'] = int(row['hour_of_day'])
        if 'fraud_probability' in row:
            edge_attrs['fraud_probability'] = float(row['fraud_probability'])
        
        G.add_edge(card_node, merchant_node, **edge_attrs)
        
        if row['is_fraud'] == 1:
            fraud_edges += 1
        
        # Progress indicator
        if (idx + 1) % 50000 == 0:
            print(f"    Processed {idx + 1:,} edges...")
    
    build_time = time.time() - start_time
    
    print(f"\n✓ Graph built in {build_time:.2f} seconds")
    print(f"  Total nodes: {G.number_of_nodes():,}")
    print(f"  Total edges: {G.number_of_edges():,}")
    print(f"  Fraud edges: {fraud_edges:,} ({fraud_edges/G.number_of_edges()*100:.2f}%)")
    
    return G

def analyze_graph(G: nx.Graph):
    """Analyze the graph and print statistics."""
    print("\n" + "=" * 60)
    print("GRAPH ANALYSIS")
    print("=" * 60)
    
    # Basic stats
    print(f"Number of nodes: {G.number_of_nodes():,}")
    print(f"Number of edges: {G.number_of_edges():,}")
    
    # Node type counts
    card_nodes = [n for n, d in G.nodes(data=True) if d.get('type') == 'card']
    merchant_nodes = [n for n, d in G.nodes(data=True) if d.get('type') == 'merchant']
    print(f"Card nodes: {len(card_nodes):,}")
    print(f"Merchant nodes: {len(merchant_nodes):,}")
    
    # Fraud edges
    fraud_edges = sum(1 for _, _, data in G.edges(data=True) if data.get('fraud', 0) == 1)
    print(f"Fraud edges: {fraud_edges:,} ({fraud_edges/G.number_of_edges()*100:.2f}%)")
    
    # Total amounts
    total_amount = sum(data.get('amount', 0) for _, _, data in G.edges(data=True))
    fraud_amount = sum(data.get('amount', 0) for _, _, data in G.edges(data=True) 
                      if data.get('fraud', 0) == 1)
    print(f"Total transaction amount: ${total_amount:,.2f}")
    print(f"Total fraud amount: ${fraud_amount:,.2f}")
    
    # Top merchants by degree
    print("\nTop 5 most connected merchants:")
    merchant_degrees = []
    for node in merchant_nodes:
        degree = G.degree(node)
        merchant_id = G.nodes[node].get('id', 'Unknown')
        merchant_degrees.append((merchant_id, degree, node))
    
    merchant_degrees.sort(key=lambda x: x[1], reverse=True)
    
    for i, (merchant_id, degree, node) in enumerate(merchant_degrees[:5]):
        print(f"  {i+1}. {merchant_id} (Node: {node})")
        print(f"     Degree: {degree} connections")
        
        # Get connected cards count
        connected_cards = list(G.neighbors(node))
        print(f"     Connected to {len(connected_cards)} cards")
        
        # Sample cards
        if len(connected_cards) > 0:
            sample = [card for card in connected_cards[:3]]
            sample_text = ', '.join(sample)
            if len(connected_cards) > 3:
                sample_text += f", ... and {len(connected_cards) - 3} more"
            print(f"     Sample: {sample_text}")

def save_graph(G: nx.Graph, filename: str = 'data/fraud_graph.gpickle'):
    """Save the graph to a file."""
    print(f"\nSaving graph to {filename}...")
    
    try:
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        
        # Try different save methods based on NetworkX version
        try:
            # NetworkX 3.0+ uses write_gpickle
            nx.write_gpickle(G, filename)
        except AttributeError:
            # Older versions might use gpickle or pickle
            import pickle
            with open(filename, 'wb') as f:
                pickle.dump(G, f, pickle.HIGHEST_PROTOCOL)
        
        # Get file size
        if os.path.exists(filename):
            file_size = os.path.getsize(filename)
            size_mb = file_size / (1024 * 1024)
            print(f"✓ Graph saved successfully")
            print(f"✓ File size: {size_mb:.2f} MB")
        else:
            print("✗ Error: File was not created")
            
    except Exception as e:
        print(f"✗ Error saving graph: {str(e)}")

def main():
    """Main function."""
    print("=" * 60)
    print("SYNTHETIC TRANSACTION GRAPH BUILDER")
    print("DAA College Project - Design and Analysis of Algorithms")
    print("=" * 60)
    
    # Ask user for parameters
    print("\nThis script creates synthetic transaction data from the Kaggle dataset.")
    print("You can adjust the number of synthetic cards and merchants.")
    
    try:
        n_cards = int(input("Number of synthetic cards (default: 1000): ") or "1000")
        n_merchants = int(input("Number of synthetic merchants (default: 100): ") or "100")
    except:
        n_cards = 1000
        n_merchants = 100
        print("Using default values: 1000 cards, 100 merchants")
    
    # Load Kaggle data
    print("\nLoading Kaggle dataset...")
    try:
        df = pd.read_csv('data/creditcard.csv')
        print(f"✓ Loaded {len(df):,} transactions")
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        return
    
    # Create synthetic transaction data
    transaction_df = create_synthetic_transaction_data(df, n_cards, n_merchants)
    
    # Build graph
    G = build_graph_from_synthetic_data(transaction_df)
    
    # Analyze graph
    analyze_graph(G)
    
    # Save graph
    save_graph(G)
    
    # Save synthetic transaction data (optional)
    synthetic_data_path = 'data/synthetic_transactions.csv'
    transaction_df.to_csv(synthetic_data_path, index=False)
    print(f"\n✓ Synthetic transaction data saved to: {synthetic_data_path}")
    
    print("\n" + "=" * 60)
    print("COMPLETED!")
    print("=" * 60)
    
    print("\nYou can now use the graph for algorithm analysis:")
    print("  import networkx as nx")
    print("  G = nx.read_gpickle('data/fraud_graph.gpickle')")
    print("\nRun algorithm scripts:")
    print("  python algorithms/bfs.py")
    print("  python algorithms/dfs.py")
    print("  etc...")

if __name__ == "__main__":
    main()