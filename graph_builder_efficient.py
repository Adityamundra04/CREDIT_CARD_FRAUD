"""
Efficient Graph Builder for Large Transaction Datasets
DAA College Project - Design and Analysis of Algorithms

Optimized version for handling large CSV files efficiently.
"""

import pandas as pd
import networkx as nx
import time
from typing import Tuple, Dict, List
import sys

def load_data_in_chunks(filepath: str = 'data/transactions_clean.csv', 
                       chunksize: int = 100000) -> pd.DataFrame:
    """
    Load data in chunks to handle large files efficiently.
    
    Args:
        filepath: Path to CSV file
        chunksize: Number of rows per chunk
    
    Returns:
        Combined DataFrame or sampled DataFrame if too large
    """
    print("=" * 60)
    print("STEP 1: LOADING DATA EFFICIENTLY")
    print("=" * 60)
    
    try:
        print(f"Loading data from {filepath}...")
        start_time = time.time()
        
        # First, get basic info without loading entire file
        print("Getting file information...")
        
        # Use chunks to handle large files
        chunks = []
        total_rows = 0
        
        for i, chunk in enumerate(pd.read_csv(filepath, chunksize=chunksize)):
            chunks.append(chunk)
            total_rows += len(chunk)
            
            # Progress indicator
            if (i + 1) % 10 == 0:
                print(f"  Processed {total_rows:,} rows...")
            
            # Limit to first 1M rows for memory efficiency
            if total_rows >= 1000000:
                print(f"  Reached 1M rows, sampling for graph building...")
                break
        
        # Combine chunks
        if chunks:
            df = pd.concat(chunks, ignore_index=True)
        else:
            print("✗ No data loaded")
            return None
        
        load_time = time.time() - start_time
        
        print(f"✓ Data loaded successfully in {load_time:.2f} seconds")
        print(f"✓ Number of transactions: {len(df):,}")
        print(f"✓ Memory usage: {df.memory_usage(deep=True).sum() / (1024**2):.2f} MB")
        
        return df
        
    except FileNotFoundError:
        print(f"✗ Error: File not found at {filepath}")
        return None
    except Exception as e:
        print(f"✗ Error loading data: {str(e)}")
        return None

def build_graph_efficiently(df: pd.DataFrame, sample_fraction: float = 1.0) -> nx.Graph:
    """
    Build graph efficiently, optionally sampling the data.
    
    Args:
        df: DataFrame with transaction data
        sample_fraction: Fraction of data to use (0.0 to 1.0)
    
    Returns:
        NetworkX graph
    """
    print("\n" + "=" * 60)
    print("STEP 2: BUILDING GRAPH EFFICIENTLY")
    print("=" * 60)
    
    # Sample data if needed
    if sample_fraction < 1.0:
        print(f"Sampling {sample_fraction*100:.1f}% of data for graph building...")
        df = df.sample(frac=sample_fraction, random_state=42)
        print(f"  Using {len(df):,} transactions after sampling")
    
    print("Creating graph structure...")
    start_time = time.time()
    
    # Create an empty graph
    G = nx.Graph()
    
    # Prepare data for efficient processing
    print("Preparing data...")
    
    # Extract unique card and merchant IDs
    unique_cards = df['card_id'].unique()
    unique_merchants = df['merchant_id'].unique()
    
    print(f"  Unique cards: {len(unique_cards):,}")
    print(f"  Unique merchants: {len(unique_merchants):,}")
    
    # Add all nodes first (more efficient)
    print("Adding nodes to graph...")
    for card_id in unique_cards:
        G.add_node(f"card_{card_id}", type='card', id=card_id)
    
    for merchant_id in unique_merchants:
        G.add_node(f"merchant_{merchant_id}", type='merchant', id=merchant_id)
    
    print(f"  Added {G.number_of_nodes():,} nodes")
    
    # Add edges in batches
    print("Adding edges to graph...")
    batch_size = 10000
    total_edges = len(df)
    fraud_edges = 0
    
    for i in range(0, total_edges, batch_size):
        batch_end = min(i + batch_size, total_edges)
        batch = df.iloc[i:batch_end]
        
        for _, row in batch.iterrows():
            card_node = f"card_{row['card_id']}"
            merchant_node = f"merchant_{row['merchant_id']}"
            
            # Create edge attributes
            edge_attrs = {
                'amount': float(row['amount']),
                'fraud': int(row['is_fraud'])
            }
            
            # Add optional attributes if available
            if 'hour_of_day' in row:
                edge_attrs['hour_of_day'] = int(row['hour_of_day'])
            if 'fraud_probability' in row:
                edge_attrs['fraud_probability'] = float(row['fraud_probability'])
            
            # Add edge
            G.add_edge(card_node, merchant_node, **edge_attrs)
            
            if row['is_fraud'] == 1:
                fraud_edges += 1
        
        # Progress indicator
        if (i + batch_size) % 100000 == 0 or batch_end == total_edges:
            progress = batch_end / total_edges * 100
            print(f"  Processed {batch_end:,} / {total_edges:,} transactions ({progress:.1f}%)")
    
    build_time = time.time() - start_time
    
    print(f"\n✓ Graph built successfully in {build_time:.2f} seconds")
    print(f"✓ Total nodes: {G.number_of_nodes():,}")
    print(f"✓ Total edges: {G.number_of_edges():,}")
    print(f"✓ Fraud edges: {fraud_edges:,} ({fraud_edges/G.number_of_edges()*100:.2f}% of edges)")
    
    return G

def main_efficient():
    """Main function for efficient graph building."""
    print("=" * 60)
    print("EFFICIENT TRANSACTION GRAPH BUILDER")
    print("DAA College Project - Design and Analysis of Algorithms")
    print("=" * 60)
    
    # Ask user for sampling preference
    print("\nFor large datasets, you can sample a fraction of the data.")
    print("This makes graph building faster and uses less memory.")
    
    sample_choice = input("\nUse full dataset or sample? (full/sample) [default: sample]: ").strip().lower()
    
    if sample_choice == 'full':
        sample_fraction = 1.0
        print("Using full dataset (may be slow for large files)")
    else:
        sample_fraction = 0.1  # 10% sample by default
        print(f"Using {sample_fraction*100:.1f}% sample of data")
    
    # Load data
    df = load_data_in_chunks()
    if df is None:
        return
    
    # Validate required columns
    required_columns = ['card_id', 'merchant_id', 'amount', 'is_fraud']
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        print(f"\n✗ Missing required columns: {', '.join(missing_columns)}")
        print(f"  Available columns: {', '.join(df.columns.tolist())}")
        return
    
    # Build graph
    G = build_graph_efficiently(df, sample_fraction=sample_fraction)
    
    # Analyze graph
    print("\n" + "=" * 60)
    print("GRAPH ANALYSIS")
    print("=" * 60)
    
    print(f"Number of nodes: {G.number_of_nodes():,}")
    print(f"Number of edges: {G.number_of_edges():,}")
    
    # Count fraud edges
    fraud_edges = sum(1 for _, _, data in G.edges(data=True) if data.get('fraud', 0) == 1)
    print(f"Number of fraud edges: {fraud_edges:,} ({fraud_edges/G.number_of_edges()*100:.2f}%)")
    
    # Find top merchants by degree
    print("\nFinding top 5 most connected merchants...")
    
    merchant_nodes = [node for node, data in G.nodes(data=True) 
                     if data.get('type') == 'merchant']
    
    if merchant_nodes:
        merchant_degrees = [(node, G.degree(node)) for node in merchant_nodes]
        merchant_degrees.sort(key=lambda x: x[1], reverse=True)
        
        print("\nTop 5 most connected merchants:")
        for i, (node, degree) in enumerate(merchant_degrees[:5]):
            merchant_id = G.nodes[node].get('id', 'Unknown')
            print(f"  {i+1}. Merchant {merchant_id} (Node: {node})")
            print(f"     Degree: {degree} connections")
    else:
        print("No merchant nodes found")
    
    # Save graph
    print("\n" + "=" * 60)
    print("SAVING GRAPH")
    print("=" * 60)
    
    save_path = 'data/fraud_graph.gpickle'
    print(f"Saving graph to {save_path}...")
    
    try:
        import os
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        nx.write_gpickle(G, save_path)
        
        # Get file size
        if os.path.exists(save_path):
            file_size = os.path.getsize(save_path)
            size_mb = file_size / (1024 * 1024)
            print(f"✓ Graph saved successfully")
            print(f"✓ File size: {size_mb:.2f} MB")
        else:
            print("✗ Error: File was not created")
            
    except Exception as e:
        print(f"✗ Error saving graph: {str(e)}")
    
    print("\n" + "=" * 60)
    print("COMPLETED!")
    print("=" * 60)
    
    print("\nTo load the graph in other scripts:")
    print("  import networkx as nx")
    print("  G = nx.read_gpickle('data/fraud_graph.gpickle')")

if __name__ == "__main__":
    main_efficient()