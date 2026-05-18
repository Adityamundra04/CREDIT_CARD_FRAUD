"""
Graph Builder for Fraud Detection System
DAA College Project - Design and Analysis of Algorithms

Builds a NetworkX weighted graph from transaction data where:
- Nodes: card IDs (prefixed "card_") and merchant IDs (prefixed "merchant_")
- Edges: connect a card to a merchant for each transaction
- Edge weight: transaction amount
- Edge attribute fraud: is_fraud value (0 or 1)
"""

import pandas as pd
import networkx as nx
import time
from typing import Tuple, Dict, List
import sys

def load_transaction_data(filepath: str = 'data/synthetic_transactions.csv') -> pd.DataFrame:
    """
    Load transaction data from CSV file.
    
    Args:
        filepath: Path to CSV file
    
    Returns:
        DataFrame with transaction data
    """
    print("=" * 60)
    print("STEP 1: LOADING TRANSACTION DATA")
    print("=" * 60)
    
    try:
        print(f"Loading data from {filepath}...")
        start_time = time.time()
        
        # Load the CSV file
        df = pd.read_csv(filepath)
        
        load_time = time.time() - start_time
        print(f"✓ Data loaded successfully in {load_time:.2f} seconds")
        print(f"✓ Number of transactions: {len(df):,}")
        print(f"✓ Columns: {', '.join(df.columns.tolist())}")
        
        # Display sample data
        print("\nSample data (first 3 rows):")
        print(df[['card_id', 'merchant_id', 'amount', 'is_fraud', 'hour_of_day', 'fraud_probability']].head(3).to_string())
        
        return df
        
    except FileNotFoundError:
        print(f"✗ Error: File not found at {filepath}")
        print("Please run create_transaction_graph.py first to generate synthetic data.")
        return None
    except Exception as e:
        print(f"✗ Error loading data: {str(e)}")
        return None

def validate_data(df: pd.DataFrame) -> bool:
    """
    Validate that the DataFrame has required columns.
    
    Args:
        df: DataFrame to validate
    
    Returns:
        True if valid, False otherwise
    """
    print("\n" + "=" * 60)
    print("STEP 2: VALIDATING DATA")
    print("=" * 60)
    
    required_columns = ['card_id', 'merchant_id', 'amount', 'is_fraud']
    
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        print(f"✗ Missing required columns: {', '.join(missing_columns)}")
        print(f"  Available columns: {', '.join(df.columns.tolist())}")
        return False
    
    print("✓ All required columns are present")
    
    # Check data types and basic statistics
    print("\nData validation summary:")
    print(f"  Unique card IDs: {df['card_id'].nunique():,}")
    print(f"  Unique merchant IDs: {df['merchant_id'].nunique():,}")
    print(f"  Total fraud transactions: {df['is_fraud'].sum():,} ({df['is_fraud'].mean()*100:.2f}%)")
    print(f"  Amount statistics:")
    print(f"    Min: ${df['amount'].min():.2f}")
    print(f"    Max: ${df['amount'].max():.2f}")
    print(f"    Mean: ${df['amount'].mean():.2f}")
    print(f"    Median: ${df['amount'].median():.2f}")
    
    # Check for missing values
    missing_values = df[required_columns].isnull().sum()
    if missing_values.any():
        print(f"\n⚠ Warning: Missing values found:")
        for col, count in missing_values.items():
            if count > 0:
                print(f"  {col}: {count} missing values ({count/len(df)*100:.2f}%)")
    else:
        print("✓ No missing values in required columns")
    
    return True

def build_transaction_graph(df: pd.DataFrame) -> nx.Graph:
    """
    Build a NetworkX graph from transaction data.
    
    Args:
        df: DataFrame with transaction data
    
    Returns:
        NetworkX graph with nodes and edges
    """
    print("\n" + "=" * 60)
    print("STEP 3: BUILDING TRANSACTION GRAPH")
    print("=" * 60)
    
    print("Creating graph structure...")
    start_time = time.time()
    
    # Create an empty graph
    G = nx.Graph()
    
    # Add nodes and edges
    total_edges = len(df)
    fraud_edges = 0
    
    for idx, row in df.iterrows():
        # Create node IDs with prefixes
        card_node = f"card_{row['card_id']}"
        merchant_node = f"merchant_{row['merchant_id']}"
        
        # Add nodes if they don't exist
        if not G.has_node(card_node):
            G.add_node(card_node, type='card', id=row['card_id'])
        
        if not G.has_node(merchant_node):
            G.add_node(merchant_node, type='merchant', id=row['merchant_id'])
        
        # Add edge with attributes
        edge_attributes = {
            'amount': float(row['amount']),
            'fraud': int(row['is_fraud']),
            'transaction_id': idx
        }
        
        # Add hour_of_day if available
        if 'hour_of_day' in df.columns:
            edge_attributes['hour_of_day'] = int(row['hour_of_day'])
        
        # Add fraud_probability if available
        if 'fraud_probability' in df.columns:
            edge_attributes['fraud_probability'] = float(row['fraud_probability'])
        
        # Add edge (or update if it exists with multiple transactions)
        if G.has_edge(card_node, merchant_node):
            # If edge exists, we could aggregate or keep multiple edges
            # For simplicity, we'll keep the first transaction
            pass
        else:
            G.add_edge(card_node, merchant_node, **edge_attributes)
            
            # Count fraud edges
            if row['is_fraud'] == 1:
                fraud_edges += 1
        
        # Progress indicator for large datasets
        if total_edges > 10000 and (idx + 1) % 10000 == 0:
            progress = (idx + 1) / total_edges * 100
            print(f"  Processed {idx + 1:,} / {total_edges:,} transactions ({progress:.1f}%)")
    
    build_time = time.time() - start_time
    
    print(f"✓ Graph built successfully in {build_time:.2f} seconds")
    print(f"✓ Total nodes: {G.number_of_nodes():,}")
    print(f"✓ Total edges: {G.number_of_edges():,}")
    print(f"✓ Fraud edges: {fraud_edges:,} ({fraud_edges/G.number_of_edges()*100:.2f}% of edges)")
    
    return G

def analyze_graph_structure(G: nx.Graph) -> Dict:
    """
    Analyze the graph structure and compute basic statistics.
    
    Args:
        G: NetworkX graph
    
    Returns:
        Dictionary with graph statistics
    """
    print("\n" + "=" * 60)
    print("STEP 4: ANALYZING GRAPH STRUCTURE")
    print("=" * 60)
    
    print("Computing graph statistics...")
    start_time = time.time()
    
    stats = {
        'total_nodes': G.number_of_nodes(),
        'total_edges': G.number_of_edges(),
        'card_nodes': 0,
        'merchant_nodes': 0,
        'fraud_edges': 0,
        'total_fraud_amount': 0.0,
        'total_amount': 0.0
    }
    
    # Count node types
    for node, data in G.nodes(data=True):
        if data.get('type') == 'card':
            stats['card_nodes'] += 1
        elif data.get('type') == 'merchant':
            stats['merchant_nodes'] += 1
    
    # Count fraud edges and amounts
    for u, v, data in G.edges(data=True):
        amount = data.get('amount', 0)
        stats['total_amount'] += amount
        
        if data.get('fraud', 0) == 1:
            stats['fraud_edges'] += 1
            stats['total_fraud_amount'] += amount
    
    # Calculate additional statistics
    stats['fraud_edge_percentage'] = (stats['fraud_edges'] / stats['total_edges'] * 100) if stats['total_edges'] > 0 else 0
    stats['avg_fraud_amount'] = stats['total_fraud_amount'] / stats['fraud_edges'] if stats['fraud_edges'] > 0 else 0
    stats['avg_amount'] = stats['total_amount'] / stats['total_edges'] if stats['total_edges'] > 0 else 0
    
    # Calculate degree statistics
    degrees = dict(G.degree())
    stats['avg_degree'] = sum(degrees.values()) / len(degrees) if degrees else 0
    stats['max_degree'] = max(degrees.values()) if degrees else 0
    
    analysis_time = time.time() - start_time
    
    print(f"✓ Graph analysis completed in {analysis_time:.2f} seconds")
    print("\nGraph Statistics:")
    print(f"  Total nodes: {stats['total_nodes']:,}")
    print(f"    Card nodes: {stats['card_nodes']:,}")
    print(f"    Merchant nodes: {stats['merchant_nodes']:,}")
    print(f"  Total edges: {stats['total_edges']:,}")
    print(f"  Fraud edges: {stats['fraud_edges']:,} ({stats['fraud_edge_percentage']:.2f}%)")
    print(f"  Total transaction amount: ${stats['total_amount']:,.2f}")
    print(f"  Total fraud amount: ${stats['total_fraud_amount']:,.2f}")
    print(f"  Average transaction amount: ${stats['avg_amount']:,.2f}")
    print(f"  Average fraud amount: ${stats['avg_fraud_amount']:,.2f}")
    print(f"  Average node degree: {stats['avg_degree']:.2f}")
    print(f"  Maximum node degree: {stats['max_degree']}")
    
    return stats

def find_top_merchants_by_degree(G: nx.Graph, top_n: int = 5) -> List[Tuple[str, int]]:
    """
    Find the top merchants by degree (number of connections).
    
    Args:
        G: NetworkX graph
        top_n: Number of top merchants to return
    
    Returns:
        List of (merchant_node, degree) tuples
    """
    print("\n" + "=" * 60)
    print("STEP 5: FINDING TOP MERCHANTS BY DEGREE")
    print("=" * 60)
    
    print(f"Finding top {top_n} most connected merchants...")
    
    # Get all merchant nodes
    merchant_nodes = [node for node, data in G.nodes(data=True) 
                     if data.get('type') == 'merchant']
    
    if not merchant_nodes:
        print("✗ No merchant nodes found in the graph")
        return []
    
    # Calculate degrees for merchant nodes
    merchant_degrees = []
    for node in merchant_nodes:
        degree = G.degree(node)
        merchant_id = G.nodes[node].get('id', 'Unknown')
        merchant_degrees.append((node, merchant_id, degree))
    
    # Sort by degree (descending)
    merchant_degrees.sort(key=lambda x: x[2], reverse=True)
    
    print(f"\nTop {top_n} most connected merchants:")
    for i, (node, merchant_id, degree) in enumerate(merchant_degrees[:top_n]):
        print(f"  {i+1}. Merchant {merchant_id} (Node: {node})")
        print(f"     Degree: {degree} connections")
        
        # Get connected cards (first 5 for display)
        connected_cards = list(G.neighbors(node))
        card_count = len(connected_cards)
        print(f"     Connected to {card_count} cards")
        
        if card_count > 0:
            sample_cards = [card.replace('card_', '') for card in connected_cards[:3]]
            sample_text = ', '.join(sample_cards)
            if card_count > 3:
                sample_text += f", ... and {card_count - 3} more"
            print(f"     Sample cards: {sample_text}")
    
    return [(node, degree) for node, _, degree in merchant_degrees[:top_n]]

def save_graph(G: nx.Graph, filepath: str = 'data/fraud_graph.gpickle') -> bool:
    """
    Save the graph to a file using NetworkX's gpickle format.
    
    Args:
        G: NetworkX graph to save
        filepath: Path to save the graph
    
    Returns:
        True if successful, False otherwise
    """
    print("\n" + "=" * 60)
    print("STEP 6: SAVING GRAPH TO FILE")
    print("=" * 60)
    
    try:
        print(f"Saving graph to {filepath}...")
        start_time = time.time()
        
        # Ensure directory exists
        import os
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save graph using gpickle format
        nx.write_gpickle(G, filepath)
        
        save_time = time.time() - start_time
        
        # Get file size
        if os.path.exists(filepath):
            file_size = os.path.getsize(filepath)
            size_mb = file_size / (1024 * 1024)
            print(f"✓ Graph saved successfully in {save_time:.2f} seconds")
            print(f"✓ File size: {size_mb:.2f} MB")
            print(f"✓ Format: NetworkX gpickle")
            return True
        else:
            print("✗ Error: File was not created")
            return False
            
    except Exception as e:
        print(f"✗ Error saving graph: {str(e)}")
        return False

def load_and_verify_graph(filepath: str = 'data/fraud_graph.gpickle') -> bool:
    """
    Load and verify the saved graph.
    
    Args:
        filepath: Path to the saved graph
    
    Returns:
        True if successful, False otherwise
    """
    print("\n" + "=" * 60)
    print("STEP 7: VERIFYING SAVED GRAPH")
    print("=" * 60)
    
    try:
        print(f"Loading graph from {filepath}...")
        start_time = time.time()
        
        G_loaded = nx.read_gpickle(filepath)
        
        load_time = time.time() - start_time
        
        print(f"✓ Graph loaded successfully in {load_time:.2f} seconds")
        print(f"✓ Nodes: {G_loaded.number_of_nodes():,}")
        print(f"✓ Edges: {G_loaded.number_of_edges():,}")
        
        # Verify a sample edge
        if G_loaded.number_of_edges() > 0:
            sample_edge = list(G_loaded.edges(data=True))[0]
            print(f"✓ Sample edge: {sample_edge[0]} -- {sample_edge[1]}")
            print(f"  Edge attributes: {sample_edge[2]}")
        
        return True
        
    except Exception as e:
        print(f"✗ Error loading graph: {str(e)}")
        return False

def main():
    """Main function to build and analyze the transaction graph."""
    print("=" * 60)
    print("TRANSACTION GRAPH BUILDER")
    print("DAA College Project - Design and Analysis of Algorithms")
    print("=" * 60)
    
    print("\nNOTE: Using synthetic transaction data from create_transaction_graph.py")
    print("If you have your own transaction data with card_id/merchant_id columns,")
    print("replace 'data/synthetic_transactions.csv' with your file in load_transaction_data().")
    
    # Step 1: Load data
    df = load_transaction_data()
    if df is None:
        print("\nTo generate synthetic data, run:")
        print("  python create_transaction_graph.py")
        return
    
    # Step 2: Validate data
    if not validate_data(df):
        print("\n✗ Data validation failed. Please check your data file.")
        return
    
    # Step 3: Build graph
    G = build_transaction_graph(df)
    
    # Step 4: Analyze graph
    stats = analyze_graph_structure(G)
    
    # Step 5: Find top merchants
    top_merchants = find_top_merchants_by_degree(G, top_n=5)
    
    # Step 6: Save graph
    if save_graph(G):
        # Step 7: Verify saved graph
        load_and_verify_graph()
    
    # Summary
    print("\n" + "=" * 60)
    print("GRAPH BUILDING COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    
    print("\nSummary:")
    print(f"  • Transactions processed: {len(df):,}")
    print(f"  • Graph nodes: {stats['total_nodes']:,}")
    print(f"  • Graph edges: {stats['total_edges']:,}")
    print(f"  • Fraud edges: {stats['fraud_edges']:,}")
    print(f"  • Top merchant: {top_merchants[0][0] if top_merchants else 'N/A'} "
          f"({top_merchants[0][1] if top_merchants else 0} connections)")
    
    print("\nFiles created:")
    print("  1. data/fraud_graph.gpickle - NetworkX graph in gpickle format")
    
    print("\nNext steps:")
    print("  1. Run algorithm demos: python run_algorithms.py")
    print("  2. Use the graph for algorithm analysis (BFS, DFS, etc.)")
    print("  3. Load graph in other scripts: G = nx.read_gpickle('data/fraud_graph.gpickle')")
    print("  4. Analyze fraud patterns using graph algorithms")

if __name__ == "__main__":
    main()