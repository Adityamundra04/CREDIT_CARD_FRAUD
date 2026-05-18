"""
Transaction Graph Module for Fraud Detection
DAA College Project - Design and Analysis of Algorithms
"""

import pandas as pd
import numpy as np
import networkx as nx
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns

class TransactionGraph:
    """Graph representation of transactions for fraud detection."""
    
    def __init__(self):
        """Initialize empty transaction graph."""
        self.graph = nx.DiGraph()
        self.transactions = pd.DataFrame()
        self.node_features = {}
        
    def load_transactions(self, transactions_df: pd.DataFrame):
        """
        Load transactions into the graph.
        
        Args:
            transactions_df: DataFrame with transaction data
        """
        print("Loading transactions into graph...")
        self.transactions = transactions_df.copy()
        
        # Create nodes (accounts/cards)
        self._create_nodes()
        
        # Create edges (transactions)
        self._create_edges()
        
        print(f"Graph created with {self.graph.number_of_nodes()} nodes and "
              f"{self.graph.number_of_edges()} edges.")
    
    def _create_nodes(self):
        """Create nodes from transaction data."""
        # For simplicity, use card numbers or account IDs as nodes
        # In real data, you would have actual account/card identifiers
        # Here we'll create synthetic node IDs
        
        # Get unique "accounts" - in real data this would be actual account IDs
        # For this dataset, we'll create synthetic relationships
        num_nodes = min(100, len(self.transactions))  # Limit for demonstration
        node_ids = [f"ACC_{i:03d}" for i in range(num_nodes)]
        
        # Add nodes to graph
        for node_id in node_ids:
            self.graph.add_node(node_id)
            self.node_features[node_id] = {
                'total_transactions': 0,
                'total_amount': 0,
                'fraud_count': 0
            }
    
    def _create_edges(self):
        """Create edges (transactions) between nodes."""
        # Create synthetic transaction relationships
        # In real data, edges would represent actual transactions between accounts
        
        num_edges = min(200, len(self.transactions))
        
        for i in range(num_edges):
            # Get random source and target nodes
            source = np.random.choice(list(self.graph.nodes()))
            target = np.random.choice(list(self.graph.nodes()))
            
            # Ensure source != target
            while source == target:
                target = np.random.choice(list(self.graph.nodes()))
            
            # Get transaction data
            if i < len(self.transactions):
                amount = self.transactions.iloc[i]['Amount']
                is_fraud = self.transactions.iloc[i]['Class']
                time = self.transactions.iloc[i].get('Time', 0)
            else:
                amount = np.random.uniform(1, 1000)
                is_fraud = 0
                time = 0
            
            # Add edge with transaction attributes
            self.graph.add_edge(
                source, 
                target,
                amount=amount,
                is_fraud=is_fraud,
                time=time,
                edge_id=f"TX_{i:06d}"
            )
            
            # Update node features
            self.node_features[source]['total_transactions'] += 1
            self.node_features[source]['total_amount'] += amount
            if is_fraud:
                self.node_features[source]['fraud_count'] += 1
    
    def analyze_graph_structure(self):
        """Analyze the structure of the transaction graph."""
        print("\nGraph Structure Analysis:")
        print(f"Number of nodes: {self.graph.number_of_nodes()}")
        print(f"Number of edges: {self.graph.number_of_edges()}")
        print(f"Density: {nx.density(self.graph):.6f}")
        
        # Degree analysis
        in_degrees = dict(self.graph.in_degree())
        out_degrees = dict(self.graph.out_degree())
        
        print(f"\nDegree Statistics:")
        print(f"  Average in-degree: {np.mean(list(in_degrees.values())):.2f}")
        print(f"  Average out-degree: {np.mean(list(out_degrees.values())):.2f}")
        print(f"  Max in-degree: {max(in_degrees.values())}")
        print(f"  Max out-degree: {max(out_degrees.values())}")
        
        # Identify high-degree nodes (potential hubs)
        high_in_degree = sorted(in_degrees.items(), key=lambda x: x[1], reverse=True)[:5]
        high_out_degree = sorted(out_degrees.items(), key=lambda x: x[1], reverse=True)[:5]
        
        print(f"\nTop 5 nodes by in-degree (receiving most):")
        for node, degree in high_in_degree:
            print(f"  {node}: {degree} transactions received")
        
        print(f"\nTop 5 nodes by out-degree (sending most):")
        for node, degree in high_out_degree:
            print(f"  {node}: {degree} transactions sent")
    
    def detect_suspicious_patterns(self):
        """Detect suspicious patterns in the transaction graph."""
        print("\nDetecting Suspicious Patterns:")
        
        suspicious_patterns = []
        
        # 1. Detect high-frequency transactions
        high_freq_nodes = self._detect_high_frequency_nodes()
        if high_freq_nodes:
            suspicious_patterns.append({
                'pattern': 'High Frequency Transactions',
                'nodes': high_freq_nodes
            })
        
        # 2. Detect money mules (nodes with balanced in/out degree)
        money_mules = self._detect_money_mules()
        if money_mules:
            suspicious_patterns.append({
                'pattern': 'Potential Money Mules',
                'nodes': money_mules
            })
        
        # 3. Detect circular transactions
        circular_transactions = self._detect_circular_transactions()
        if circular_transactions:
            suspicious_patterns.append({
                'pattern': 'Circular Transactions',
                'cycles': circular_transactions
            })
        
        # 4. Detect isolated fraud clusters
        fraud_clusters = self._detect_fraud_clusters()
        if fraud_clusters:
            suspicious_patterns.append({
                'pattern': 'Fraud Clusters',
                'clusters': fraud_clusters
            })
        
        return suspicious_patterns
    
    def _detect_high_frequency_nodes(self, threshold=10):
        """Detect nodes with unusually high transaction frequency."""
        high_freq = []
        for node in self.graph.nodes():
            total_edges = self.graph.in_degree(node) + self.graph.out_degree(node)
            if total_edges > threshold:
                high_freq.append((node, total_edges))
        
        return sorted(high_freq, key=lambda x: x[1], reverse=True)
    
    def _detect_money_mules(self):
        """Detect potential money mules (balanced in/out transactions)."""
        money_mules = []
        
        for node in self.graph.nodes():
            in_deg = self.graph.in_degree(node)
            out_deg = self.graph.out_degree(node)
            
            # Money mule characteristics: moderate to high degree with balance
            if in_deg > 3 and out_deg > 3:
                ratio = in_deg / out_deg
                if 0.5 <= ratio <= 2.0:  # Balanced in/out
                    money_mules.append({
                        'node': node,
                        'in_degree': in_deg,
                        'out_degree': out_deg,
                        'ratio': ratio
                    })
        
        return sorted(money_mules, key=lambda x: x['in_degree'] + x['out_degree'], reverse=True)
    
    def _detect_circular_transactions(self, max_cycle_length=5):
        """Detect circular transaction patterns."""
        cycles = list(nx.simple_cycles(self.graph))
        
        # Filter by cycle length
        short_cycles = [cycle for cycle in cycles if 2 <= len(cycle) <= max_cycle_length]
        
        # Calculate total amount in each cycle
        circular_transactions = []
        for cycle in short_cycles:
            total_amount = 0
            for i in range(len(cycle)):
                source = cycle[i]
                target = cycle[(i + 1) % len(cycle)]
                if self.graph.has_edge(source, target):
                    total_amount += self.graph[source][target].get('amount', 0)
            
            circular_transactions.append({
                'cycle': cycle,
                'length': len(cycle),
                'total_amount': total_amount
            })
        
        return sorted(circular_transactions, key=lambda x: x['total_amount'], reverse=True)
    
    def _detect_fraud_clusters(self):
        """Detect clusters of fraudulent transactions."""
        # Get fraud edges
        fraud_edges = [(u, v) for u, v, d in self.graph.edges(data=True) 
                      if d.get('is_fraud', 0) == 1]
        
        if not fraud_edges:
            return []
        
        # Create subgraph of fraud edges
        fraud_graph = self.graph.edge_subgraph(fraud_edges)
        
        # Find connected components in fraud subgraph
        fraud_clusters = []
        for component in nx.weakly_connected_components(fraud_graph):
            if len(component) >= 2:  # Only consider clusters with at least 2 nodes
                # Calculate cluster statistics
                total_amount = 0
                for u, v in fraud_graph.edges():
                    if u in component and v in component:
                        total_amount += fraud_graph[u][v].get('amount', 0)
                
                fraud_clusters.append({
                    'nodes': list(component),
                    'size': len(component),
                    'total_amount': total_amount
                })
        
        return sorted(fraud_clusters, key=lambda x: x['size'], reverse=True)
    
    def visualize_graph(self, output_path='graph/transaction_graph.png'):
        """Visualize the transaction graph."""
        print(f"\nGenerating graph visualization to {output_path}...")
        
        plt.figure(figsize=(12, 10))
        
        # Use spring layout
        pos = nx.spring_layout(self.graph, k=0.5, iterations=50)
        
        # Draw nodes
        node_sizes = [self.graph.in_degree(node) * 50 + 100 
                     for node in self.graph.nodes()]
        
        nx.draw_networkx_nodes(
            self.graph, pos,
            node_size=node_sizes,
            node_color='lightblue',
            alpha=0.8
        )
        
        # Draw edges with different colors for fraud
        fraud_edges = [(u, v) for u, v, d in self.graph.edges(data=True) 
                      if d.get('is_fraud', 0) == 1]
        normal_edges = [(u, v) for u, v, d in self.graph.edges(data=True) 
                       if d.get('is_fraud', 0) == 0]
        
        nx.draw_networkx_edges(
            self.graph, pos,
            edgelist=normal_edges,
            edge_color='gray',
            alpha=0.3,
            width=1
        )
        
        nx.draw_networkx_edges(
            self.graph, pos,
            edgelist=fraud_edges,
            edge_color='red',
            alpha=0.7,
            width=2,
            style='dashed'
        )
        
        # Draw labels for high-degree nodes
        high_degree_nodes = [node for node in self.graph.nodes() 
                           if self.graph.in_degree(node) + self.graph.out_degree(node) > 5]
        
        labels = {node: node for node in high_degree_nodes}
        nx.draw_networkx_labels(self.graph, pos, labels, font_size=10)
        
        plt.title('Transaction Graph for Fraud Detection\n(Red edges = Fraud transactions)')
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Graph visualization saved to {output_path}")
    
    def save_graph_data(self, output_path='graph/graph_data.json'):
        """Save graph data for analysis by other algorithms."""
        import json
        
        graph_data = {
            'nodes': list(self.graph.nodes()),
            'edges': [
                {
                    'source': u,
                    'target': v,
                    'amount': d.get('amount', 0),
                    'is_fraud': d.get('is_fraud', 0),
                    'time': d.get('time', 0)
                }
                for u, v, d in self.graph.edges(data=True)
            ],
            'node_features': self.node_features
        }
        
        with open(output_path, 'w') as f:
            json.dump(graph_data, f, indent=2)
        
        print(f"Graph data saved to {output_path}")

def main():
    """Main function to demonstrate transaction graph analysis."""
    print("=" * 60)
    print("TRANSACTION GRAPH ANALYSIS FOR FRAUD DETECTION")
    print("DAA College Project - Design and Analysis of Algorithms")
    print("=" * 60)
    
    # Load cleaned transaction data
    try:
        transactions_df = pd.read_csv('data/transactions_clean.csv')
        print(f"Loaded {len(transactions_df)} transactions from data/transactions_clean.csv")
    except FileNotFoundError:
        print("Error: data/transactions_clean.csv not found.")
        print("Please run train_model.py first to generate the cleaned dataset.")
        return
    
    # Create and analyze transaction graph
    tg = TransactionGraph()
    tg.load_transactions(transactions_df)
    tg.analyze_graph_structure()
    
    # Detect suspicious patterns
    suspicious_patterns = tg.detect_suspicious_patterns()
    
    print("\nSuspicious Patterns Detected:")
    for pattern in suspicious_patterns:
        print(f"\n{pattern['pattern']}:")
        if 'nodes' in pattern:
            for item in pattern['nodes'][:5]:  # Show top 5
                print(f"  {item}")
        elif 'cycles' in pattern:
            for cycle in pattern['cycles'][:3]:  # Show top 3 cycles
                print(f"  Cycle: {cycle['cycle']}, Amount: ${cycle['total_amount']:.2f}")
        elif 'clusters' in pattern:
            for cluster in pattern['clusters'][:3]:  # Show top 3 clusters
                print(f"  Cluster size: {cluster['size']}, Amount: ${cluster['total_amount']:.2f}")
    
    # Visualize graph
    tg.visualize_graph()
    
    # Save graph data for algorithm analysis
    tg.save_graph_data()
    
    print("\n" + "=" * 60)
    print("GRAPH ANALYSIS COMPLETED!")
    print("=" * 60)
    print("\nFiles created:")
    print("  1. graph/transaction_graph.png - Graph visualization")
    print("  2. graph/graph_data.json - Graph data for algorithm analysis")
    print("\nNext steps:")
    print("  1. Run algorithm scripts (bfs.py, dfs.py, etc.) on graph_data.json")
    print("  2. Analyze suspicious patterns for fraud investigation")

if __name__ == "__main__":
    main()