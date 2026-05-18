"""Test script to verify the project setup."""

import os
import sys
import subprocess

def test_imports():
    """Test that all required packages can be imported."""
    print("Testing package imports...")
    
    packages = [
        'pandas',
        'numpy',
        'sklearn',
        'imblearn',
        'joblib',
        'networkx',
        'matplotlib',
        'seaborn'
    ]
    
    for package in packages:
        try:
            __import__(package)
            print(f"✓ {package}")
        except ImportError as e:
            print(f"✗ {package}: {e}")
    
    return True

def test_data_files():
    """Test that required data files exist."""
    print("\nTesting data files...")
    
    required_files = [
        'data/creditcard.csv',
        'data/synthetic_transactions.csv',
        'data/fraud_graph.gpickle'
    ]
    
    optional_files = [
        'data/transactions_clean.csv',
        'data/predictions.csv',
        'models/fraud_model.pkl'
    ]
    
    all_good = True
    
    for file in required_files:
        if os.path.exists(file):
            size = os.path.getsize(file) / (1024 * 1024)  # MB
            print(f"✓ {file} ({size:.2f} MB)")
        else:
            print(f"✗ {file} (MISSING)")
            all_good = False
    
    print("\nOptional files:")
    for file in optional_files:
        if os.path.exists(file):
            size = os.path.getsize(file) / (1024 * 1024)  # MB
            print(f"✓ {file} ({size:.2f} MB)")
        else:
            print(f"○ {file} (not required)")
    
    return all_good

def test_scripts():
    """Test that main scripts can be imported."""
    print("\nTesting script imports...")
    
    scripts = [
        ('ml.train_model', 'train_model.py'),
        ('ml.predict', 'predict.py'),
        ('algorithms.bfs', 'bfs.py'),
        ('algorithms.dfs', 'dfs.py'),
        ('graph.transaction_graph', 'graph/transaction_graph.py'),
        ('utils.helpers', 'utils/helpers.py')
    ]
    
    for module_name, file_path in scripts:
        if os.path.exists(file_path):
            try:
                __import__(module_name)
                print(f"✓ {module_name}")
            except ImportError as e:
                print(f"✗ {module_name}: {e}")
        else:
            print(f"✗ {file_path} (file not found)")
    
    return True

def test_graph_loading():
    """Test that the graph can be loaded."""
    print("\nTesting graph loading...")
    
    try:
        import pickle
        with open('data/fraud_graph.gpickle', 'rb') as f:
            G = pickle.load(f)
        
        print(f"✓ Graph loaded successfully")
        print(f"  Nodes: {G.number_of_nodes()}")
        print(f"  Edges: {G.number_of_edges()}")
        
        # Check node types
        card_nodes = [n for n, d in G.nodes(data=True) if d.get('type') == 'card']
        merchant_nodes = [n for n, d in G.nodes(data=True) if d.get('type') == 'merchant']
        print(f"  Card nodes: {len(card_nodes)}")
        print(f"  Merchant nodes: {len(merchant_nodes)}")
        
        return True
        
    except Exception as e:
        print(f"✗ Error loading graph: {e}")
        return False

def run_quick_demo():
    """Run a quick demonstration of the project."""
    print("\n" + "=" * 60)
    print("QUICK DEMONSTRATION")
    print("=" * 60)
    
    print("\n1. Loading transaction graph...")
    try:
        import pickle
        with open('data/fraud_graph.gpickle', 'rb') as f:
            G = pickle.load(f)
        
        print(f"   Graph loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        
        # Find a merchant node
        merchant_nodes = [n for n, d in G.nodes(data=True) if d.get('type') == 'merchant']
        if merchant_nodes:
            merchant = merchant_nodes[0]
            degree = G.degree(merchant)
            print(f"   Sample merchant: {merchant} (connected to {degree} cards)")
        
        # Count fraud edges
        fraud_edges = sum(1 for _, _, data in G.edges(data=True) if data.get('fraud', 0) == 1)
        print(f"   Fraud transactions: {fraud_edges}")
        
    except Exception as e:
        print(f"   Error: {e}")
    
    print("\n2. Testing BFS algorithm...")
    try:
        from collections import deque
        
        if 'G' in locals() and merchant_nodes:
            # Simple BFS from a merchant
            start_node = merchant_nodes[0]
            visited = set()
            queue = deque([start_node])
            max_nodes = 10
            count = 0
            
            while queue and count < max_nodes:
                node = queue.popleft()
                if node not in visited:
                    visited.add(node)
                    count += 1
                    
                    # Add neighbors
                    for neighbor in G.neighbors(node):
                        if neighbor not in visited:
                            queue.append(neighbor)
            
            print(f"   BFS visited {len(visited)} nodes from {start_node}")
    
    except Exception as e:
        print(f"   Error: {e}")
    
    print("\n3. Project structure check...")
    directories = ['algorithms', 'ml', 'graph', 'dashboard', 'utils', 'models', 'data']
    for dir_name in directories:
        if os.path.exists(dir_name):
            files = [f for f in os.listdir(dir_name) if f.endswith('.py') or f.endswith('.csv') or f.endswith('.pkl')]
            print(f"   {dir_name}/: {len(files)} files")
        else:
            print(f"   {dir_name}/: (missing)")
    
    return True

def main():
    """Main test function."""
    print("=" * 60)
    print("CREDIT CARD FRAUD DETECTION PROJECT - TEST SUITE")
    print("DAA College Project - Design and Analysis of Algorithms")
    print("=" * 60)
    
    # Run tests
    test_imports()
    data_ok = test_data_files()
    test_scripts()
    graph_ok = test_graph_loading()
    
    if data_ok and graph_ok:
        print("\n" + "=" * 60)
        print("BASIC TESTS PASSED!")
        print("=" * 60)
        
        # Ask if user wants to run demo
        response = input("\nRun quick demonstration? (y/n): ").strip().lower()
        if response == 'y':
            run_quick_demo()
        
        print("\n" + "=" * 60)
        print("PROJECT READY TO USE!")
        print("=" * 60)
        print("\nTo run the project:")
        print("  1. Interactive menu: python main.py")
        print("  2. Algorithm demos: python run_algorithms.py")
        print("  3. Graph building: python graph_builder.py")
        print("  4. Dashboard: streamlit run dashboard/app.py")
        print("\nSee HOW_TO_RUN.md for detailed instructions.")
        
    else:
        print("\n" + "=" * 60)
        print("SOME TESTS FAILED")
        print("=" * 60)
        print("\nPlease check:")
        print("  1. Install requirements: pip install -r requirements.txt")
        print("  2. Generate data: python create_transaction_graph.py")
        print("  3. Check file paths and permissions")
    
    print("\nTest completed.")

if __name__ == "__main__":
    main()