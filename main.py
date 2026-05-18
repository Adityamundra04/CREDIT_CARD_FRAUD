"""
Credit Card Fraud Detection System - Main Entry Point
DAA College Project - Design and Analysis of Algorithms
"""

import argparse
import sys
import os
from typing import Optional

def print_banner():
    """Print project banner."""
    banner = """
    ╔══════════════════════════════════════════════════════════════╗
    ║                                                              ║
    ║      CREDIT CARD FRAUD DETECTION SYSTEM                      ║
    ║      DAA College Project - Design and Analysis of Algorithms ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)

def print_menu():
    """Print main menu."""
    print("\n" + "=" * 70)
    print("MAIN MENU - Select an option:")
    print("=" * 70)
    print("\n1. Machine Learning Pipeline")
    print("   ├── 1.1 Train Fraud Detection Model")
    print("   ├── 1.2 Make Predictions")
    print("   └── 1.3 Evaluate Model Performance")
    
    print("\n2. Graph Algorithms for Fraud Analysis")
    print("   ├── 2.1 Create Transaction Graph")
    print("   ├── 2.2 Run BFS for Pattern Detection")
    print("   ├── 2.3 Run DFS for Connected Components")
    print("   ├── 2.4 Run Dijkstra's Algorithm")
    print("   ├── 2.5 Run Bellman-Ford for Cycle Detection")
    print("   └── 2.6 Run PageRank for Centrality Analysis")
    
    print("\n3. Optimization Algorithms")
    print("   ├── 3.1 Dynamic Programming for Threshold Optimization")
    print("   └── 3.2 Greedy Algorithm for Investigation Scheduling")
    
    print("\n4. Visualization and Dashboard")
    print("   ├── 4.1 Launch Interactive Dashboard")
    print("   └── 4.2 Generate All Visualizations")
    
    print("\n5. Utility Functions")
    print("   ├── 5.1 Check Data Quality")
    print("   ├── 5.2 Generate Summary Report")
    print("   └── 5.3 Run All Algorithms (Complete Pipeline)")
    
    print("\n0. Exit")
    print("\n" + "=" * 70)

def run_ml_pipeline():
    """Run machine learning pipeline."""
    print("\n" + "=" * 70)
    print("MACHINE LEARNING PIPELINE")
    print("=" * 70)
    
    print("\nSelect ML operation:")
    print("1. Train Fraud Detection Model")
    print("2. Make Predictions on New Data")
    print("3. Back to Main Menu")
    
    choice = input("\nEnter choice (1-3): ").strip()
    
    if choice == "1":
        print("\nTraining fraud detection model...")
        try:
            from ml.train_model import main as train_main
            train_main()
        except ImportError as e:
            print(f"Error: {e}")
            print("Make sure you have installed all required packages.")
        except Exception as e:
            print(f"Error during training: {e}")
    
    elif choice == "2":
        print("\nMaking predictions...")
        try:
            from ml.predict import main as predict_main
            predict_main()
        except ImportError as e:
            print(f"Error: {e}")
        except Exception as e:
            print(f"Error during prediction: {e}")
    
    elif choice == "3":
        return
    
    else:
        print("Invalid choice. Returning to main menu.")

def run_graph_algorithms():
    """Run graph algorithms."""
    print("\n" + "=" * 70)
    print("GRAPH ALGORITHMS FOR FRAUD ANALYSIS")
    print("=" * 70)
    
    print("\nSelect graph algorithm:")
    print("1. Create Transaction Graph")
    print("2. Breadth-First Search (BFS)")
    print("3. Depth-First Search (DFS)")
    print("4. Dijkstra's Algorithm")
    print("5. Bellman-Ford Algorithm")
    print("6. PageRank Algorithm")
    print("7. Back to Main Menu")
    
    choice = input("\nEnter choice (1-7): ").strip()
    
    if choice == "1":
        print("\nCreating transaction graph...")
        try:
            from graph.transaction_graph import main as graph_main
            graph_main()
        except ImportError as e:
            print(f"Error: {e}")
        except Exception as e:
            print(f"Error creating graph: {e}")
    
    elif choice == "2":
        print("\nRunning BFS for fraud pattern detection...")
        try:
            import algorithms.bfs as bfs
            # This would run BFS analysis on the graph data
            print("BFS algorithm loaded. Run specific BFS functions as needed.")
            # Example: bfs.bfs_fraud_detection(...)
        except ImportError as e:
            print(f"Error: {e}")
    
    elif choice == "3":
        print("\nRunning DFS for connected components...")
        try:
            import algorithms.dfs as dfs
            print("DFS algorithm loaded. Run specific DFS functions as needed.")
        except ImportError as e:
            print(f"Error: {e}")
    
    elif choice == "4":
        print("\nRunning Dijkstra's algorithm for shortest paths...")
        try:
            import algorithms.dijkstra as dijkstra
            print("Dijkstra's algorithm loaded.")
        except ImportError as e:
            print(f"Error: {e}")
    
    elif choice == "5":
        print("\nRunning Bellman-Ford for negative cycle detection...")
        try:
            import algorithms.bellman_ford as bellman_ford
            print("Bellman-Ford algorithm loaded.")
        except ImportError as e:
            print(f"Error: {e}")
    
    elif choice == "6":
        print("\nRunning PageRank for centrality analysis...")
        try:
            import algorithms.pagerank as pagerank
            print("PageRank algorithm loaded.")
        except ImportError as e:
            print(f"Error: {e}")
    
    elif choice == "7":
        return
    
    else:
        print("Invalid choice. Returning to main menu.")

def run_optimization_algorithms():
    """Run optimization algorithms."""
    print("\n" + "=" * 70)
    print("OPTIMIZATION ALGORITHMS")
    print("=" * 70)
    
    print("\nSelect optimization algorithm:")
    print("1. Dynamic Programming for Threshold Optimization")
    print("2. Greedy Algorithm for Investigation Scheduling")
    print("3. Back to Main Menu")
    
    choice = input("\nEnter choice (1-3): ").strip()
    
    if choice == "1":
        print("\nRunning dynamic programming for threshold optimization...")
        try:
            from algorithms.dp_threshold import main as dp_main
            dp_main()
        except ImportError as e:
            print(f"Error: {e}")
        except Exception as e:
            print(f"Error running DP: {e}")
    
    elif choice == "2":
        print("\nRunning greedy algorithm for investigation scheduling...")
        try:
            from algorithms.greedy_scheduler import main as greedy_main
            greedy_main()
        except ImportError as e:
            print(f"Error: {e}")
        except Exception as e:
            print(f"Error running greedy algorithm: {e}")
    
    elif choice == "3":
        return
    
    else:
        print("Invalid choice. Returning to main menu.")

def run_visualization():
    """Run visualization and dashboard."""
    print("\n" + "=" * 70)
    print("VISUALIZATION AND DASHBOARD")
    print("=" * 70)
    
    print("\nSelect visualization option:")
    print("1. Launch Interactive Dashboard (Streamlit)")
    print("2. Generate All Visualizations")
    print("3. Back to Main Menu")
    
    choice = input("\nEnter choice (1-3): ").strip()
    
    if choice == "1":
        print("\nLaunching interactive dashboard...")
        print("\nTo launch the dashboard, run:")
        print("  streamlit run dashboard/app.py")
        print("\nThe dashboard will open in your web browser.")
        
        launch = input("\nLaunch dashboard now? (y/n): ").strip().lower()
        if launch == 'y':
            try:
                os.system("streamlit run dashboard/app.py")
            except Exception as e:
                print(f"Error launching dashboard: {e}")
                print("Make sure Streamlit is installed: pip install streamlit")
    
    elif choice == "2":
        print("\nGenerating all visualizations...")
        # This would run all visualization scripts
        print("Visualization generation would run here.")
        print("Check individual algorithm scripts for their visualization functions.")
    
    elif choice == "3":
        return
    
    else:
        print("Invalid choice. Returning to main menu.")

def run_utilities():
    """Run utility functions."""
    print("\n" + "=" * 70)
    print("UTILITY FUNCTIONS")
    print("=" * 70)
    
    print("\nSelect utility function:")
    print("1. Check Data Quality")
    print("2. Generate Summary Report")
    print("3. Run Complete Pipeline (All Algorithms)")
    print("4. Back to Main Menu")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    if choice == "1":
        print("\nChecking data quality...")
        try:
            from utils.helpers import check_data_quality, print_data_quality_report
            import pandas as pd
            
            # Load data
            try:
                df = pd.read_csv('data/transactions_clean.csv')
                quality_metrics = check_data_quality(df)
                print_data_quality_report(quality_metrics)
            except FileNotFoundError:
                print("Error: data/transactions_clean.csv not found.")
                print("Please run the ML pipeline first.")
        
        except ImportError as e:
            print(f"Error: {e}")
        except Exception as e:
            print(f"Error checking data quality: {e}")
    
    elif choice == "2":
        print("\nGenerating summary report...")
        try:
            from utils.helpers import create_summary_report
            import pandas as pd
            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
            
            # Load predictions
            try:
                predictions_df = pd.read_csv('data/predictions.csv')
                
                # Calculate metrics
                metrics = {
                    'accuracy': accuracy_score(predictions_df['actual'], predictions_df['predicted']),
                    'precision': precision_score(predictions_df['actual'], predictions_df['predicted'], zero_division=0),
                    'recall': recall_score(predictions_df['actual'], predictions_df['predicted'], zero_division=0),
                    'f1_score': f1_score(predictions_df['actual'], predictions_df['predicted'], zero_division=0),
                    'confusion_matrix': {
                        'true_positives': ((predictions_df['actual'] == 1) & (predictions_df['predicted'] == 1)).sum(),
                        'false_positives': ((predictions_df['actual'] == 0) & (predictions_df['predicted'] == 1)).sum(),
                        'false_negatives': ((predictions_df['actual'] == 1) & (predictions_df['predicted'] == 0)).sum(),
                        'true_negatives': ((predictions_df['actual'] == 0) & (predictions_df['predicted'] == 0)).sum()
                    }
                }
                
                model_info = {
                    'model_type': 'Random Forest',
                    'n_estimators': 100,
                    'features_used': 31,  # V1-V28 + Amount + Time + engineered features
                    'training_date': '2024-01-01'  # This would be dynamic in real implementation
                }
                
                create_summary_report(metrics, model_info, 'reports/project_summary.json')
                
            except FileNotFoundError:
                print("Error: data/predictions.csv not found.")
                print("Please run the ML pipeline first.")
        
        except ImportError as e:
            print(f"Error: {e}")
        except Exception as e:
            print(f"Error generating report: {e}")
    
    elif choice == "3":
        print("\nRunning complete pipeline...")
        print("This will run all algorithms in sequence.")
        print("Note: This may take several minutes.")
        
        confirm = input("\nAre you sure? (y/n): ").strip().lower()
        if confirm != 'y':
            print("Pipeline cancelled.")
            return
        
        print("\nStarting complete pipeline execution...")
        
        # This would run all algorithms in sequence
        # For now, just print the sequence
        steps = [
            "1. Train ML model",
            "2. Generate predictions",
            "3. Create transaction graph",
            "4. Run BFS analysis",
            "5. Run DFS analysis",
            "6. Run Dijkstra's algorithm",
            "7. Run Bellman-Ford algorithm",
            "8. Run PageRank algorithm",
            "9. Run DP threshold optimization",
            "10. Run greedy scheduling",
            "11. Generate visualizations",
            "12. Create summary report"
        ]
        
        print("\nPipeline steps:")
        for step in steps:
            print(f"  {step}")
        
        print("\nTo run individual steps, use the main menu options.")
        print("Running all steps automatically is not implemented in this demo.")
    
    elif choice == "4":
        return
    
    else:
        print("Invalid choice. Returning to main menu.")

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Credit Card Fraud Detection System - DAA College Project'
    )
    
    parser.add_argument(
        '--mode',
        choices=['interactive', 'train', 'predict', 'dashboard', 'all'],
        default='interactive',
        help='Run mode: interactive (default), train, predict, dashboard, or all'
    )
    
    parser.add_argument(
        '--data',
        type=str,
        help='Path to input data file'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='output',
        help='Output directory for results'
    )
    
    return parser.parse_args()

def main():
    """Main entry point for the fraud detection system."""
    args = parse_arguments()
    
    print_banner()
    
    if args.mode == 'interactive':
        # Interactive mode - show menu
        while True:
            print_menu()
            choice = input("\nEnter your choice (0-5): ").strip()
            
            if choice == "0":
                print("\nThank you for using the Credit Card Fraud Detection System!")
                print("Goodbye!")
                break
            
            elif choice == "1":
                run_ml_pipeline()
            
            elif choice == "2":
                run_graph_algorithms()
            
            elif choice == "3":
                run_optimization_algorithms()
            
            elif choice == "4":
                run_visualization()
            
            elif choice == "5":
                run_utilities()
            
            else:
                print("Invalid choice. Please try again.")
    
    elif args.mode == 'train':
        # Direct training mode
        print("\nRunning training mode...")
        try:
            from ml.train_model import main as train_main
            train_main()
        except ImportError as e:
            print(f"Error: {e}")
    
    elif args.mode == 'predict':
        # Direct prediction mode
        print("\nRunning prediction mode...")
        try:
            from ml.predict import main as predict_main
            predict_main()
        except ImportError as e:
            print(f"Error: {e}")
    
    elif args.mode == 'dashboard':
        # Launch dashboard
        print("\nLaunching dashboard...")
        os.system("streamlit run dashboard/app.py")
    
    elif args.mode == 'all':
        # Run complete pipeline (simplified)
        print("\nRunning complete pipeline...")
        print("Note: Complete pipeline execution requires manual step-by-step execution.")
        print("Please use interactive mode or run individual scripts.")
    
    else:
        print(f"Unknown mode: {args.mode}")
        print("Use --help for usage information.")

if __name__ == "__main__":
    main()