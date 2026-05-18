# Project Summary

## What This Project Does

This is a comprehensive credit card fraud detection system built as a Design and Analysis of Algorithms (DAA) college project. The system combines machine learning with classical graph algorithms to detect fraudulent credit card transactions. It takes transaction data (from the Kaggle Credit Card Fraud dataset), builds a transaction network graph where cards and merchants are nodes and transactions are edges, then applies multiple algorithms to identify fraud patterns.

The project demonstrates practical applications of fundamental algorithms: BFS and DFS for pattern detection, Dijkstra's and Bellman-Ford for shortest path analysis, PageRank for identifying suspicious nodes, Merge Sort for ranking transactions, Dynamic Programming for threshold optimization, and Greedy algorithms for investigation scheduling. The system includes a trained Random Forest machine learning model that predicts fraud probability for each transaction, and an interactive Streamlit dashboard that visualizes all results in real-time.

The output is a complete fraud detection pipeline that can: (1) predict fraud probability for new transactions, (2) identify fraud rings and suspicious patterns in transaction networks, (3) rank transactions by risk level, (4) find optimal detection thresholds, and (5) schedule fraud investigations efficiently.

## Project Structure

```
CREDIT_CARD_FRAUD/
├── .git/                                    # Git version control
├── .gitignore                               # Git ignore file (ignores venv)
├── __pycache__/                             # Python bytecode cache
├── venv/                                    # Python virtual environment
│
├── data/                                    # Data files
│   ├── creditcard.csv                       # Original Kaggle dataset (284,807 transactions)
│   ├── synthetic_transactions.csv           # Generated synthetic data with card/merchant IDs
│   ├── fraud_graph.gpickle                  # NetworkX graph (1,100 nodes, 94,271 edges)
│   ├── predictions.csv                      # ML model predictions (actual, predicted, probability)
│   └── transactions_clean.csv               # Cleaned dataset with engineered features
│
├── models/                                  # Trained ML models
│   ├── fraud_model.pkl                      # Trained Random Forest classifier
│   └── feature_importance.png               # Feature importance visualization
│
├── algorithms/                              # DAA algorithm implementations
│   ├── bfs.py                               # Breadth-First Search for fraud pattern detection
│   ├── dfs.py                               # Depth-First Search for connected components
│   ├── dijkstra.py                          # Dijkstra's algorithm for shortest paths
│   ├── bellman_ford.py                      # Bellman-Ford for negative cycle detection
│   ├── pagerank.py                          # PageRank for node importance ranking
│   ├── dp_threshold.py                      # Dynamic Programming for threshold optimization
│   └── greedy_scheduler.py                  # Greedy algorithm for investigation scheduling
│
├── graph/                                   # Graph utilities
│   ├── transaction_graph.py                 # TransactionGraph class for graph operations
│   └── __pycache__/                         # Python bytecode cache
│
├── ml/                                      # Machine learning pipeline
│   ├── train_model.py                       # Train Random Forest fraud detection model
│   └── predict.py                           # Make predictions on new transactions
│
├── dashboard/                               # Interactive web dashboard
│   ├── app.py                               # Streamlit dashboard connecting all components
│   └── __pycache__/                         # Python bytecode cache
│
├── utils/                                   # Helper utilities
│   ├── helpers.py                           # Data loading, metrics, plotting functions
│   └── __pycache__/                         # Python bytecode cache
│
├── main.py                                  # Main entry point with interactive menu
├── graph_builder.py                         # Build transaction graph from data
├── graph_builder_efficient.py               # Efficient graph builder for large datasets
├── create_transaction_graph.py              # Create synthetic transaction data
├── graph_algos.py                           # Core graph algorithms (BFS, DFS, MST, centrality)
├── graph_algos_additions.py                 # Additional graph algorithm implementations
├── shortest_path.py                         # Dijkstra and Bellman-Ford implementations
├── sorting_dp.py                            # Merge Sort and DP threshold optimization
├── run_algorithms.py                        # Run all algorithms in sequence
├── debug_fraud.py                           # Debug script for fraud edge checking
│
├── test_graph_builder.py                    # Test graph building functionality
├── test_graph_load.py                       # Test graph loading
├── test_new_functions.py                    # Test new function integration
├── test_project.py                          # Comprehensive project test suite
├── test_sorting_dp.py                       # Test merge sort implementation
│
├── README.md                                # Project documentation
├── HOW_TO_RUN.md                            # Detailed running instructions
├── requirements.txt                         # Python dependencies
├── ADDITIONS_COMPLETE.md                    # Documentation of MST and centrality additions
├── GRAPH_ALGOS_ADDITIONS_SUMMARY.md         # Summary of graph algorithm additions
└── SORTING_DP_SUMMARY.md                    # Summary of sorting and DP implementations
```

## File-by-File Breakdown

### main.py
- **Purpose:** Main entry point providing an interactive menu system to access all project features
- **Key functions:** `print_menu()` displays options, `run_ml_pipeline()` trains/predicts, `run_graph_algorithms()` executes graph analysis, `run_optimization_algorithms()` runs DP/greedy, `run_visualization()` launches dashboard, `run_utilities()` provides data quality checks
- **Algorithms used:** None directly (orchestration layer)
- **Inputs:** User menu selections
- **Outputs:** Launches appropriate subsystems
- **Connects to:** All other modules (ml/, algorithms/, dashboard/, utils/)

### graph_builder.py
- **Purpose:** Builds NetworkX transaction graph from CSV data with card and merchant nodes
- **Key functions:** `load_transaction_data()` loads CSV, `validate_data()` checks required columns, `build_transaction_graph()` creates graph with nodes/edges, `analyze_graph_structure()` computes statistics, `find_top_merchants_by_degree()` ranks merchants, `save_graph()` saves to gpickle format
- **Algorithms used:** Graph construction (O(V+E))
- **Inputs:** data/synthetic_transactions.csv (card_id, merchant_id, amount, is_fraud, hour_of_day)
- **Outputs:** data/fraud_graph.gpickle (NetworkX graph)
- **Connects to:** create_transaction_graph.py (data source), graph_algos.py (graph consumer)

### graph_builder_efficient.py
- **Purpose:** Optimized graph builder for large datasets using chunked loading and sampling
- **Key functions:** `load_data_in_chunks()` loads CSV in chunks, `build_graph_efficiently()` builds graph with optional sampling
- **Algorithms used:** Chunked processing (O(V+E) with memory optimization)
- **Inputs:** data/transactions_clean.csv
- **Outputs:** data/fraud_graph.gpickle
- **Connects to:** Same as graph_builder.py but optimized for scale

### create_transaction_graph.py
- **Purpose:** Creates synthetic transaction data from Kaggle dataset by assigning random card/merchant IDs
- **Key functions:** `create_synthetic_transaction_data()` generates synthetic IDs, `build_graph_from_synthetic_data()` builds graph, `analyze_graph()` computes statistics, `save_graph()` saves to file
- **Algorithms used:** Random assignment, graph construction
- **Inputs:** data/creditcard.csv (Kaggle dataset)
- **Outputs:** data/synthetic_transactions.csv, data/fraud_graph.gpickle
- **Connects to:** graph_builder.py (provides data)

### graph_algos.py
- **Purpose:** Core graph algorithms for fraud detection implemented from scratch
- **Key functions:** `bfs_fraud_ring()` finds fraud rings using BFS, `dfs_fraud_chain()` finds longest fraud chain using DFS, `find_all_fraud_rings()` finds connected components, `fraud_network_mst()` computes MST using Kruskal's algorithm, `degree_centrality_ranking()` ranks merchants by centrality
- **Algorithms used:** BFS (O(V+E)), DFS (O(V+E)), Kruskal's MST (O(E log E)), Degree Centrality (O(V+E))
- **Inputs:** data/fraud_graph.gpickle
- **Outputs:** Console output with fraud rings, chains, MST edges, top merchants
- **Connects to:** shortest_path.py, sorting_dp.py, dashboard/app.py

### shortest_path.py
- **Purpose:** Shortest path algorithms for analyzing transaction paths
- **Key functions:** `dijkstra_risk_path()` finds highest-risk path using Dijkstra, `bellman_ford_fraud()` detects negative cycles using Bellman-Ford, `compare_paths()` compares both algorithms
- **Algorithms used:** Dijkstra (O((V+E) log V)), Bellman-Ford (O(V*E))
- **Inputs:** data/fraud_graph.gpickle, source/target card nodes
- **Outputs:** Shortest paths, cycle detection results
- **Connects to:** graph_algos.py, dashboard/app.py

### sorting_dp.py
- **Purpose:** Sorting and Dynamic Programming for fraud detection
- **Key functions:** `merge_sort()` sorts transactions by fraud probability (implemented from scratch), `top_risky_transactions()` finds top N risky transactions, `dp_optimal_threshold()` finds optimal detection threshold using DP
- **Algorithms used:** Merge Sort (O(n log n)), Dynamic Programming (O(k*n) where k=thresholds, n=samples)
- **Inputs:** data/predictions.csv (actual, predicted, fraud_probability)
- **Outputs:** Sorted transactions, optimal threshold, DP table with precision/recall/F1
- **Connects to:** ml/train_model.py (data source), dashboard/app.py

### ml/train_model.py
- **Purpose:** Train Random Forest classifier for fraud detection with SMOTE for class imbalance
- **Key functions:** `load_and_explore_data()` loads Kaggle dataset, `engineer_features()` creates hour_of_day/is_night/amount_log/amount_zscore, `prepare_data()` splits train/test, `handle_class_imbalance()` applies SMOTE, `train_random_forest()` trains model, `evaluate_model()` computes metrics, `save_results()` saves model and predictions
- **Algorithms used:** Random Forest (ensemble of decision trees), SMOTE (synthetic oversampling)
- **Inputs:** data/creditcard.csv
- **Outputs:** models/fraud_model.pkl, data/predictions.csv, data/transactions_clean.csv, models/feature_importance.png
- **Connects to:** ml/predict.py, sorting_dp.py, dashboard/app.py

### ml/predict.py
- **Purpose:** Make fraud predictions on new transactions using trained model
- **Key functions:** `load_model()` loads trained model, `engineer_features_for_prediction()` creates features, `predict_fraud()` makes batch predictions, `predict_single_transaction()` predicts single transaction, `batch_predict_from_csv()` processes CSV files
- **Algorithms used:** Random Forest inference
- **Inputs:** models/fraud_model.pkl, new transaction data
- **Outputs:** Predictions with fraud probability and risk level
- **Connects to:** ml/train_model.py (model source), dashboard/app.py

### dashboard/app.py
- **Purpose:** Interactive Streamlit dashboard connecting all components into unified UI
- **Key functions:** `get_graph()` loads fraud graph, `get_model()` loads ML model, `get_predictions()` loads predictions, `run_graph_analysis()` executes all graph algorithms
- **Algorithms used:** None directly (visualization and orchestration)
- **Inputs:** models/fraud_model.pkl, data/fraud_graph.gpickle, data/predictions.csv
- **Outputs:** Interactive web dashboard with 5 sections: transaction checker, top risky transactions, fraud network graph, algorithm results, shortest path finder
- **Connects to:** All modules (ml/, graph_algos.py, shortest_path.py, sorting_dp.py)

### algorithms/bfs.py
- **Purpose:** Breadth-First Search for fraud pattern detection
- **Key functions:** `load_graph()` loads graph, `bfs_fraud_detection()` finds suspicious nodes, `bfs_find_cycles()` detects cycles, `bfs_detect_money_laundering()` finds high-value paths, `bfs_analyze_network_connectivity()` finds connected components
- **Algorithms used:** BFS (O(V+E))
- **Inputs:** data/fraud_graph.gpickle
- **Outputs:** Suspicious nodes, cycles, money laundering paths, connectivity analysis
- **Connects to:** graph_algos.py (similar functionality)

### algorithms/dfs.py
- **Purpose:** Depth-First Search for connected components and path finding
- **Key functions:** `dfs_fraud_detection()` finds suspicious paths, `dfs_find_connected_components()` finds components, `dfs_detect_money_laundering()` finds laundering patterns, `dfs_find_all_paths()` finds all paths between nodes, `dfs_analyze_transaction_flow()` analyzes flow
- **Algorithms used:** DFS (O(V+E))
- **Inputs:** graph/graph_data.json
- **Outputs:** Suspicious paths, connected components, money laundering patterns
- **Connects to:** graph_algos.py (similar functionality)

### algorithms/dijkstra.py
- **Purpose:** Dijkstra's algorithm for shortest paths in weighted transaction graphs
- **Key functions:** `dijkstra_shortest_paths()` finds shortest paths, `dijkstra_fraud_detection()` detects suspicious paths, `dijkstra_find_central_nodes()` finds central nodes, `dijkstra_detect_rapid_transfers()` finds rapid transfers, `reconstruct_path()` rebuilds path
- **Algorithms used:** Dijkstra (O((V+E) log V))
- **Inputs:** graph/graph_data.json
- **Outputs:** Shortest paths, suspicious nodes, central nodes, rapid transfers
- **Connects to:** shortest_path.py (similar functionality)

### algorithms/bellman_ford.py
- **Purpose:** Bellman-Ford algorithm for negative cycle detection (circular fraud)
- **Key functions:** `bellman_ford()` finds shortest paths with negative weights, `detect_negative_cycles()` finds cycles, `trace_cycle()` reconstructs cycle, `detect_circular_transfers()` finds money laundering, `analyze_fraud_network()` analyzes network structure
- **Algorithms used:** Bellman-Ford (O(V*E))
- **Inputs:** graph/graph_data.json
- **Outputs:** Negative cycles, circular transfers, fraud network analysis
- **Connects to:** shortest_path.py (similar functionality)

### algorithms/pagerank.py
- **Purpose:** PageRank algorithm for identifying important/suspicious nodes
- **Key functions:** `pagerank()` computes PageRank scores, `identify_suspicious_accounts()` finds high-score nodes, `pagerank_with_weights()` computes weighted PageRank, `detect_money_mules()` finds balanced in/out nodes, `analyze_network_hubs()` finds hubs and authorities
- **Algorithms used:** PageRank (iterative, O(k*(V+E)) where k=iterations)
- **Inputs:** graph/graph_data.json
- **Outputs:** PageRank scores, suspicious accounts, money mules, network hubs
- **Connects to:** graph_algos.py (centrality analysis)

### algorithms/dp_threshold.py
- **Purpose:** Dynamic Programming for optimal fraud detection threshold
- **Key functions:** `optimal_threshold_dp()` finds optimal threshold minimizing cost, `threshold_sweep_analysis()` analyzes all thresholds, `plot_threshold_analysis()` visualizes results, `cost_benefit_analysis()` tests different cost assumptions
- **Algorithms used:** Dynamic Programming (O(k*n))
- **Inputs:** data/predictions.csv
- **Outputs:** Optimal threshold, cost analysis, threshold plots
- **Connects to:** sorting_dp.py (similar functionality)

### algorithms/greedy_scheduler.py
- **Purpose:** Greedy algorithm for fraud investigation scheduling
- **Key functions:** `FraudInvestigationScheduler` class with `greedy_schedule_by_priority()` schedules by priority, `greedy_schedule_by_loss_prevention()` schedules by loss, `compare_scheduling_strategies()` compares strategies, `visualize_schedule()` plots schedule
- **Algorithms used:** Greedy (O(n log n) for sorting)
- **Inputs:** data/predictions.csv
- **Outputs:** Investigation schedule, schedule visualization, comparison metrics
- **Connects to:** sorting_dp.py (uses sorted data)

### utils/helpers.py
- **Purpose:** Utility functions for data loading, metrics calculation, and visualization
- **Key functions:** `load_data()` loads CSV, `save_data()` saves CSV, `calculate_metrics()` computes accuracy/precision/recall/F1/ROC-AUC, `print_metrics()` formats output, `plot_confusion_matrix()` visualizes confusion matrix, `plot_roc_curve()` plots ROC, `save_model()`/`load_model()` model serialization, `check_data_quality()` validates data
- **Algorithms used:** None (utility functions)
- **Inputs:** Various CSV files, trained models
- **Outputs:** Metrics, plots, saved models
- **Connects to:** All modules (shared utilities)

### graph/transaction_graph.py
- **Purpose:** TransactionGraph class for graph operations and analysis
- **Key functions:** `TransactionGraph` class with `load_transactions()` loads data, `analyze_graph_structure()` computes statistics, `detect_suspicious_patterns()` finds patterns, `_detect_high_frequency_nodes()` finds high-frequency nodes, `_detect_money_mules()` finds mules, `_detect_circular_transactions()` finds cycles, `_detect_fraud_clusters()` finds clusters, `visualize_graph()` plots graph, `save_graph_data()` saves JSON
- **Algorithms used:** Graph analysis (O(V+E)), cycle detection
- **Inputs:** data/transactions_clean.csv
- **Outputs:** graph/transaction_graph.png, graph/graph_data.json
- **Connects to:** algorithms/ (provides graph data)

### run_algorithms.py
- **Purpose:** Adapter script to run DAA algorithms with transaction graph
- **Key functions:** `load_graph()` loads graph, `run_bfs_demo()` demonstrates BFS, `run_dfs_demo()` demonstrates DFS, `analyze_fraud_patterns()` analyzes patterns
- **Algorithms used:** BFS, DFS
- **Inputs:** data/fraud_graph.gpickle
- **Outputs:** Console output with algorithm demonstrations
- **Connects to:** graph_algos.py, algorithms/

### debug_fraud.py
- **Purpose:** Debug script to check fraud edges in graph
- **Key functions:** `load_graph()` loads graph, `check_fraud_edges()` checks specific node, `find_nodes_with_fraud()` finds all fraud nodes
- **Algorithms used:** Graph traversal
- **Inputs:** data/fraud_graph.gpickle
- **Outputs:** Debug information about fraud edges
- **Connects to:** graph_builder.py (debugging)

### Test Files
- **test_graph_builder.py:** Creates sample data and tests graph building
- **test_graph_load.py:** Tests graph loading from gpickle file
- **test_new_functions.py:** Verifies new functions are integrated
- **test_project.py:** Comprehensive test suite for entire project
- **test_sorting_dp.py:** Tests merge sort implementation

## Data Flow

1. **Data Ingestion:** Kaggle creditcard.csv (284,807 transactions) → `create_transaction_graph.py` generates synthetic card/merchant IDs → `data/synthetic_transactions.csv`

2. **Graph Construction:** `data/synthetic_transactions.csv` → `graph_builder.py` creates NetworkX graph with 1,100 nodes (cards + merchants) and 94,271 edges (transactions) → `data/fraud_graph.gpickle`

3. **ML Training:** `data/creditcard.csv` → `ml/train_model.py` engineers features (hour_of_day, is_night, amount_log, amount_zscore), applies SMOTE for class balance, trains Random Forest → `models/fraud_model.pkl`, `data/predictions.csv`, `data/transactions_clean.csv`

4. **Graph Analysis:** `data/fraud_graph.gpickle` → `graph_algos.py` runs BFS (finds 1 fraud ring with 193 fraud nodes), DFS (finds longest chain of 4 nodes), MST (9 nodes, 8 edges, $2,051 total weight), Centrality (ranks 100 merchants) → Console output + dashboard data

5. **Sorting & DP:** `data/predictions.csv` → `sorting_dp.py` runs Merge Sort (sorts 56,962 transactions), DP Threshold Optimization (finds optimal threshold 0.75 with F1=0.81) → Sorted transactions + optimal threshold

6. **Shortest Path:** `data/fraud_graph.gpickle` + user input (card1, card2) → `shortest_path.py` runs Dijkstra (finds highest-risk path) and Bellman-Ford (detects negative cycles) → Path + total risk amount

7. **Dashboard Integration:** All outputs → `dashboard/app.py` loads model, graph, predictions → Interactive Streamlit UI with 5 sections → Real-time fraud detection + visualization

## Algorithms & Techniques Used

| Algorithm | Where Used | File | Time Complexity | Purpose |
|-----------|-----------|------|-----------------|---------|
| **BFS** | Fraud ring detection | graph_algos.py, algorithms/bfs.py | O(V+E) | Find connected fraud components, detect cycles |
| **DFS** | Fraud chain detection | graph_algos.py, algorithms/dfs.py | O(V+E) | Find longest fraud chains, connected components |
| **Dijkstra** | Shortest path | shortest_path.py, algorithms/dijkstra.py | O((V+E) log V) | Find highest-risk transaction paths |
| **Bellman-Ford** | Negative cycle detection | shortest_path.py, algorithms/bellman_ford.py | O(V*E) | Detect circular fraud patterns |
| **Kruskal's MST** | Minimum spanning tree | graph_algos.py | O(E log E) | Find minimum-cost fraud connections |
| **PageRank** | Node importance | algorithms/pagerank.py | O(k*(V+E)) | Identify suspicious accounts, money mules |
| **Merge Sort** | Transaction sorting | sorting_dp.py | O(n log n) | Sort transactions by fraud probability |
| **Dynamic Programming** | Threshold optimization | sorting_dp.py, algorithms/dp_threshold.py | O(k*n) | Find optimal detection threshold |
| **Greedy** | Investigation scheduling | algorithms/greedy_scheduler.py | O(n log n) | Schedule fraud investigations efficiently |
| **Degree Centrality** | Merchant ranking | graph_algos.py | O(V+E) | Rank merchants by connection count |
| **Random Forest** | Fraud prediction | ml/train_model.py | O(n*m*log(n)*k) | Predict fraud probability |
| **SMOTE** | Class balancing | ml/train_model.py | O(n*k) | Handle imbalanced fraud data |

## Technologies & Libraries

| Library | Version | Used For |
|---------|---------|----------|
| **pandas** | ≥1.5.0 | Data manipulation, CSV loading |
| **numpy** | ≥1.23.0 | Numerical operations, array processing |
| **scikit-learn** | ≥1.2.0 | Random Forest, metrics, train/test split |
| **imbalanced-learn** | ≥0.10.0 | SMOTE for class imbalance |
| **networkx** | ≥3.0 | Graph data structure, algorithms |
| **matplotlib** | ≥3.7.0 | Static plotting, visualizations |
| **seaborn** | ≥0.12.0 | Statistical visualizations |
| **plotly** | ≥5.13.0 | Interactive plots in dashboard |
| **streamlit** | ≥1.24.0 | Web dashboard framework |
| **joblib** | ≥1.2.0 | Model serialization |
| **jupyter** | ≥1.0.0 | Notebook environment (optional) |
| **pytest** | ≥7.3.0 | Testing framework |

## How To Run

### Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Verify installation
python test_project.py
```

### Option 1: Interactive Menu (Recommended)
```bash
python main.py
# Select from menu:
# 1. ML Pipeline (train/predict)
# 2. Graph Algorithms (BFS/DFS/Dijkstra/etc.)
# 3. Optimization (DP/Greedy)
# 4. Dashboard
# 5. Utilities
```

### Option 2: Step-by-Step Execution
```bash
# Step 1: Generate synthetic data and build graph
python create_transaction_graph.py

# Step 2: Train ML model
python ml/train_model.py

# Step 3: Run graph algorithms
python graph_algos.py
python shortest_path.py
python sorting_dp.py

# Step 4: Launch dashboard
streamlit run dashboard/app.py
```

### Option 3: Individual Components
```bash
# Graph building
python graph_builder.py

# Specific algorithms
python algorithms/bfs.py
python algorithms/dfs.py
python algorithms/dijkstra.py
python algorithms/bellman_ford.py
python algorithms/pagerank.py
python algorithms/dp_threshold.py
python algorithms/greedy_scheduler.py

# ML prediction
python ml/predict.py

# Algorithm demonstrations
python run_algorithms.py
```

### Dashboard Usage
```bash
streamlit run dashboard/app.py
# Opens browser at http://localhost:8501
# 5 sections:
# 1. Transaction Checker - Input amount/hour, get fraud prediction
# 2. Top Risky Transactions - View top 10 sorted by merge sort
# 3. Fraud Network Graph - Interactive Plotly visualization
# 4. Algorithm Results - BFS/DFS/DP/Centrality metrics
# 5. Shortest Path Finder - Dijkstra between two cards
```

## Key Design Decisions

1. **Synthetic Transaction Graph:** The Kaggle dataset lacks card/merchant IDs, so `create_transaction_graph.py` generates synthetic relationships. This allows graph algorithm demonstrations while maintaining realistic transaction patterns. Alternative: Use real banking data with proper IDs.

2. **From-Scratch Algorithm Implementations:** BFS, DFS, Dijkstra, Bellman-Ford, Merge Sort, and DP are implemented from scratch without using library functions (except NetworkX for graph structure). This demonstrates understanding of algorithm internals for academic purposes.

3. **Dual Graph Representations:** The project uses both NetworkX graphs (for structure) and custom adjacency lists (for algorithm implementations). This shows proficiency with different data structures and allows comparison of approaches.

4. **SMOTE for Class Imbalance:** The dataset has only 0.17% fraud cases. SMOTE (Synthetic Minority Over-sampling Technique) generates synthetic fraud samples to balance classes, improving model recall from ~60% to ~82% without sacrificing precision.

5. **Feature Engineering Over Raw Data:** Instead of using raw transaction data, the system engineers features (hour_of_day, is_night, amount_log, amount_zscore) that capture temporal and statistical patterns. This improves model performance and demonstrates domain knowledge.

6. **Modular Architecture:** Each algorithm is in a separate file with a standalone `main()` function. This allows individual testing, gradual development, and easy integration into the dashboard. The `main.py` orchestrator provides unified access.

7. **Streamlit for Dashboard:** Streamlit was chosen over Flask/Django for rapid prototyping with minimal code. The entire dashboard is ~500 lines and provides interactive visualizations, real-time predictions, and algorithm result displays without HTML/CSS/JavaScript.

8. **Caching in Dashboard:** The dashboard uses `@st.cache_resource` and `@st.cache_data` decorators to cache graph loading, model loading, and algorithm execution. This prevents re-computation on every user interaction, making the UI responsive.

---

**Project Status:** Complete and functional. All algorithms implemented, tested, and integrated into dashboard. Ready for demonstration and evaluation.

**Total Files Analyzed:** 45 files (excluding .git, venv, __pycache__)

**Lines of Code:** ~15,000+ lines across Python files

**Dataset Size:** 284,807 transactions, 1,100 nodes, 94,271 edges in graph

**Model Performance:** Accuracy: 99.9%, Precision: 79.4%, Recall: 82.7%, F1: 81.0% (at optimal threshold 0.75)
