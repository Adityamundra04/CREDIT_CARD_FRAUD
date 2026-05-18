# How to Run the Credit Card Fraud Detection Project

## Project Overview
This is a DAA (Design and Analysis of Algorithms) college project for credit card fraud detection using graph algorithms and machine learning.

## Prerequisites
- Python 3.7+
- Required packages (install with `pip install -r requirements.txt`)

## Installation
1. Clone or download the project
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Data Files
The project uses:
1. **Kaggle Credit Card Dataset** (`data/creditcard.csv`) - Original dataset
2. **Synthetic Transaction Data** (`data/synthetic_transactions.csv`) - Generated from Kaggle data
3. **Transaction Graph** (`data/fraud_graph.gpickle`) - NetworkX graph

## Running the Project

### Option 1: Interactive Menu (Recommended)
Run the main script for an interactive menu:
```bash
python main.py
```

### Option 2: Individual Components

#### 1. Machine Learning Pipeline
Train the fraud detection model:
```bash
python ml/train_model.py
```

Make predictions:
```bash
python ml/predict.py
```

#### 2. Graph Building
Generate synthetic transaction data and build graph:
```bash
python create_transaction_graph.py
```

Or use the graph builder with existing data:
```bash
python graph_builder.py
```

#### 3. Algorithm Demonstrations
Run all algorithm demos:
```bash
python run_algorithms.py
```

Run individual algorithms:
```bash
python algorithms/bfs.py
python algorithms/dfs.py
python algorithms/dijkstra.py
python algorithms/bellman_ford.py
python algorithms/pagerank.py
python algorithms/dp_threshold.py
python algorithms/greedy_scheduler.py
```

#### 4. Dashboard
Launch the interactive dashboard:
```bash
streamlit run dashboard/app.py
```

## Project Structure
```
CREDIT_CARD_FRAUD/
├── data/                    # Data files
│   ├── creditcard.csv      # Kaggle dataset
│   ├── synthetic_transactions.csv  # Generated transaction data
│   ├── fraud_graph.gpickle # NetworkX graph
│   ├── predictions.csv     # ML predictions
│   └── transactions_clean.csv # Cleaned data
├── algorithms/             # DAA algorithms
│   ├── bfs.py             # Breadth-First Search
│   ├── dfs.py             # Depth-First Search
│   ├── dijkstra.py        # Dijkstra's algorithm
│   ├── bellman_ford.py    # Bellman-Ford algorithm
│   ├── pagerank.py        # PageRank algorithm
│   ├── dp_threshold.py    # Dynamic Programming
│   └── greedy_scheduler.py # Greedy algorithm
├── ml/                    # Machine learning
│   ├── train_model.py     # Train fraud detection model
│   └── predict.py         # Make predictions
├── graph/                 # Graph utilities
│   └── transaction_graph.py
├── dashboard/             # Interactive dashboard
│   └── app.py
├── utils/                 # Helper functions
│   └── helpers.py
├── models/                # Saved models
│   └── fraud_model.pkl
├── main.py               # Main entry point
├── run_algorithms.py     # Algorithm demonstrations
├── graph_builder.py      # Graph building script
├── create_transaction_graph.py # Synthetic data generator
├── requirements.txt      # Python dependencies
└── README.md            # Project documentation
```

## Key Features

### 1. Machine Learning
- Feature engineering (hour_of_day, is_night, amount_log, amount_zscore)
- Class imbalance handling with SMOTE
- RandomForestClassifier with 100 trees
- Model evaluation metrics (accuracy, precision, recall, F1, ROC-AUC)

### 2. Graph Algorithms
- **BFS**: Fraud pattern detection, cycle finding, money laundering detection
- **DFS**: Path finding, connected components, transaction flow analysis
- **Dijkstra**: Shortest path analysis for transaction routing
- **Bellman-Ford**: Negative cycle detection for fraud patterns
- **PageRank**: Importance ranking of cards and merchants
- **DP Threshold**: Dynamic programming for fraud threshold optimization
- **Greedy Scheduler**: Transaction scheduling optimization

### 3. Graph Structure
- Nodes: Card IDs (prefixed "card_") and Merchant IDs (prefixed "merchant_")
- Edges: Transactions between cards and merchants
- Edge attributes: amount, fraud flag, hour_of_day, fraud_probability

## Customizing for Your Data

If you have your own transaction data with columns:
- `card_id`, `merchant_id`, `amount`, `is_fraud`, `hour_of_day`, `fraud_probability`

1. Replace `data/synthetic_transactions.csv` with your data
2. Update `graph_builder.py` to point to your file
3. Run `python graph_builder.py` to build your custom graph

## Troubleshooting

### Common Issues

1. **ModuleNotFoundError**: Install missing packages with `pip install -r requirements.txt`
2. **FileNotFoundError**: Ensure data files exist in the `data/` directory
3. **MemoryError**: The graph is large (~20MB). Close other applications if needed.
4. **NetworkX version issues**: Use `pickle.load()` instead of `nx.read_gpickle()`

### Testing
Run the test script to verify everything works:
```bash
python test_graph_load.py
python test_project.py
```

## Next Steps
1. Add your own transaction data for realistic analysis
2. Implement additional graph algorithms
3. Extend the dashboard with more visualizations
4. Optimize algorithms for larger datasets
5. Add real-time fraud detection capabilities

## Support
For issues or questions, check the code comments or refer to algorithm documentation in each script.