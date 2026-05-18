"""
Credit Card Fraud Detection Dashboard
DAA College Project - Design and Analysis of Algorithms

Connects: sorting_dp.py, graph_algos.py, shortest_path.py, graph_builder.py, ml model
Run with: streamlit run dashboard/app.py
"""

import sys
import os
import pickle
import warnings
warnings.filterwarnings("ignore")

# ── path setup so we can import sibling modules ──────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import networkx as nx
import joblib

from sorting_dp import merge_sort, dp_optimal_threshold
from graph_algos import (
    load_graph, find_all_fraud_rings, find_first_fraud_node,
    bfs_fraud_ring, dfs_fraud_chain, degree_centrality_ranking,
)
from shortest_path import dijkstra_risk_path

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* global font */
    html, body, [class*="css"] { font-family: 'Segoe UI', sans-serif; }

    /* section headers */
    .section-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: #1E3A8A;
        border-left: 5px solid #3B82F6;
        padding-left: 0.6rem;
        margin-bottom: 1rem;
    }

    /* result boxes */
    .result-safe {
        background: #F0FDF4;
        border: 2px solid #22C55E;
        border-radius: 10px;
        padding: 1.2rem 1.5rem;
        text-align: center;
    }
    .result-fraud {
        background: #FEF2F2;
        border: 2px solid #EF4444;
        border-radius: 10px;
        padding: 1.2rem 1.5rem;
        text-align: center;
    }
    .result-safe h2  { color: #16A34A; margin: 0; }
    .result-fraud h2 { color: #DC2626; margin: 0; }
    .result-safe p, .result-fraud p { margin: 0.3rem 0 0; font-size: 1.1rem; }

    /* divider */
    hr { border: none; border-top: 1px solid #E5E7EB; margin: 1.5rem 0; }
</style>
""", unsafe_allow_html=True)

# ── cached loaders ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading fraud graph…")
def get_graph():
    path = os.path.join(ROOT, "data", "fraud_graph.gpickle")
    with open(path, "rb") as f:
        return pickle.load(f)

@st.cache_resource(show_spinner="Loading ML model…")
def get_model():
    path = os.path.join(ROOT, "models", "fraud_model.pkl")
    return joblib.load(path)

@st.cache_data(show_spinner="Loading predictions…")
def get_predictions():
    path = os.path.join(ROOT, "data", "predictions.csv")
    return pd.read_csv(path)

@st.cache_data(show_spinner="Running graph algorithms…")
def run_graph_analysis():
    G = get_graph()
    rings = find_all_fraud_rings(G)
    start = find_first_fraud_node(G)
    dfs_res = dfs_fraud_chain(G, start) if start else {"chain_length": 0}
    merchants = degree_centrality_ranking(G)
    fraud_probs = get_predictions()["fraud_probability"].tolist()
    actual_labels = get_predictions()["actual"].tolist()
    opt_thresh, best_f1, dp_table = dp_optimal_threshold(fraud_probs, actual_labels)
    return rings, dfs_res, merchants, opt_thresh, best_f1, dp_table

# ── title ─────────────────────────────────────────────────────────────────────
st.markdown("# 🔍 Credit Card Fraud Detection Dashboard")
st.markdown("*DAA College Project — BFS · DFS · Dijkstra · Merge Sort · Dynamic Programming*")
st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Transaction Checker
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-title">Section 1 — Transaction Checker</div>', unsafe_allow_html=True)

with st.container():
    col_a, col_b, col_c = st.columns([1, 1, 1])

    with col_a:
        amount = st.number_input(
            "Transaction Amount ($)",
            min_value=0.01, max_value=50000.0,
            value=150.0, step=0.01,
            help="Enter the transaction amount in USD",
        )

    with col_b:
        hour = st.number_input(
            "Hour of Day (0–23)",
            min_value=0, max_value=23,
            value=14,
            help="Hour when the transaction occurred (24-hour clock)",
        )

    with col_c:
        st.markdown("<br>", unsafe_allow_html=True)
        check_btn = st.button("🔎 Check Fraud", use_container_width=True, type="primary")

    if check_btn:
        model = get_model()

        # Build the 33-feature vector the model was trained on
        # V1-V28 are PCA components from the original dataset; we set them to 0
        # (neutral / average) since we only have amount + hour from the user.
        amount_log   = np.log1p(amount)
        # Use training-set statistics from creditcard.csv (approximate)
        AMOUNT_MEAN  = 88.35
        AMOUNT_STD   = 250.12
        amount_z     = (amount - AMOUNT_MEAN) / AMOUNT_STD
        is_night     = int(hour < 4)

        feature_row = {f"V{i}": 0.0 for i in range(1, 29)}
        feature_row.update({
            "Amount":       amount,
            "hour_of_day":  hour,
            "is_night":     is_night,
            "amount_log":   amount_log,
            "amount_zscore": amount_z,
        })
        X_input = pd.DataFrame([feature_row])

        prob = float(model.predict_proba(X_input)[0][1])
        is_fraud = prob >= 0.5

        res_col1, res_col2 = st.columns([2, 1])
        with res_col1:
            if is_fraud:
                st.markdown(f"""
                <div class="result-fraud">
                    <h2>🚨 FRAUD ALERT</h2>
                    <p>Fraud probability: <strong>{prob*100:.1f}%</strong></p>
                    <p>Recommendation: Block and flag for manual review</p>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-safe">
                    <h2>✅ TRANSACTION SAFE</h2>
                    <p>Fraud probability: <strong>{prob*100:.1f}%</strong></p>
                    <p>Recommendation: Approve transaction</p>
                </div>""", unsafe_allow_html=True)

        with res_col2:
            gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=round(prob * 100, 1),
                number={"suffix": "%"},
                title={"text": "Risk Score"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#EF4444" if is_fraud else "#22C55E"},
                    "steps": [
                        {"range": [0, 40],  "color": "#DCFCE7"},
                        {"range": [40, 70], "color": "#FEF9C3"},
                        {"range": [70, 100],"color": "#FEE2E2"},
                    ],
                    "threshold": {
                        "line": {"color": "#1E3A8A", "width": 3},
                        "thickness": 0.75,
                        "value": 50,
                    },
                },
            ))
            gauge.update_layout(height=220, margin=dict(t=30, b=10, l=20, r=20))
            st.plotly_chart(gauge, use_container_width=True)

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Top Risky Transactions
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-title">Section 2 — Top Risky Transactions (Merge Sort)</div>', unsafe_allow_html=True)

with st.container():
    predictions_df = get_predictions()
    records = predictions_df.to_dict("records")
    sorted_records = merge_sort(records, "fraud_probability")
    top10 = pd.DataFrame(sorted_records[:10]).reset_index(drop=True)
    top10.index += 1  # 1-based rank

    # Style the table
    def style_row(row):
        if row["actual"] == 1:
            return ["background-color: #FEE2E2"] * len(row)
        return ["background-color: #F0FDF4"] * len(row)

    top10_display = top10.copy()
    top10_display["actual"]    = top10_display["actual"].map({1: "🔴 FRAUD", 0: "🟢 LEGIT"})
    top10_display["predicted"] = top10_display["predicted"].map({1: "🔴 FRAUD", 0: "🟢 LEGIT"})
    top10_display["fraud_probability"] = top10_display["fraud_probability"].map(lambda x: f"{x*100:.2f}%")
    top10_display.columns = ["Actual", "Predicted", "Fraud Probability"]

    st.dataframe(
        top10_display.style.apply(
            lambda row: [
                "background-color:#FEE2E2; font-weight:bold" if "FRAUD" in str(row["Actual"])
                else "background-color:#F0FDF4"
            ] * len(row),
            axis=1,
        ),
        use_container_width=True,
        height=390,
    )

    # Mini bar chart of top-10 probabilities
    fig_bar = px.bar(
        x=[f"Txn #{i}" for i in range(1, 11)],
        y=[r["fraud_probability"] for r in sorted_records[:10]],
        labels={"x": "Transaction Rank", "y": "Fraud Probability"},
        title="Top 10 Fraud Probabilities",
        color=[r["fraud_probability"] for r in sorted_records[:10]],
        color_continuous_scale=["#22C55E", "#FACC15", "#EF4444"],
    )
    fig_bar.update_layout(height=280, margin=dict(t=40, b=20), coloraxis_showscale=False)
    st.plotly_chart(fig_bar, use_container_width=True)

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Fraud Network Graph
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-title">Section 3 — Fraud Network Graph</div>', unsafe_allow_html=True)

with st.container():
    G = get_graph()

    # Degree centrality for node sizing
    centrality = nx.degree_centrality(G)

    # Identify top-5 fraud rings via BFS
    rings = find_all_fraud_rings(G)
    top5_rings = rings[:5]
    ring_node_sets = [set(r) for r in top5_rings]

    # Build a subgraph: sample fraud edges + their endpoints (keep it renderable)
    fraud_edges = [(u, v, d) for u, v, d in G.edges(data=True) if d.get("fraud", 0) == 1]
    # Limit to 300 fraud edges for performance
    sample_edges = fraud_edges[:300]
    sub_nodes = set()
    for u, v, _ in sample_edges:
        sub_nodes.add(u)
        sub_nodes.add(v)

    # Layout
    SG = G.subgraph(sub_nodes)
    pos = nx.spring_layout(SG, seed=42, k=0.4)

    # Build Plotly traces
    edge_x, edge_y = [], []
    for u, v in SG.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        mode="lines",
        line=dict(width=0.5, color="#CBD5E1"),
        hoverinfo="none",
        name="Transactions",
    )

    # Separate node groups
    card_x, card_y, card_text, card_size = [], [], [], []
    merch_x, merch_y, merch_text, merch_size = [], [], [], []
    fraud_x, fraud_y, fraud_text, fraud_size = [], [], [], []

    # Nodes involved in fraud edges
    fraud_node_ids = set()
    for u, v, d in fraud_edges:
        if d.get("fraud", 0) == 1:
            fraud_node_ids.add(u)
            fraud_node_ids.add(v)

    for node in sub_nodes:
        x, y = pos[node]
        deg = centrality.get(node, 0)
        size = 6 + deg * 120  # scale size

        if node in fraud_node_ids:
            fraud_x.append(x); fraud_y.append(y)
            fraud_text.append(f"{node}<br>Centrality: {deg:.4f}")
            fraud_size.append(size)
        elif node.startswith("MERCH_"):
            merch_x.append(x); merch_y.append(y)
            merch_text.append(f"{node}<br>Centrality: {deg:.4f}")
            merch_size.append(size)
        else:
            card_x.append(x); card_y.append(y)
            card_text.append(f"{node}<br>Centrality: {deg:.4f}")
            card_size.append(size)

    node_traces = [
        go.Scatter(x=fraud_x, y=fraud_y, mode="markers", name="Fraud Node",
                   marker=dict(color="#EF4444", size=fraud_size, line=dict(width=1, color="#fff")),
                   text=fraud_text, hoverinfo="text"),
        go.Scatter(x=merch_x, y=merch_y, mode="markers", name="Merchant",
                   marker=dict(color="#F97316", size=merch_size, line=dict(width=1, color="#fff")),
                   text=merch_text, hoverinfo="text"),
        go.Scatter(x=card_x, y=card_y, mode="markers", name="Card",
                   marker=dict(color="#3B82F6", size=card_size, line=dict(width=1, color="#fff")),
                   text=card_text, hoverinfo="text"),
    ]

    fig_net = go.Figure(data=[edge_trace] + node_traces)
    fig_net.update_layout(
        title=f"Fraud Network — {len(sub_nodes)} nodes, {len(sample_edges)} fraud edges shown",
        showlegend=True,
        hovermode="closest",
        height=560,
        margin=dict(t=50, b=20, l=20, r=20),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor="#F8FAFC",
        paper_bgcolor="#F8FAFC",
    )
    st.plotly_chart(fig_net, use_container_width=True)

    # Top-5 fraud rings summary
    st.markdown("**Top 5 Fraud Rings detected by BFS:**")
    ring_cols = st.columns(5)
    for i, (ring, col) in enumerate(zip(top5_rings, ring_cols)):
        fraud_in_ring = sum(
            1 for n in ring for nb in G.neighbors(n)
            if G[n][nb].get("fraud", 0) == 1
        )
        col.metric(
            label=f"Ring {i+1}",
            value=f"{len(ring)} nodes",
            delta=f"{fraud_in_ring} fraud edges",
        )

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — Algorithm Results Panel
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-title">Section 4 — Algorithm Results Panel</div>', unsafe_allow_html=True)

with st.container():
    rings, dfs_res, merchants, opt_thresh, best_f1, dp_table = run_graph_analysis()

    # 4 metrics side by side
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("🔵 Fraud Rings (BFS)",    f"{len(rings)}",                  "connected components")
    m2.metric("🟣 Longest Chain (DFS)",  f"{dfs_res['chain_length']} nodes", "fraud edges deep")
    m3.metric("🟡 Optimal Threshold (DP)", f"{opt_thresh:.2f}",             f"F1 = {best_f1:.4f}")
    m4.metric(
        "🔴 Top Merchant (Centrality)",
        merchants[0]["merchant_id"] if merchants else "N/A",
        f"{merchants[0]['fraud_transactions']} fraud txns" if merchants else "",
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # DP threshold chart
    dp_df = pd.DataFrame(dp_table)

    fig_dp = go.Figure()
    fig_dp.add_trace(go.Scatter(
        x=dp_df["threshold"], y=dp_df["f1"],
        mode="lines+markers", name="F1 Score",
        line=dict(color="#3B82F6", width=2),
        marker=dict(size=6),
    ))
    fig_dp.add_trace(go.Scatter(
        x=dp_df["threshold"], y=dp_df["precision"],
        mode="lines+markers", name="Precision",
        line=dict(color="#22C55E", width=2, dash="dot"),
        marker=dict(size=5),
    ))
    fig_dp.add_trace(go.Scatter(
        x=dp_df["threshold"], y=dp_df["recall"],
        mode="lines+markers", name="Recall",
        line=dict(color="#F97316", width=2, dash="dash"),
        marker=dict(size=5),
    ))
    fig_dp.add_vline(
        x=opt_thresh, line_dash="dash", line_color="#EF4444",
        annotation_text=f"Optimal: {opt_thresh}",
        annotation_position="top right",
    )
    fig_dp.update_layout(
        title="DP Threshold Optimization — Precision / Recall / F1",
        xaxis_title="Threshold",
        yaxis_title="Score",
        height=360,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=60, b=30),
    )
    st.plotly_chart(fig_dp, use_container_width=True)

    # Merchant centrality table
    if merchants:
        st.markdown("**Top Merchants by Degree Centrality:**")
        merch_df = pd.DataFrame(merchants)[["merchant_id", "centrality_score", "connected_cards", "fraud_transactions"]]
        merch_df.columns = ["Merchant ID", "Centrality", "Connected Cards", "Fraud Txns"]
        merch_df.index += 1
        st.dataframe(merch_df.style.background_gradient(subset=["Centrality"], cmap="Reds"),
                     use_container_width=True, height=320)

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — Shortest Path Finder (Dijkstra)
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-title">Section 5 — Shortest Path Finder (Dijkstra)</div>', unsafe_allow_html=True)

with st.container():
    # Show sample node IDs to help the user
    G = get_graph()
    card_nodes   = sorted([n for n in G.nodes() if n.startswith("CARD_")])[:8]
    sample_cards = ", ".join(card_nodes)

    st.caption(f"Sample card node IDs: `{sample_cards}` …")

    sp_col1, sp_col2, sp_col3 = st.columns([2, 2, 1])
    with sp_col1:
        card1_input = st.text_input("Source Card Node", value=card_nodes[0] if card_nodes else "CARD_000035")
    with sp_col2:
        card2_input = st.text_input("Target Card Node", value=card_nodes[1] if len(card_nodes) > 1 else "CARD_000039")
    with sp_col3:
        st.markdown("<br>", unsafe_allow_html=True)
        run_dijkstra = st.button("🗺️ Find Path", use_container_width=True, type="primary")

    if run_dijkstra:
        c1 = card1_input.strip()
        c2 = card2_input.strip()

        if c1 not in G.nodes():
            st.error(f"Node `{c1}` not found in the graph. Check the node ID.")
        elif c2 not in G.nodes():
            st.error(f"Node `{c2}` not found in the graph. Check the node ID.")
        else:
            with st.spinner("Running Dijkstra's algorithm…"):
                path, total_risk, hops = dijkstra_risk_path(G, c1, c2)

            if not path or path[0] != c1:
                st.warning(f"No path found between `{c1}` and `{c2}`.")
            else:
                r1, r2, r3 = st.columns(3)
                r1.metric("Path Length",      f"{hops} hops")
                r2.metric("Total Risk Amount", f"${total_risk:,.2f}")
                r3.metric("Nodes in Path",     f"{len(path)}")

                # Draw the path as a simple chain graph
                path_edges_x, path_edges_y = [], []
                path_pos = {node: (i, 0) for i, node in enumerate(path)}

                for i in range(len(path) - 1):
                    x0, y0 = path_pos[path[i]]
                    x1, y1 = path_pos[path[i + 1]]
                    path_edges_x += [x0, x1, None]
                    path_edges_y += [y0, y1, None]

                node_colors = []
                for n in path:
                    if n.startswith("MERCH_"):
                        node_colors.append("#F97316")
                    else:
                        node_colors.append("#3B82F6")

                fig_path = go.Figure()
                fig_path.add_trace(go.Scatter(
                    x=path_edges_x, y=path_edges_y,
                    mode="lines",
                    line=dict(width=3, color="#94A3B8"),
                    hoverinfo="none",
                ))
                fig_path.add_trace(go.Scatter(
                    x=[path_pos[n][0] for n in path],
                    y=[path_pos[n][1] for n in path],
                    mode="markers+text",
                    marker=dict(size=22, color=node_colors, line=dict(width=2, color="#fff")),
                    text=path,
                    textposition="top center",
                    hoverinfo="text",
                ))
                fig_path.update_layout(
                    title=f"Highest-Risk Path: {c1} → {c2}",
                    showlegend=False,
                    height=260,
                    margin=dict(t=50, b=60, l=20, r=20),
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    plot_bgcolor="#F8FAFC",
                    paper_bgcolor="#F8FAFC",
                )
                st.plotly_chart(fig_path, use_container_width=True)

                # Path table
                path_rows = []
                for i, node in enumerate(path):
                    edge_amt = 0.0
                    if i < len(path) - 1:
                        ed = G.get_edge_data(node, path[i + 1]) or {}
                        edge_amt = ed.get("amount", 0.0)
                    path_rows.append({
                        "Step": i + 1,
                        "Node": node,
                        "Type": "Merchant" if node.startswith("MERCH_") else "Card",
                        "Edge Amount ($)": f"{edge_amt:.2f}" if i < len(path) - 1 else "—",
                    })
                st.dataframe(pd.DataFrame(path_rows).set_index("Step"),
                             use_container_width=True)

# ── footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#94A3B8;font-size:0.85rem;'>"
    "Credit Card Fraud Detection · DAA College Project · "
    "BFS · DFS · Dijkstra · Merge Sort · Dynamic Programming"
    "</div>",
    unsafe_allow_html=True,
)
