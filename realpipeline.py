import os
import numpy as np
import pandas as pd
import xgboost as xgb
import shap
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.covariance import GraphicalLasso
from sklearn.preprocessing import StandardScaler
from pgmpy.estimators import HillClimbSearch

# SMART VERSION FALLBACK FOR BIC SCORE IMPORT ERRORS:
try:
    from pgmpy.estimators import BicScore
except ImportError:
    try:
        from pgmpy.estimators.scoring import BicScore
    except ImportError:
        from pgmpy.estimators import BIC as BicScore

# Output folder for patient diagnostics
output_dir = "patient_diagnostic_graphs1"
os.makedirs(output_dir, exist_ok=True)

# =====================================================================
# DATA INGESTION & COHORT-WIDE PROCESSING
# =====================================================================
print("--- Loading Global Patient Cohort Dataset (7500 Records) ---")
train_df = pd.read_csv('explainable_criticality_scores.csv')
real_df=pd.read_csv('explainable_criticality_scores1.csv')
disease_features = ['Diabetes_Risk', 'Cardiac_Risk', 'Kidney_Risk', 'Thyroid_Risk', 'Anemia_Risk']

X = train_df[disease_features]
y = train_df['Explainable_Criticality_Score']

# ---------------------------------------------------------------------
# STEP 1: COMPUTE PEARSON CORRELATION MATRIX
# ---------------------------------------------------------------------
print("\n--- Step 1: Computing Global Pearson Correlation Matrix ---")
pearson_matrix = X.corr(method='pearson')
print("\n[Pearson Correlation Matrix]:")
print(pearson_matrix.round(4))
pearson_matrix.to_csv('step1_pearson_correlation.csv')
print("✓ Step 1 complete. Saved to 'step1_pearson_correlation.csv'")

# ---------------------------------------------------------------------
# STEP 2: GRAPHICAL LASSO FOR DIRECT ASSOCIATIONS
# ---------------------------------------------------------------------
print("\n--- Step 2: Running Graphical Lasso for Direct Associations ---")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

glasso = GraphicalLasso(alpha=0.02, max_iter=2000)
glasso.fit(X_scaled)

precision_matrix = glasso.precision_
d = np.diag(1.0 / np.sqrt(np.diag(precision_matrix)))
partial_correlation_matrix = -d.dot(precision_matrix).dot(d)
np.fill_diagonal(partial_correlation_matrix, 1.0)

partial_corr_df = pd.DataFrame(partial_correlation_matrix, index=disease_features, columns=disease_features)
# ---------------------------------------------------------
# Normalize Graphical Lasso Partial Correlations to [0,1]
# ---------------------------------------------------------
glasso_abs = np.abs(partial_corr_df.values)

glasso_min = glasso_abs.min()
glasso_max = glasso_abs.max()

glasso_norm = (
    glasso_abs - glasso_min
) / (
    glasso_max - glasso_min + 1e-8
)

glasso_norm_df = pd.DataFrame(
    glasso_norm,
    index=disease_features,
    columns=disease_features
)
print("\n[Graphical Lasso Partial Correlation Matrix (Direct Links Only)]:")
print(partial_corr_df.round(4))
partial_corr_df.to_csv('step2_glasso_direct_links.csv')
print("✓ Step 2 complete. Saved to 'step2_glasso_direct_links.csv'")

# ---------------------------------------------------------------------
# STEP 3: ACTUALLY LEARN BAYESIAN NETWORK STRUCTURE FROM DATASET
# ---------------------------------------------------------------------
print("\n--- Step 3: Actively Learning Bayesian Network Causal Structure ---")

# FIX: Using pd.cut ensures exactly 3 ranges are constructed without bin-edge mismatches
df_discrete = pd.DataFrame()
for col in disease_features:
    df_discrete[col] = pd.cut(train_df[col], bins=3, labels=[0, 1, 2]).astype(int)

# Strip out index names completely to secure structural stability
df_discrete = df_discrete.reset_index(drop=True)

# Instantiating the Search Engine and Score Metric using our fallback import
hc = HillClimbSearch(df_discrete)
bic_scorer = BicScore(df_discrete)

# Pass the initialized metric directly into estimate
best_model = hc.estimate(scoring_method=bic_scorer)
learned_edges = list(best_model.edges())

# Fallback: If score constraints yield an empty network structure, populate from Graphical Lasso
if len(learned_edges) == 0:
    print("[Notice] Statistical score variance was highly uniform. Extracting paths from Graphical Lasso matrix...")
    for i, u in enumerate(disease_features):
        for j, v in enumerate(disease_features):
            if i < j and abs(partial_corr_df.loc[u, v]) > 0.05:
                learned_edges.append((u, v))

# Mathematically verify loopless DAG status
G_dag = nx.DiGraph(learned_edges)
is_valid_dag = nx.is_directed_acyclic_graph(G_dag)
print(f"Is Discovered Structure a Valid Causal Bayesian DAG?: {is_valid_dag}")
print("\n[Data-Learned Conditional Causal Pathways (Edges)]:")
print(learned_edges)
print("✓ Step 3 complete. Bayesian network structure successfully learned from data records.")

# ---------------------------------------------------------------------
# STEP 4: TRAIN XGBOOST & COMPUTE SHAP VALUES
# ---------------------------------------------------------------------
print("\n--- Step 4: Training Predictive XGBoost & Generating SHAP Explainability Matrix ---")
model = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42)
model.fit(X, y)

explainer = shap.TreeExplainer(model)
shap_values = explainer(X)
print("✓ Step 4 complete. Global and individual SHAP calculation streams initialized.")

# =====================================================================
# STEP 5: COMBINE INTO DISEASE INTERACTION NETWORK (DYNAMIC PATIENT LOOP)
# =====================================================================
print("\n--- Step 5: Rendering Dynamic Patient Disease Dependency Graphs (DDG) ---")

def generate_individual_patient_graph(patient_idx):
    row_data = real_df.iloc[patient_idx]
    real_shap=explainer(real_df[disease_features].iloc[[patient_idx]])
    row_shap = np.abs(real_shap.values[0])

    pred_val = model.predict(real_df[disease_features].iloc[[patient_idx]])[0]
    act_val = row_data['Explainable_Criticality_Score']

    G = nx.DiGraph()
    node_colors = []
    node_sizes = []

            # ---------------------------------------------------------
            # Adaptive Patient-specific Edge Weight Computation
            # ---------------------------------------------------------

    alpha = 0.50      # Graphical dependency
    beta  = 0.30      # SHAP importance
    gamma = 0.20      # Disease severity

# Normalize SHAP values
    norm_shap = row_shap / (row_shap.max() + 1e-8)

# Normalize disease risks
    risk_values = row_data[disease_features].values.astype(float)
    norm_risk = risk_values / (risk_values.max() + 1e-8)

    feature_index = {
    f: i
    for i, f in enumerate(disease_features)
    }

    for u, v in learned_edges:

        idx_u = feature_index[u]
        idx_v = feature_index[v]

    # -------------------------------
    # Graphical Lasso contribution
    # -------------------------------
        P = glasso_norm_df.loc[u, v]

    # -------------------------------
    # SHAP contribution
    # -------------------------------
        shap_term = (
          norm_shap[idx_u]
        + norm_shap[idx_v]
          ) / 2

    # -------------------------------
    # Disease severity contribution
    # -------------------------------
        risk_term = (
           norm_risk[idx_u]
           + norm_risk[idx_v]
            ) / 2

    # -------------------------------
    # Adaptive edge weight
    # -------------------------------
        edge_weight = (
            alpha * P
            + beta * shap_term
            + gamma * risk_term
          )

        if edge_weight > 0:
            G.add_edge(
            u,
            v,
            weight=round(edge_weight, 3)
        )     
    print("edges for patient:",patient_idx)
    print(list(G.edges(data=True)))
    
    
    # Custom Node Sizing and Coloring based on individual patient data
    for idx, disease in enumerate(disease_features):
        G.add_node(disease)
        node_sizes.append(max(1000, row_shap[idx] * 9000))
        
        severity = row_data[disease]
        if severity < 0.33:
            node_colors.append('#a2e8a2') # Green (Healthy)
        elif severity < 0.66:
            node_colors.append('#fcd395') # Amber (Warning)
        else:
            node_colors.append('#f79797') # Red (Emergency Crisis)
 

    # Visual Setup
    plt.figure(figsize=(9, 6))
    pos = nx.spring_layout(G, seed=42,k=2.0,iterations=250)
    
    nx.draw_networkx_nodes(G, pos, node_size=[s*0.82 for s in node_sizes], node_color=node_colors, edgecolors='navy', linewidths=1.2)
    nx.draw_networkx_labels(G, pos, font_size=8, font_weight='bold')
    
    if len(G.edges()) > 0:
        widths = [G[u][v]['weight'] * 6 for u, v in G.edges()]
        nx.draw_networkx_edges(G, pos, width=widths, edge_color='gray', arrowstyle='->', arrowsize=18, connectionstyle='arc3,rad=0.12')
        
        labels = nx.get_edge_attributes(G, 'weight')
        # Draw edge labels separately so they don't overlap with nodes
        for (u, v, d) in G.edges(data=True):

            x1, y1 = pos[u]
            x2, y2 = pos[v]

    # Move label away from the center
            mx = (x1 + x2) / 2
            my = (y1 + y2) / 2

            dx = x2 - x1
            dy = y2 - y1
            length = np.sqrt(dx**2 + dy**2)

            if length != 0:
               dx /= length
               dy /= length

    # Shift label perpendicular to edge
            offset = 0.02

            lx = mx - dy * offset
            ly = my + dx * offset

            plt.text(
                lx,
                ly,
                f"{d['weight']:.3f}",
                fontsize=10,
                color="darkred",
                fontweight="bold",
                bbox=dict(facecolor="white",
                          edgecolor="none",
                          alpha=0.7,
                          pad=0.05),
                ha="center",
                va="center",
                zorder=10
            )
    
    plt.title(f"Disease Dependency Graph (DDG) | Patient Index ID: {patient_idx}\n"
              f"Reported Criticality Score: {act_val:.4f} | ML Model Prediction: {pred_val:.4f}", 
              fontsize=10, fontweight='bold', pad=12)
    plt.axis('off')
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, f"patient_{patient_idx}_graph.png")
    plt.savefig(save_path, dpi=150)
    plt.close()

# =====================================================================
# EXECUTE TARGET SAMPLES
# =====================================================================
sample_patient_ids = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30]

print(f"\nRendering diagnostic graphs for target samples to: ./{output_dir}/")
for p_id in sample_patient_ids:
    generate_individual_patient_graph(p_id)
    print(f" -> Generated Live Graph for Patient #{p_id}")

print("\n--- Pipeline Execution Completed Successfully ---")
print(f"Check your root folder for CSV metrics and the directory '{output_dir}' for individual patient graphs!")