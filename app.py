import os
import numpy as np
import pandas as pd
import xgboost as xgb
import shap
import networkx as nx
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.covariance import GraphicalLasso
from sklearn.preprocessing import StandardScaler

import warnings
warnings.filterwarnings("ignore")

# Set page configuration for professional medical dashboard layout
st.set_page_config(page_title="Interpret-X Triage Dashboard", layout="wide", page_icon="🏥")

# Setup temporary directory for holding generated plot assets
output_dir = "ui_generated_graphs"
os.makedirs(output_dir, exist_ok=True)

# Helper version fallbacks for pgmpy BIC score structure initialization
try:
    from pgmpy.estimators import BicScore
except ImportError:
    try:
        from pgmpy.estimators.scoring import BicScore
    except ImportError:
        from pgmpy.estimators import BIC as BicScore
from pgmpy.estimators import HillClimbSearch

# =====================================================================
# CORE CACHED BACKEND ENGINE (SYNCHRONIZED WITH REALPIPELINE.PY)
# =====================================================================
@st.cache_resource
def initialize_cohort_engine():
    """Trains models and derives structural data properties from baseline matrices[cite: 7, 8]."""
    if not os.path.exists('explainable_criticality_scores.csv'):
        return None, None, None, None
        
    train_df = pd.read_csv('explainable_criticality_scores.csv')
    disease_features = ['Diabetes_Risk', 'Cardiac_Risk', 'Kidney_Risk', 'Thyroid_Risk', 'Anemia_Risk']
    
    X_train = train_df[disease_features]
    y_train = train_df['Explainable_Criticality_Score']
    
    # Preprocessing & Graphical Lasso Matrix Setup[cite: 7, 8]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    glasso = GraphicalLasso(alpha=0.02, max_iter=2000)
    glasso.fit(X_scaled)
    
    precision_matrix = glasso.precision_
    d = np.diag(1.0 / np.sqrt(np.diag(precision_matrix)))
    partial_correlation_matrix = -d.dot(precision_matrix).dot(d)
    np.fill_diagonal(partial_correlation_matrix, 1.0)
    partial_corr_df = pd.DataFrame(partial_correlation_matrix, index=disease_features, columns=disease_features)
    
    # Normalize Graphical Lasso Partial Correlations to [0,1][cite: 8]
    glasso_abs = np.abs(partial_corr_df.values)
    glasso_min = glasso_abs.min()
    glasso_max = glasso_abs.max()
    glasso_norm = (glasso_abs - glasso_min) / (glasso_max - glasso_min + 1e-8)
    glasso_norm_df = pd.DataFrame(glasso_norm, index=disease_features, columns=disease_features)
    
    # Bayesian Structural Network Learning[cite: 7, 8]
    df_discrete = pd.DataFrame()
    for col in disease_features:
        df_discrete[col] = pd.cut(train_df[col], bins=3, labels=[0, 1, 2]).astype(int)
    df_discrete = df_discrete.reset_index(drop=True)
    
    hc = HillClimbSearch(df_discrete)
    bic_scorer = BicScore(df_discrete)
    best_model = hc.estimate(scoring_method=bic_scorer)
    learned_edges = list(best_model.edges())
    
    if len(learned_edges) == 0:
        for i, u in enumerate(disease_features):
            for j, v in enumerate(disease_features):
                if i < j and abs(partial_corr_df.loc[u, v]) > 0.05:
                    learned_edges.append((u, v))
                    
    # XGBoost Backbone & SHAP Setup[cite: 7, 8]
    model = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42)
    model.fit(X_train, y_train)
    explainer = shap.TreeExplainer(model)
    
    return model, explainer, glasso_norm_df, learned_edges

# Initialize components[cite: 7]
with st.spinner("Initializing Preprocessing Layers & Cohort Baseline Models..."):
    engine_results = initialize_cohort_engine()

if engine_results[0] is None:
    st.error("Missing baseline training registry: 'explainable_criticality_scores.csv' must be present in the working directory.")
    st.stop()

model, explainer, glasso_norm_df, learned_edges = engine_results
disease_features = ['Diabetes_Risk', 'Cardiac_Risk', 'Kidney_Risk', 'Thyroid_Risk', 'Anemia_Risk']

# =====================================================================
# UI FRONTEND ARCHITECTURE[cite: 7]
# =====================================================================
st.title("🏥 Interpret-X Live Triage & Referral Gateway")
st.markdown("### Patient-Specific Explainable Risk Graph Architecture Hub — Ranchi Division")

st.sidebar.header("📁 Patient Report Data Manager")
use_default = st.sidebar.checkbox("Use Default Evaluation Report File (`explainable_criticality_scores1.csv`)", value=True)

eval_df = None
if use_default:
    if os.path.exists('explainable_criticality_scores1.csv'):
        eval_df = pd.read_csv('explainable_criticality_scores1.csv')
    else:
        st.sidebar.warning("Default `explainable_criticality_scores1.csv` file not found.")
else:
    uploaded_file = st.sidebar.file_uploader("Upload Evaluation CSV Report:", type=["csv"])
    if uploaded_file is not None:
        eval_df = pd.read_csv(uploaded_file)

if eval_df is not None:
    if not all(feat in eval_df.columns for feat in disease_features):
        st.error(f"Invalid feature schema! Column list mismatch.")
    else:
        st.sidebar.success(f"Report verified successfully.")
        
        patient_selection = st.sidebar.selectbox(
            "Select Individual Patient Index to Evaluate:", 
            options=range(len(eval_df)),
            format_func=lambda idx: f"Index #{idx} (Patient ID: {eval_df.iloc[idx].get('Patient_ID', 'N/A')})"
        )
        
        patient_data = eval_df.iloc[[patient_selection]]
        X_patient = patient_data[disease_features]
        
        predicted_score = model.predict(X_patient)[0]
        shap_values_patient = explainer(X_patient)
        row_shap = np.abs(shap_values_patient.values[0])
        
        primary_driver_idx = np.argmax(row_shap)
        primary_driver_name = disease_features[primary_driver_idx]
        
        # --- FIXED STATIC LOCAL REFERRAL MATRIX (RANCHI, JHARKHAND) ---
        referral_matrix = {
            'Diabetes_Risk': {
                "specialist": "Dr. Shailendra Kumar (Consultant Endocrinologist & Diabetologist)",
                "hospital": "Apollo Clinic & Diagnostics - Main Road, Ranchi",
                "url": "https://www.apolloclinic.com/clinic-locator/india/jharkhand/ranchi/ranchi",
                "map_link": "https://www.google.com/maps/search/?api=1&query=Apollo+Clinic+Main+Road+Ranchi+Jharkhand",
                "reason": "Acute glycemic/metabolic variations parsed. Divert directly to Apollo Endocrine panel tracking tools near Line Tank Road."
            },
            'Thyroid_Risk': {
                "specialist": "Department of Endocrinology & Metabolic Disorders",
                "hospital": "Bhagwan Mahavir Manipal Hospital (Formerly Medica) - Bariatu Road, Ranchi",
                "url": "https://www.hexahealth.com/ranchi/hospital/bhagwan-mahavir-medica-superspecialty-hospital",
                "map_link": "https://www.google.com/maps/search/?api=1&query=Bhagwan+Mahavir+Manipal+Hospital+Ranchi",
                "reason": "Hormonal metric instability signature detected. Endocrine reassessment and thyroid optimization routing passed to Manipal Hospitals Bariatu sector."
            },
            'Cardiac_Risk': {
                "specialist": "Dr. Rajesh Kumar Jha (Senior Interventional Cardiologist)",
                "hospital": "Pulse Super Speciality Hospital - Bariatu, Ranchi",
                "url": "https://thepulsehealthcare.in/",
                "map_link": "https://www.google.com/maps/search/?api=1&query=Pulse+Super+Speciality+Hospital+Bariatu+Ranchi",
                "reason": "Elevated dynamic cardiovascular stress trends tracked. Route for target Echocardiography and advanced coronary status mapping near Harihar Singh Road."
            },
            'Kidney_Risk': {
                "specialist": "Dr. Amit Kumar (Senior Nephrologist / Renal Care Specialist)",
                "hospital": "Bhagwan Mahavir Manipal Hospital - Near Booty More, Ranchi",
                "url": "https://www.hexahealth.com/ranchi/hospital/bhagwan-mahavir-medica-superspecialty-hospital",
                "map_link": "https://www.google.com/maps/search/?api=1&query=Bhagwan+Mahavir+Manipal+Hospital+Ranchi",
                "reason": "Altered metabolic parameter clearance tracks noted. Requires rapid nephrology assessment to optimize localized renal protection strategies at Booty More."
            },
            'Anemia_Risk': {
                "specialist": "Department of Clinical Hematology & Pathology",
                "hospital": "Rajendra Institute of Medical Sciences (RIMS) - Bariatu, Ranchi",
                "url": "https://www.rimsranchi.ac.in/",
                "map_link": "https://www.google.com/maps/search/?api=1&query=Rajendra+Institute+of+Medical+Sciences+Ranchi",
                "reason": "Hemoglobin system concentration indices indicate abnormal thresholds. Route to RIMS hematology pathology division for active panel tracking."
            }
        }
        
        rec_details = referral_matrix.get(primary_driver_name, {
            "specialist": "General Medical Practitioner",
            "hospital": "Sadar Hospital Ranchi",
            "url": "https://ranchi.nic.in/public-utilities/health/",
            "map_link": "https://www.google.com/maps/search/?api=1&query=Sadar+Hospital+Purulia+Road+Ranchi",
            "reason": "Systemic general health panel check recommended."
        })

        # --- GRAPHICS CANVAS RENDER & DISPLAYS ---
        col1, col2 = st.columns([3, 2])
        
        with col1:
            st.subheader(f"📊 Disease Dependency Graph (DDG)")
            
            G = nx.DiGraph()
            node_colors = []
            node_sizes = []
            
            # Adaptive Patient-specific Edge Weight Parameters[cite: 8]
            alpha = 0.50      # Graphical dependency
            beta  = 0.30      # SHAP importance
            gamma = 0.20      # Disease severity
            
            norm_shap = row_shap / (row_shap.max() + 1e-8)
            risk_values = patient_data[disease_features].values.astype(float)[0]
            norm_risk = risk_values / (risk_values.max() + 1e-8)
            
            feature_index = {f: i for i, f in enumerate(disease_features)}
            
            # Construct Adaptive Fused Edges[cite: 8]
            for u, v in learned_edges:
                idx_u = feature_index[u]
                idx_v = feature_index[v]
                
                P = glasso_norm_df.loc[u, v]
                shap_term = (norm_shap[idx_u] + norm_shap[idx_v]) / 2
                risk_term = (norm_risk[idx_u] + norm_risk[idx_v]) / 2
                
                edge_weight = (alpha * P + beta * shap_term + gamma * risk_term)
                
                if edge_weight > 0:
                    G.add_edge(u, v, weight=round(edge_weight, 3))
            
            # Custom Node Sizing and Coloring based on individual patient data[cite: 8]
            for idx, disease in enumerate(disease_features):
                G.add_node(disease)
                node_sizes.append(max(1000, row_shap[idx] * 9000))
                severity = patient_data[disease].values[0]
                if severity < 0.33:
                    node_colors.append('#a2e8a2') # Green (Healthy)
                elif severity < 0.66:
                    node_colors.append('#fcd395') # Amber (Warning)
                else:
                    node_colors.append('#f79797') # Red (Emergency Crisis)
                    
            fig, ax = plt.subplots(figsize=(9, 6.5))
            pos = nx.spring_layout(G, seed=42, k=2.0, iterations=250)
            
            nx.draw_networkx_nodes(G, pos, node_size=[s*0.82 for s in node_sizes], node_color=node_colors, edgecolors='navy', linewidths=1.2, ax=ax)
            nx.draw_networkx_labels(G, pos, font_size=8, font_weight='bold', ax=ax)
            
            if len(G.edges()) > 0:
                widths = [G[u][v]['weight'] * 6 for u, v in G.edges()]
                nx.draw_networkx_edges(G, pos, width=widths, edge_color='gray', arrowstyle='->', arrowsize=18, connectionstyle='arc3,rad=0.12', ax=ax)
                
                # Shift label perpendicular to edge to avoid text clashes[cite: 8]
                for (u, v, d) in G.edges(data=True):
                    x1, y1 = pos[u]
                    x2, y2 = pos[v]
                    mx = (x1 + x2) / 2
                    my = (y1 + y2) / 2
                    dx = x2 - x1
                    dy = y2 - y1
                    length = np.sqrt(dx**2 + dy**2)
                    if length != 0:
                        dx /= length
                        dy /= length
                    offset = 0.02
                    lx = mx - dy * offset
                    ly = my + dx * offset
                    
                    plt.text(
                        lx, ly, f"{d['weight']:.3f}",
                        fontsize=10, color="darkred", fontweight="bold",
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=0.05),
                        ha="center", va="center", zorder=10
                    )
                    
            plt.axis('off')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with col2:
            st.subheader("📋 Triage Metrics & Recommended Hospital Referral")
            st.metric(label="Model Predicted Criticality Score", value=f"{predicted_score:.4f}")
            
            if predicted_score >= 1.0:
                st.error("🚨 EMERGENCY LEVEL TRIAGE STATUS: Inpatient admission required.")
            else:
                st.success("🟢 STABLE OUTPATIENT STATUS: Outpatient consultation appropriate.")
                
            st.markdown("---")
            st.markdown("### 🥼 Recommended Medical Practitioner Portal")
            st.info(f"**Target Specialist Assignment:**\n{rec_details['specialist']}")
            st.markdown(f"**Recommended Institution:**\n*{rec_details['hospital']}*")
            st.markdown(f"**Referral Reasoning:**\n{rec_details['reason']}")
            st.markdown(f"*Root Cause Attribution: Core SHAP extraction mapped primary intensity to feature: `{primary_driver_name}`*")
            
            st.markdown("---")
            st.markdown("**🌐 Geo-Referral Operations Command (Ranchi Regional Hub):**")
            
            btn_col1, btn_col2 = st.columns(2)
            with btn_col1:
                st.link_button(
                    label="🌐 Open Official Website",
                    url=rec_details['url'],
                    type="primary",
                    use_container_width=True
                )
            with btn_col2:
                st.link_button(
                    label="📍 View Location on Google Maps",
                    url=rec_details['map_link'],
                    type="secondary",
                    use_container_width=True
                )
            
            st.markdown("---")
            st.markdown("**Isolated Patient Risk Metrics Overview:**")
            st.dataframe(patient_data[disease_features].style.format("{:.4f}"))

else:
    st.info("💡 Clinical Action Panel: Ensure `explainable_criticality_scores1.csv` rests inside your workspace directory or uncheck the default toggle box in the sidebar panel to upload alternative diagnostic sheets manually.")