# An Explainable AI-Based Machine Learning Framework for Clinical Risk Prediction and Adaptive Disease Dependency Graph Construction Using Laboratory Reports

**Interpret-X** is an end-to-end Explainable AI (XAI) clinical decision-support and triage framework that transforms raw PDF laboratory reports into normalized biomarker datasets, disease risk vectors, **Explainable Criticality Scores (ECS)**, and patient-specific **Disease Dependency Graphs (DDGs)**—all served through an interactive **Streamlit** dashboard with regional hospital referral guidance.

---

## Overview

Traditional clinical risk models often act as black boxes and evaluate diseases in isolation. This project bridges that gap by combining:

- **Automated PDF Report Extraction** (`pdfplumber`) to parse unstructured laboratory reports into tabular data.
- **Clinical Normalization & Scoring** using a curated master laboratory dictionary (`master_laboratory_dictionary.json`) covering **Diabetes**, **Anemia**, **Kidney**, **Cardiac**, **Thyroid**, and **General** biomarkers.
- **Graphical Lasso & Bayesian Network Structure Learning** (`scikit-learn` & `pgmpy`) to discover direct biomarker/disease associations and causal DAG pathways.
- **XGBoost + SHAP Explainability** to predict patient criticality scores and quantify each disease's exact contribution.
- **Adaptive Disease Dependency Graphs (DDGs)** that dynamically adjust node sizes, severity colors, and edge weights per patient.
- **Interactive Triage Dashboard** (`app.py`) featuring patient-level graph visualizations, risk breakdowns, and specialist/hospital referral links (Ranchi Division).

---

## Architecture

### Overall System Pipeline
![Overall Architecture](overall_architecture.png)

### Model Training & Patient Inference Architecture
![Model Architecture](model_architecture.png)

---

## Adaptive Disease Dependency Graph (DDG)

For each patient, directed edges learned via **Hill Climb Search + BIC scoring** are weighted using a fused formula that balances population-level dependencies with individual patient context:

$$\text{Edge Weight}_{u \to v} = \alpha \cdot P_{u,v} + \beta \cdot \frac{\text{SHAP}_u + \text{SHAP}_v}{2} + \gamma \cdot \frac{\text{Risk}_u + \text{Risk}_v}{2}$$

Where:
- **$\alpha = 0.50$**: Normalized **Graphical Lasso** partial correlation strength ($P_{u,v}$)
- **$\beta = 0.30$**: Normalized **SHAP** feature importance contribution
- **$\gamma = 0.20$**: Normalized **disease severity** risk score
- **Node Size**: Proportional to the patient's absolute SHAP attribution
- **Node Color**: Green (`< 0.33`, Healthy) | Amber (`0.33–0.66`, Warning) | Red (`> 0.66`, Critical)

---

## Repository Structure

```text
interpret-x-clinical-risk-prediction/
├── app.py                                 # Streamlit interactive triage & referral dashboard
├── realpipeline.py                        # Core ML pipeline (Pearson, Graphical Lasso, BN, XGBoost, SHAP, DDG)
├── extract_reports.py                     # PDF lab report parser using pdfplumber
├── normalize1.py                          # Parameter normalization & deduplication layer
├── dictionary1.py                         # Clinical dictionary builder & criticality score generator
├── master_laboratory_dictionary.json      # Reference ranges, units, weights & task mappings
├── explainable_criticality_scores1.csv    # Evaluated patient risk vectors & clinical explanations
├── final_normalized_synthetic_data.csv    # Normalized synthetic cohort dataset
├── overall_architecture.jpg               # End-to-end pipeline architecture diagram
├── model_architecture.png                 # Training & inference architecture diagram
└── README.md
```

---


## Key Features of the Dashboard (`app.py`)

- **Patient Selector & CSV Upload:** Inspect pre-evaluated patients or upload custom evaluation CSV reports.
- **Dynamic DDG Canvas:** Real-time directed graph rendering with perpendicular non-overlapping edge weight labels.
- **Automated Triage Status:** Flags patients as *Emergency Level Triage* (`score >= 1.0`) or *Stable Outpatient Status* (`score < 1.0`).
- **Root Cause Attribution & Geo-Referral:** Identifies the top SHAP risk driver and provides direct hospital website and Google Maps referral links.

---

## Tech Stack

- **Language:** Python
- **Data Processing:** Pandas, NumPy, pdfplumber
- **Machine Learning & Causal Modeling:** XGBoost, Scikit-learn (Graphical Lasso, StandardScaler), pgmpy (HillClimbSearch, BicScore)
- **Explainability:** SHAP (`TreeExplainer`)
- **Graph & Visualization:** NetworkX, Matplotlib
- **Web Interface:** Streamlit

---

## Author

**Nenee Yadav**  
B.Tech in Computer Science & Engineering, Sikkim Manipal Institute of Technology (SMIT)  
Summer Research Intern (SIPAR-2026), BIT Mesra, Ranchi  
GitHub: [@nenee13](https://github.com/nenee13)
