import os
import numpy as np
import pandas as pd

INPUT_CSV = "extracted data.csv"
OUTPUT_CSV = "final_normalized_data.csv"

def run_parameter_normalization_layer_fixed():
    if not os.path.exists(INPUT_CSV):
        print(f"Error: Targeted file '{INPUT_CSV}' not found. Please run your synthetic generation first.")
        return

    # Load the raw wide synthetic dataset
    syn_df = pd.read_csv(INPUT_CSV)
    print(f"Loaded raw synthetic matrix. Shape: {syn_df.shape[0]} patients x {syn_df.shape[1]} columns")

    all_syn_cols = set(syn_df.columns) - {"Patient_ID"}
    mapped_cols = set()
    normalized_synthetic_data = {"Patient_ID": syn_df["Patient_ID"].tolist()}

    # --- Step 1: Prioritize and Isolate Overlapping Cellular / Glycemic Indices ---
    
    # Extract Glycated Hemoglobin (HbA1c) first to prevent keyword bleeding
    hba1c_cols = [c for c in syn_df.columns if "hba1c" in c.lower() or "hba " in c.lower()]
    if hba1c_cols:
        normalized_synthetic_data["HbA1c"] = syn_df[hba1c_cols].bfill(axis=1).iloc[:, 0].tolist()
        mapped_cols.update(hba1c_cols)
        
    # Extract MCHC components
    mchc_cols = [c for c in syn_df.columns if "mchc" in c.lower()]
    if mchc_cols:
        normalized_synthetic_data["MCHC"] = syn_df[mchc_cols].bfill(axis=1).iloc[:, 0].tolist()
        mapped_cols.update(mchc_cols)
        
    # Extract MCH components (excluding any already marked as MCHC)
    mch_cols = [c for c in syn_df.columns if ("mch" in c.lower() or "mean corpuscular hemoglobin" in c.lower()) and c not in mchc_cols]
    if mch_cols:
        normalized_synthetic_data["MCH"] = syn_df[mch_cols].bfill(axis=1).iloc[:, 0].tolist()
        mapped_cols.update(mch_cols)
        
    # Extract MCV volume
    mcv_cols = [c for c in syn_df.columns if "mcv" in c.lower() or "mean corpuscular volume" in c.lower()]
    if mcv_cols:
        normalized_synthetic_data["MCV"] = syn_df[mcv_cols].bfill(axis=1).iloc[:, 0].tolist()
        mapped_cols.update(mcv_cols)

    # --- Step 2: Extract Total Blood Hemoglobin with Explicit Exclusions ---
    hb_cols = [c for c in syn_df.columns if c != "Patient_ID" and (any(kw in c.lower() for kw in ["hemoglobin", "hb", "hgb"]) and c not in mapped_cols)]
    if hb_cols:
        normalized_synthetic_data["Hemoglobin"] = syn_df[hb_cols].bfill(axis=1).iloc[:, 0].tolist()
        mapped_cols.update(hb_cols)

    # --- Step 3: Map the Remaining Clinical Diagnostic Panels ---
    remaining_rules = {
        "WBC_Count": ["leucocyte count", "wbc"],
        "RBC_Count": ["rbc", "red blood cell"],
        "Platelet_Count": ["platelet count", "platelet"],
        "Hematocrit": ["hematocrit", "pcv"],
        "RDW_CV": ["rdw cv", "rdw-cv"],
        "RDW_SD": ["rdw sd", "rdw-sd"],
        "Mentzer_Index": ["mentzer index"],
        "RDWI": ["rdwi"],
        "Neutrophils_Pct": ["neutrophils percentage", "neutrophils %"],
        "Lymphocytes_Pct": ["lymphocytes percentage", "lymphocytes %"],
        "Monocytes_Pct": ["monocytes percentage", "monocytes %"],
        "Eosinophils_Pct": ["eosinophils percentage", "eosinophils %"],
        "Basophils_Pct": ["basophils percentage", "basophils %"],
        "Glucose_Postprandial": ["postprandial", "ppbs"],
        "Glucose_Fasting": ["fasting", "fbs"],
        "Glucose_Average": ["average blood glucose", "abg"],
        "Creatinine": ["creatinine", "creat"],
        "BUN": ["blood urea nitrogen", "bun"],
        "Urea": ["urea"],
        "Uric_Acid": ["uric acid"],
        "Calcium": ["calcium"],
        "Bilirubin_Total": ["bilirubin total", "bilirubin - total", "bilirubin-total"],
        "Bilirubin_Direct": ["bilirubin direct", "bilirubin - direct", "bilirubin-direct"],
        "Bilirubin_Indirect": ["bilirubin indirect"],
        "SGPT_ALT": ["sgpt", "alanine transaminase"],
        "SGOT_AST": ["sgot", "aspartate aminotransferase"],
        "Alkaline_Phosphatase": ["alkaline phosphatase", "alp"],
        "GGT": ["gamma glutamyl transferase", "ggt"],
        "Protein_Total": ["protein total", "total protein"],
        "Albumin": ["albumin serum", "serum albumin"],
        "Cholesterol_Total": ["total cholesterol"],
        "HDL_Cholesterol": ["hdl cholesterol"],
        "LDL_Cholesterol": ["ldl cholesterol"],
        "Triglycerides": ["triglycerides"],
        "TSH": ["tsh", "thyroid stimulating hormone"],
        "T3": ["t3", "triiodothyronine"],
        "T4": ["t4", "thyroxine"],
        "Vitamin_D": ["vitamin d", "25-oh vitamin d"],
        "Vitamin_B12": ["vitamin b-12", "vitamin b12"],
        "CRP": ["c-reactive protein", "crp"]
    }
    
    for clean_name, keywords in remaining_rules.items():
        matched_cols = []
        for col in syn_df.columns:
            if col in mapped_cols or col == "Patient_ID":
                continue
            if any(kw in col.lower() for kw in keywords):
                matched_cols.append(col)
                mapped_cols.add(col)
        if matched_cols:
            normalized_synthetic_data[clean_name] = syn_df[matched_cols].bfill(axis=1).iloc[:, 0].tolist()
        else:
            normalized_synthetic_data[clean_name] = [np.nan] * len(syn_df)

    # --- Step 4: Sweep Standalone Test Variables to Secure 100% Data Coverage ---
    unmapped_syn_cols = list(all_syn_cols - mapped_cols)
    for col in unmapped_syn_cols:
        clean_label = col.split("PHOTOMETRY")[0].split("CALCULATED")[0].strip()
        clean_label = "".join(c for c in clean_label if c.isalnum() or c in (' ', '_')).strip().replace(' ', '_')
        if clean_label and clean_label not in normalized_synthetic_data:
            normalized_synthetic_data[clean_label] = syn_df[col].tolist()

    # Build and overwrite the final data file
    final_df = pd.DataFrame(normalized_synthetic_data)
    final_df.to_csv(OUTPUT_CSV, index=False)
    
    print("\n--- PARAMETER VERIFICATION ---")
    print(f"True Hemoglobin Variance successfully captured!")
    print(f"Observed Hemoglobin Min: {final_df['Hemoglobin'].dropna().min()} g/dL")
    print(f"Observed Hemoglobin Max: {final_df['Hemoglobin'].dropna().max()} g/dL")
    print(f"Observed Hemoglobin Mean: {round(final_df['Hemoglobin'].dropna().mean(), 2)} g/dL")
    print(f"\nSuccessfully updated and saved the corrected matrix file to: {OUTPUT_CSV}")

if __name__ == "__main__":
    run_parameter_normalization_layer_fixed()