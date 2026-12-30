import os
import json
import numpy as np
import pandas as pd

INPUT_CSV = "final_normalized_data.csv"
JSON_OUT = "master_laboratory_dictionary.json"
OUTPUT_CSV = "explainable_criticality_scores1.csv"

# 1. Complete Relational Knowledge Map
LAB_DICTIONARY = {
    "HbA1c": {"name": "Glycated Hemoglobin", "unit": "%", "low": 4.0, "high": 6.0, "weight": 2.5, "task": "Diabetes"},
    "Glucose_Fasting": {"name": "Fasting Blood Glucose", "unit": "mg/dL", "low": 70.0, "high": 100.0, "weight": 2.0, "task": "Diabetes"},
    "Glucose_Postprandial": {"name": "Postprandial Blood Glucose", "unit": "mg/dL", "low": 80.0, "high": 140.0, "weight": 2.0, "task": "Diabetes"},
    "Glucose_Average": {"name": "Estimated Average Glucose", "unit": "mg/dL", "low": 70.0, "high": 126.0, "weight": 1.5, "task": "Diabetes"},
    "Hemoglobin": {"name": "Total Blood Hemoglobin", "unit": "g/dL", "low": 12.0, "high": 17.5, "weight": 2.5, "task": "Anemia"},
    "RBC_Count": {"name": "Total Red Blood Cell Count", "unit": "106/µL", "low": 3.8, "high": 4.8, "weight": 2.0, "task": "Anemia"},
    "Hematocrit": {"name": "Packed Cell Volume (PCV)", "unit": "%", "low": 36.0, "high": 46.0, "weight": 1.5, "task": "Anemia"},
    "MCV": {"name": "Mean Corpuscular Volume", "unit": "fL", "low": 83.0, "high": 101.0, "weight": 1.0, "task": "Anemia"},
    "MCH": {"name": "Mean Corpuscular Hemoglobin", "unit": "pg", "low": 27.0, "high": 32.0, "weight": 1.0, "task": "Anemia"},
    "MCHC": {"name": "Mean Corpuscular Hb Concentration", "unit": "g/dL", "low": 31.5, "high": 34.5, "weight": 1.0, "task": "Anemia"},
    "IRON": {"name": "Serum Iron", "unit": "µg/dL", "low": 50.0, "high": 170.0, "weight": 2.0, "task": "Anemia"},
    "Creatinine": {"name": "Serum Creatinine", "unit": "mg/dL", "low": 0.72, "high": 1.18, "weight": 3.0, "task": "Kidney"},
    "BUN": {"name": "Blood Urea Nitrogen", "unit": "mg/dL", "low": 7.0, "high": 20.08, "weight": 2.5, "task": "Kidney"},
    "Urea": {"name": "Serum Urea", "unit": "mg/dL", "low": 17.0, "high": 43.0, "weight": 2.5, "task": "Kidney"},
    "Uric_Acid": {"name": "Serum Uric Acid", "unit": "mg/dL", "low": 4.2, "high": 7.3, "weight": 1.5, "task": "Kidney"},
    "Cholesterol_Total": {"name": "Total Cholesterol", "unit": "mg/dL", "low": 100.0, "high": 200.0, "weight": 2.0, "task": "Cardiac"},
    "HDL_Cholesterol": {"name": "HDL Good Cholesterol", "unit": "mg/dL", "low": 40.0, "high": 60.0, "weight": 2.0, "task": "Cardiac"},
    "LDL_Cholesterol": {"name": "LDL Bad Cholesterol", "unit": "mg/dL", "low": 50.0, "high": 100.0, "weight": 2.0, "task": "Cardiac"},
    "Triglycerides": {"name": "Serum Triglycerides", "unit": "mg/dL", "low": 50.0, "high": 150.0, "weight": 2.0, "task": "Cardiac"},
    "TSH": {"name": "Ultrasensitive TSH", "unit": "µIU/mL", "low": 0.35, "high": 4.94, "weight": 1.5, "task": "Thyroid"},
    "WBC_Count": {"name": "Total Leukocyte Count", "unit": "103/µL", "low": 4.0, "high": 10.0, "weight": 2.0, "task": "General"},
    "Platelet_Count": {"name": "Total Platelet Count", "unit": "103/µL", "low": 150.0, "high": 410.0, "weight": 2.0, "task": "General"}
}

def generate_dictionary_and_explainable_criticality():
    if not os.path.exists(INPUT_CSV):
        print(f"Error: Missing matrix data file '{INPUT_CSV}'.")
        return

    # Write Master Laboratory Dictionary JSON structural artifact
    with open(JSON_OUT, "w") as j_file:
        json.dump(LAB_DICTIONARY, j_file, indent=4)
    print(f"Master clinical dictionary saved successfully to: '{JSON_OUT}'")

    df = pd.read_csv(INPUT_CSV)
    #covert every column except patientid to numeric
    for col in df.columns:
        if col!="Patient_ID":
            df[col]=pd.to_numeric(df[col], errors="coerce")        
    scored_records = []

    print(f"Compiling risk vectors and explainable criticality scores for {len(df)} profiles...")
    for idx, row in df.iterrows():
        record = {"Patient_ID": row["Patient_ID"]}
        task_scores = {}
        explanations = []

        for col in df.columns:
            if col == "Patient_ID" or col in ["BLOOD_GROUPING", "RH_TYPING"]:
                continue
                
            val = row[col]
            if pd.isna(val):
                continue
                
            if col in LAB_DICTIONARY:
                meta = LAB_DICTIONARY[col]
                task_scores.setdefault(meta["task"], [])
                
                # Check for critical reference out-of-bound anomalies
                if val < meta["low"] or val > meta["high"]:
                    task_scores[meta["task"]].append(meta["weight"])
                    direction = "LOW" if val < meta["low"] else "HIGH"
                    explanations.append(f"{meta['name']} is {direction} ({val} {meta['unit']})")
                else:
                    task_scores[meta["task"]].append(0.0)
            else:
                # Fallback quantile evaluation loop for secondary unmapped metrics
                col_entries = df[col].dropna()
                if len(col_entries) > 0:
                    low_bound = col_entries.quantile(0.05)
                    high_bound = col_entries.quantile(0.95)
                    task_scores.setdefault("General", [])
                    
                    if val < low_bound or val > high_bound:
                        task_scores["General"].append(1.0)
                        direction = "UNDER_EXTREME" if val < low_bound else "OVER_EXTREME"
                        explanations.append(f"{col} is {direction} ({val})")

        # Safely capture structural risk vectors without key dependency limits
        record["Diabetes_Risk"] = round(np.mean(task_scores["Diabetes"]) if "Diabetes" in task_scores and task_scores["Diabetes"] else 0.0, 3)
        record["Anemia_Risk"]   = round(np.mean(task_scores["Anemia"]) if "Anemia" in task_scores and task_scores["Anemia"] else 0.0, 3)
        record["Kidney_Risk"]   = round(np.mean(task_scores["Kidney"]) if "Kidney" in task_scores and task_scores["Kidney"] else 0.0, 3)
        record["Cardiac_Risk"]  = round(np.mean(task_scores["Cardiac"]) if "Cardiac" in task_scores and task_scores["Cardiac"] else 0.0, 3)
        record["Thyroid_Risk"]  = round(np.mean(task_scores["Thyroid"]) if "Thyroid" in task_scores and task_scores["Thyroid"] else 0.0, 3)

        # Calculate final aggregated Explainable Criticality Score across all present tests
        all_flattened_weights = [weight for sublist in task_scores.values() for weight in sublist]
        record["Explainable_Criticality_Score"] = round(np.mean(all_flattened_weights) if all_flattened_weights else 0.0, 3)
        
        # Link plain-text clinical string reasons
        record["Clinical_Explanation"] = " | ".join(explanations) if explanations else "All parameters within normal clinical limits."
        scored_records.append(record)

    # Output labeled spreadsheet matrix
    output_df = pd.DataFrame(scored_records)
    output_df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nPipeline Successful! Metrics evaluated without errors.")
    print(f"Final output file securely written to: '{OUTPUT_CSV}'")

if __name__ == "__main__":
    generate_dictionary_and_explainable_criticality()