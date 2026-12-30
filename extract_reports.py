import os
import re
import pdfplumber
import pandas as pd

DATA_FOLDER = "data"
OUTPUT_CSV = "patient_extracted_data.csv"

def clean_row_text(text, found_value):
    """
    Cleans up the line text so it forms a readable column header in Excel.
    It removes the extracted value itself from the header text.
    """
    if not text:
        return ""
    
    # Remove the number value from the line so it doesn't clutter the column name
    text = text.replace(found_value, "")
    
    # Remove common junk symbols that mess up Excel formatting
    text = re.sub(r'[:\.\-\+\*\(,\|\]\[\s]+', ' ', text)
    return text.strip()

def extract_all_possible_lines(raw_text):
    """
    Scans line-by-line. If a line contains any valid lab result number,
    it saves the entire line's text as the header and the number as the value.
    """
    patient_data = {}
    
    for line in raw_text.split('\n'):
        line_clean = " ".join(line.split()).strip()
        if not line_clean:
            continue
            
        # Regex to find a floating-point or integer number on the line
        match = re.search(r'\b(\d+(?:\.\d+)?)\b', line_clean)
        if match:
            value_str = match.group(1)
            
            # Filter out obvious document metadata like dates/years so they don't make fake columns
            if value_str in ["2024", "2025", "2026", "100", "06"]:
                continue
                
            # Create a clean header out of the entire line text
            clean_column_header = clean_row_text(line_clean, value_str)
            
            # Only save if it's a real test line (has alphabetic text characters)
            if re.search(r'[a-zA-Z]', clean_column_header) and len(clean_column_header) > 2:
                try:
                    patient_data[clean_column_header] = float(value_str)
                except ValueError:
                    continue
                    
    return patient_data

def main():
    if not os.path.exists(DATA_FOLDER):
        print(f"Error: Folder '{DATA_FOLDER}' not found. Please create it and add your 31 PDFs.")
        return

    pdf_files = sorted([f for f in os.listdir(DATA_FOLDER) if f.lower().endswith('.pdf')])
    if not pdf_files:
        print(f"No patient PDF files found in '{DATA_FOLDER}'.")
        return

    print(f"Found {len(pdf_files)} reports. Running total extraction...")
    all_patients_list = []
    
    for index, file_name in enumerate(pdf_files):
        pdf_path = os.path.join(DATA_FOLDER, file_name)
        print(f"Extracting row ({index+1}/{len(pdf_files)}): {file_name}...")
        
        raw_text = ""
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        raw_text += page_text + "\n"
        except Exception as e:
            print(f"Error reading {file_name}: {e}")
            continue
                    
        extracted_data = extract_all_possible_lines(raw_text)
        extracted_data["Patient_ID"] = f"P{index + 1}"
        all_patients_list.append(extracted_data)
        
    # Compile into a wide matrix spreadsheet
    df = pd.DataFrame(all_patients_list)
    
    # Ensure Patient_ID is column 1
    if "Patient_ID" in df.columns:
        cols = ['Patient_ID'] + [col for col in df.columns if col != 'Patient_ID']
        df = df[cols]
    
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSuccess! Open '{OUTPUT_CSV}' in Excel now. Everything has been printed.")

if __name__ == "__main__":
    main()