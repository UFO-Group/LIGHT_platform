#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PDF Processing Pipeline - In-Memory Execution Version (No Temporary Files)
"""

import os
import sys
import json
import glob
import traceback
from datetime import datetime
import subprocess
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    
# ================== Core Helper Functions ==================

def run_script_in_memory(script_path, replacements=None):
    """
    Reads the script, replaces configurations, and executes it directly in memory 
    without generating temporary files.
    """
    if not os.path.exists(script_path):
        print(f"❌ Error: Script not found {script_path}")
        return False

    try:
        # 1. Read code
        with open(script_path, 'r', encoding='utf-8') as f:
            code_content = f.read()

        # 2. Replace path configurations in memory
        if replacements:
            for old_str, new_str in replacements.items():
                code_content = code_content.replace(old_str, new_str)

        # 3. Create execution context (simulate independent run)
        # Must set __name__ to __main__, otherwise invoked scripts won't execute main logic
        exec_globals = {'__name__': '__main__'}

        # 4. Execute
        exec(code_content, exec_globals)
        return True

    except Exception as e:
        print(f"❌ Execution of {script_path} failed: {e}")
        traceback.print_exc()
        return False

def print_step(step_num, description):
    print(f"\n{'='*60}")
    print(f"Step {step_num}: {description}")
    print(f"{'='*60}")

# ================== Business Logic ==================

def load_config():
    config = {
        "pdf_raw_dir": "Data",
        "pdf_split_dir": "Data/Data_split",
        "output_dir": "Data/Processed_Results",
        "chunk_size": 3
    }
    
    config_file = "pipeline_config.json"
    if os.path.exists(config_file):
        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                config.update(json.load(f))
            print(f"Loading configuration from {config_file}")
        except Exception as e:
            print(f"Failed to load configuration file: {e}")
    return config

def create_directories(config):
    dirs = [
        config['pdf_raw_dir'],
        config['pdf_split_dir'],
        config['output_dir']
    ]
    for d in dirs:
        if d and not os.path.exists(d):
            os.makedirs(d, exist_ok=True)
            print(f"📁 Creating directory: {d}")

def check_pdfs(config):
    print_step(1, "Checking PDF Files")
    input_dir = config['pdf_raw_dir']
    
    if not os.path.exists(input_dir):
        print(f"❌ Directory does not exist: {input_dir}")
        return False
        
    pdf_files = [f for f in os.listdir(input_dir) if f.lower().endswith('.pdf') and not f.startswith('._')]
    
    if not pdf_files:
        print(f"❌ No PDF files found in {input_dir}")
        return False
        
    print(f"📄 Found {len(pdf_files)} PDF files")
    return True

def step_split_pdf(config):
    print_step(2, "Splitting PDFs")

    from Split_pdf import split_all_pdfs_in_folder

    split_all_pdfs_in_folder(
        config["pdf_raw_dir"],
        config["pdf_split_dir"],
        config["chunk_size"]
    )

    return True

def step_data_extraction(config):
    print_step(3, "Extracting Data")

    script_path = (
        Path(__file__).resolve().parent
        / "Data_Extraction"
        / "main_PDF_Youngsmodulus.py"
    )

    if not script_path.is_file():
        print(f"Script not found: {script_path}")
        return False

    env = os.environ.copy()
    env["LIGHT_PDF_SPLIT_DIR"] = str(
        Path(config["pdf_split_dir"]).resolve()
    )
    env["PYTHONIOENCODING"] = "utf-8"

    subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(script_path.parent.parent),
        env=env,
        check=True
    )

    return True

def step_table_generation(config):
    print_step(4, "Table Generation")
    output_csv = os.path.join(config['output_dir'], "Table_Result.csv") # <-- Modify to fixed filename
    
    replacements = {
        'root = r"Your_split_pdfs_Path"': f'root = r"{config["pdf_split_dir"]}"',
        # Note: The replacement here must match exactly 'out_csv = os.path.join(root, "Extraction_Result.csv")'
        # If Table_Generation.py only needs an out_csv variable, keep the logic unchanged
        'out_csv = os.path.join(root, "Extraction_Result.csv")': f'out_csv = r"{output_csv}"'
    }
    
    if run_script_in_memory("Table_Generation.py", replacements):
        if os.path.exists(output_csv):
            print(f"✅ Result generated: {output_csv}")
            return output_csv
    return None

def step_standardization(config, input_csv):
    print_step(5, "Unit Standardization")
    
    if not input_csv: 
        return None

    output_csv = os.path.join(config['output_dir'], "Standardized_Result.csv") # <-- Modify to fixed filename
    
    replacements = {
        'input_csv  = r"Your_split_pdfs_Path_Extraction_Result_1.csv"': f'input_csv  = r"{input_csv}"',
        'output_csv = r"Your_split_pdfs_Path_Extraction_Result_Standardize_1.csv"': f'output_csv = r"{output_csv}"'
    }
    
    if run_script_in_memory("Standardize_Units.py", replacements):
        if os.path.exists(output_csv):
            print(f"✅ Final Result: {output_csv}")
            return output_csv
    return None

def main():
    print("="*60)
    print(f"PDF Processing Pipeline (Start: {datetime.now().strftime('%H:%M:%S')})")
    print("="*60)
    
    config = load_config()
    create_directories(config)
    
    if not check_pdfs(config): return
    if not step_split_pdf(config): return
    if not step_data_extraction(config): return
    
    table_csv = step_table_generation(config)
    if not table_csv: return
    
    step_standardization(config, table_csv)
    
    print("\n" + "="*60)
    print("🎉 All done!")
    print("="*60)

if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    main()
