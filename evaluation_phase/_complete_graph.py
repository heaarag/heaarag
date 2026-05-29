import os
import glob
import json
import numpy as np
import pandas as pd
import seaborn as sns

# ==========================================
# CONFIGURATION
# ==========================================
BASE_DIR = ""
MAIN_OUTPUT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(MAIN_OUTPUT_DIR, exist_ok=True)

METHOD_MAP = {"attnuniondep": "AttnUnionDep", "cc": "ContextCite", "attribot": "AttriBoT", "hssavg": "HSSAVG", "tokenshapley": "TokenShapley"}
STRATEGY_MAP = {"kmeans": "KMeans", "top_1": "Top-1", "top_3": "Top-3"}

sns.set_theme(style="whitegrid", context="paper")

# ==========================================
# 1. DATA LOADING
# ==========================================
def parse_report_filename(filename: str):
    clean_name = filename.replace('.json', '')
    if 'report_' in clean_name:
        full_suffix = clean_name.split('report_')[1]
        parts = full_suffix.split('_')
        if len(parts) >= 2:
            model, dataset = parts[-1].upper(), parts[-2].upper()
            return full_suffix, dataset, model
    return None, None, None

def load_comprehensive_data():
    report_files = glob.glob(os.path.join(BASE_DIR, "_comparative_strategy_report_*.json"))
    records = []
    for file_path in report_files:
        full_suffix, dataset, model = parse_report_filename(os.path.basename(file_path))
        if not full_suffix: continue
        
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        summary, ranking = data.get("summary", {}), data.get("ranking_summary", {})
        attr_folder = os.path.join(BASE_DIR, f"_attribution_results_{full_suffix}")
        
        for m_key, strategies in summary.items():
            mapped_method = METHOD_MAP.get(m_key, m_key.upper())
            rank_metrics = ranking.get(m_key, {})
            runtime, memory = np.nan, np.nan
            hw_file = os.path.join(attr_folder, m_key, "hardware_metrics.jsonl")
            
            if os.path.exists(hw_file):
                with open(hw_file, 'r') as hf:
                    fixed_content = hf.read().replace('}{', '}\n{')
                
                hw_list = [json.loads(line) for line in fixed_content.split('\n') if line.strip()]
                
                if hw_list:
                    times = [d['time_seconds'] for d in hw_list if 'time_seconds' in d]
                    vrams = [d['vram_peak_gb'] for d in hw_list if 'vram_peak_gb' in d]
                    runtime = np.mean(times) if times else np.nan
                    memory = np.mean(vrams) if vrams else np.nan

            for s_key, s_metrics in strategies.items():
                logdrop_val = s_metrics.get('logdrop', rank_metrics.get('logdrop', np.nan))
                
                records.append({
                    'Dataset': dataset, 'Model': model, 'Method': mapped_method,
                    'Strategy': STRATEGY_MAP.get(s_key, s_key),
                    'Runtime (s)': runtime, 'Peak Memory (GB)': memory,
                    'AUPRC': rank_metrics.get('auprc', 0.0), 'AUROC': rank_metrics.get('auroc', 0.0),
                    'NDCG': rank_metrics.get('ndcg', 0.0), 'F1-Score': s_metrics.get('f1', 0.0),
                    'BARTScore': s_metrics.get('bartscore', 0.0), 'NLI-Score': s_metrics.get('nli', 0.0),
                    'LogDrop': logdrop_val
                })
    return pd.DataFrame(records)


# ==========================================
# 5. MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    df = load_comprehensive_data()
    if df.empty:
        print("No data found!")
        exit()

    print("[-] Exporting Master Excel with AutoFilter...")
    excel_path = os.path.join(MAIN_OUTPUT_DIR, "MASTER_Comprehensive_Results.xlsx")
    try:
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            df.to_excel(writer, index=False, sheet_name='Results')
            worksheet = writer.sheets['Results']
            worksheet.auto_filter.ref = worksheet.dimensions
    except Exception as e:
        print(f"    [!] Excel export warning (openpyxl might be missing): {e}")
        
    df.to_csv(os.path.join(MAIN_OUTPUT_DIR, "MASTER_Comprehensive_Results.csv"), index=False)
    