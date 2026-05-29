import json
import argparse
import random
import re
import os
import glob
from itertools import combinations
from collections import defaultdict
import pandas as pd
from vllm import LLM, SamplingParams

# ==========================================
# 1. PROMPT TEMPLATE (UPDATED FOR CONTEXT)
# ==========================================
JUDGE_PROMPT_TEMPLATE = """You are an impartial and expert judge. Your task is to evaluate which candidate 'Evidence' is more helpful and sufficient to verify the provided 'Target Answer' based on the original 'Query'.

QUERY: {query}
TARGET ANSWER: {target_answer}

CANDIDATE A:
[Extracted Sentence]: {candidate_a}
[Surrounding Document Context]: {context_a}

CANDIDATE B:
[Extracted Sentence]: {candidate_b}
[Surrounding Document Context]: {context_b}

Evaluation Criteria:
- Which candidate's extracted sentence more directly and completely supports the claims made in the Target Answer in the context of the Query?
- Use the surrounding document context ONLY to understand the full meaning of the extracted sentence. The quality of the extraction itself is what matters.
- Penalize candidates that contain hallucinated or irrelevant information.

Output your evaluation STRICTLY in the following JSON format. Do not provide any explanations or reasoning, just declare the winner.
{{
  "winner": "A" 
}}
Note: For 'winner', strictly use "A", "B", or "Tie".
"""

# ==========================================
# NEW: CONTEXT EXTRACTION LOGIC
# ==========================================
def apply_highlight(content_body, sentence):
    content_body = re.sub(r'<[a-zA-Z\/][^>]*>', ' ', content_body)
    if not sentence.strip(): return content_body
    
    try:
        escaped_sentence = re.escape(sentence.strip())
        regex_pattern = re.sub(r'\\\s+', r'\\s+', escaped_sentence)
        return re.sub(f"({regex_pattern})", r"<HIGHLIGHT>\1</HIGHLIGHT>", content_body, flags=re.IGNORECASE)
    except Exception:
        words = re.findall(r'\w+', sentence)
        if not words: return content_body
        regex = r'\b' + r'\W+'.join([re.escape(w) for w in words]) + r'\b'
        try:
            return re.sub(f"({regex})", r"<HIGHLIGHT>\1</HIGHLIGHT>", content_body, flags=re.IGNORECASE)
        except Exception:
            return content_body

def extract_context_preview(html_content_body):
    matches = list(re.finditer(r"<HIGHLIGHT>.*?</HIGHLIGHT>", html_content_body, flags=re.DOTALL))
    if not matches:
        return "Context not found."
        
    m1 = matches[0]
    before_text = html_content_body[:m1.start()].strip()
    after_text = html_content_body[m1.end():].strip()
    
    before_text = re.sub(r"</?HIGHLIGHT[^>]*>", "", before_text)
    after_text = re.sub(r"</?HIGHLIGHT[^>]*>", "", after_text)
    
    before_sentences = [s for s in re.split(r'(?<=[.!?])\s+|\n+', before_text) if s.strip()]
    c_before = " ".join(before_sentences[-2:]) if len(before_sentences) >= 2 else before_text
    
    after_sentences = [s for s in re.split(r'(?<=[.!?])\s+|\n+', after_text) if s.strip()]
    c_after = " ".join(after_sentences[:2]) if len(after_sentences) >= 2 else after_text
    
    if len(c_before) > 300: c_before = "..." + c_before[-300:]
    if len(c_after) > 300: c_after = c_after[:300] + "..."
    
    raw_match = m1.group().replace("<HIGHLIGHT>", "").replace("</HIGHLIGHT>", "")
    return f"... {c_before} [ {raw_match} ] {c_after} ..."

def get_context_for_sentence(sentence, query_urls, scraped_websites):
    if not sentence.strip():
        return "N/A"
        
    for url in query_urls:
        if url in scraped_websites and scraped_websites[url].strip() != "":
            body = scraped_websites[url]
            highlighted_body = apply_highlight(body, sentence)
            if highlighted_body != body:
                return extract_context_preview(highlighted_body)
    return "Surrounding context not found in scraped documents."

def load_scraped_websites_for_arena(scraped_dir):
    scraped_data = {}
    if not scraped_dir or not os.path.exists(scraped_dir):
        print(f"[!] Warning: Scraped directory not found at {scraped_dir}")
        return scraped_data

    search_pattern = os.path.join(scraped_dir, "*.txt")
    file_paths = glob.glob(search_pattern)
    
    for file_path in file_paths:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                if not lines: continue
                first_line = lines[0]
                if first_line.startswith("URL:"):
                    url = first_line.replace("URL:", "").strip()
                    cropped_content = "".join(lines[2:]) if len(lines) > 3 else ""
                    scraped_data[url] = cropped_content.strip()
        except Exception:
            pass
    return scraped_data

# ==========================================
# 2. DATA MERGING & LOADING FUNCTION
# ==========================================
def load_and_merge_data(dataset_path, report_paths):
    print(f"[-] Loading dataset from: {dataset_path}")
    dataset_mapping = {}
    
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip(): 
                continue
            data = json.loads(line)
            q_id = data.get("id")
            
            urls = [c.get("link_target") for c in data.get("citations", []) if c.get("link_target")]
            
            dataset_mapping[q_id] = {
                "query": data.get("query", ""),
                "target_answer": data.get("response", ""),
                "urls": urls
            }
            
    print(f"[-] Dataset loaded. Found {len(dataset_mapping)} original queries.")
    merged_entries = {}
    
    for report_path in report_paths:
        print(f"[-] Processing report file: {report_path}")
        with open(report_path, 'r', encoding='utf-8') as f:
            report_data = json.loads(f.read())
            details = report_data.get("details", [])
            
            for item in details:
                q_id = item.get("id")
                if q_id not in merged_entries:
                    ds_info = dataset_mapping.get(q_id, {"query": "N/A", "target_answer": "N/A", "urls": []})
                    merged_entries[q_id] = {
                        "id": q_id,
                        "query": ds_info["query"],
                        "target_answer": ds_info["target_answer"],
                        "urls": ds_info["urls"],
                        "methods": {}
                    }
                
                methods_dict = item.get("methods", {})
                for method_name, method_data in methods_dict.items():
                    strategies = method_data.get("strategies", {})
                    top_1_data = strategies.get("top_1", {})
                    predicted_list = top_1_data.get("predicted", [])
                    top1_sentence = predicted_list[0] if len(predicted_list) > 0 else ""
                    
                    merged_entries[q_id]["methods"][method_name] = {
                        "top1_sentence": top1_sentence
                    }
                    
    print(f"[+] Successfully merged data for {len(merged_entries)} unique queries.")
    return list(merged_entries.values())

# ==========================================
# 3. DATA PREPARATION & BALANCING FUNCTION (UPDATED)
# ==========================================
def prepare_balanced_arena(data_entries, method_list, scraped_dir):
    pair_comparisons = defaultdict(list)
    invalid_fallbacks = ["none", "n/a", "null", "empty"]
    context_not_found_str = "Surrounding context not found in scraped documents."
    
    print(f"[-] Loading scraped websites for context extraction from: {scraped_dir}...")
    scraped_websites = load_scraped_websites_for_arena(scraped_dir)
    print(f"[-] Loaded {len(scraped_websites)} scraped websites.")

    for entry in data_entries:
        query_id = entry.get("id")
        query_text = entry.get("query", "") 
        target_answer = entry.get("target_answer", "")
        query_urls = entry.get("urls", [])
        methods_data = entry.get("methods", {})
        
        for m1, m2 in combinations(method_list, 2):
            if m1 not in methods_data or m2 not in methods_data:
                continue
                
            sent1 = methods_data[m1].get("top1_sentence", "").strip()
            sent2 = methods_data[m2].get("top1_sentence", "").strip()
            
            if sent1 == sent2: continue
            if not sent1 or not sent2: continue
            if sent1.lower() in invalid_fallbacks or sent2.lower() in invalid_fallbacks: continue
            
            ctx_1 = get_context_for_sentence(sent1, query_urls, scraped_websites)
            ctx_2 = get_context_for_sentence(sent2, query_urls, scraped_websites)
            
            # --- STRICT FILTERING FOR MISSING CONTEXT ---
            if context_not_found_str in ctx_1 or context_not_found_str in ctx_2:
                continue
                
            pair_comparisons[(m1, m2)].append({
                "query_id": query_id,
                "query_text": query_text,
                "target_answer": target_answer,
                "m1_name": m1,
                "m1_sentence": sent1,
                "m1_context": ctx_1,
                "m2_name": m2,
                "m2_sentence": sent2,
                "m2_context": ctx_2
            })
    
    if not pair_comparisons:
        print("[!] Warning: No valid pairs found after strict context filtering.")
        return {}
        
    min_count = min(len(comps) for comps in pair_comparisons.values())
    print(f"[+] Strict Context Filtering Applied.")
    print(f"[+] Minimum pair count found: {min_count}. Balancing all pairs to this number.")
    
    balanced_pairs = {}
    for pair, comps in pair_comparisons.items():
        balanced_pairs[pair] = random.sample(comps, min_count)
        print(f"    -> Pair {pair[0]} vs {pair[1]}: {len(balanced_pairs[pair])} evaluations queued.")
        
    return balanced_pairs

# ==========================================
# 4. VLLM INITIALIZATION
# ==========================================
def initialize_judge_model(model_id="meta-llama/Meta-Llama-3-70B-Instruct", tensor_parallel_size=1):
    print(f"[+] Loading LLM Judge ({model_id}) via vLLM...")
    llm = LLM(
        model=model_id,
        tensor_parallel_size=tensor_parallel_size,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=24576
    )
    
    sampling_params = SamplingParams(
        temperature=0.0, 
        max_tokens=20,   
        stop=["}"]       
    )
    return llm, sampling_params

# ==========================================
# 5. EXECUTION AND RANDOMIZATION LOOP (WITH DEBUG)
# ==========================================
def run_arena_evaluations(balanced_pairs, llm, sampling_params):
    prompts = []
    metadata = []
    results = []
    
    print("[+] Preparing evaluation prompts...")
    for (m1, m2), comparisons in balanced_pairs.items():
        for comp in comparisons:
            coin_toss = random.choice(["heads", "tails"])
            
            if coin_toss == "heads":
                candidate_a = comp["m1_sentence"]
                context_a = comp["m1_context"]
                candidate_b = comp["m2_sentence"]
                context_b = comp["m2_context"]
                mapping = {"A": comp["m1_name"], "B": comp["m2_name"]}
            else:
                candidate_a = comp["m2_sentence"]
                context_a = comp["m2_context"]
                candidate_b = comp["m1_sentence"]
                context_b = comp["m1_context"]
                mapping = {"A": comp["m2_name"], "B": comp["m1_name"]}
            
            final_prompt = JUDGE_PROMPT_TEMPLATE.format(
                query=comp["query_text"],
                target_answer=comp["target_answer"],
                candidate_a=candidate_a,
                context_a=context_a,
                candidate_b=candidate_b,
                context_b=context_b
            )
            
            prompts.append(final_prompt)
            metadata.append({
                "query_id": comp["query_id"],
                "m1_name": comp["m1_name"],
                "m2_name": comp["m2_name"],
                "mapping": mapping
            })
            
            
    print(f"[+] Starting batch inference for {len(prompts)} evaluations...")
    outputs = llm.generate(prompts, sampling_params)
    
    print("[+] Parsing judge responses...")
    for i, (output, meta) in enumerate(zip(outputs, metadata)):
        generated_text = output.outputs[0].text.strip()
        
        if not generated_text.endswith("}"):
            generated_text += "}"
            
        try:
            json_match = re.search(r'\{.*?\}', generated_text, re.DOTALL)
            if json_match:
                llm_json = json.loads(json_match.group(0))
                winner_key = llm_json.get("winner", "Tie").strip()
            else:
                winner_key = "Tie"
        except Exception:
            winner_key = "Tie"
            
        if winner_key not in ["A", "B"]:
            winner_key = "Tie"
            
        if winner_key in ["A", "B"]:
            actual_winner = meta["mapping"][winner_key]
        else:
            actual_winner = "Tie"
            
        # --- DETAILED DEBUG PRINT ---
        print(f"\n{'='*80}")
        print(f"[DEBUG] EXAMPLE {i+1}")
        print(f"{'='*80}")
        print(f"QUERY ID       : {meta['query_id']}")
        print(f"METHOD 1       : {meta['m1_name']}")
        print(f"METHOD 2       : {meta['m2_name']}")
        print(f"MAPPING A      : {meta['mapping']['A']}")
        print(f"MAPPING B      : {meta['mapping']['B']}")
        print(f"\n--- FULL PROMPT SENT TO LLM ---\n{prompts[i]}")
        print(f"\n--- RAW LLM OUTPUT ---\n{generated_text}")
        print(f"\n--- PARSED RESULT ---\nWINNER KEY     : {winner_key}\nACTUAL WINNER  : {actual_winner}")
        print(f"{'='*80}\n")
        # ----------------------------

        results.append({
            "query_id": meta["query_id"],
            "method_1": meta["m1_name"],
            "method_2": meta["m2_name"],
            "winner": actual_winner
        })
        
    print("[+] Arena evaluations completed successfully!")
    return results

# ==========================================
# 6. SAVE RESULTS FUNCTION (UPDATED FOR GLOBAL STATS)
# ==========================================
def save_arena_results(final_results, output_base_path):
    # 6.1 Save raw details
    json_path = f"{output_base_path}_details.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=4)
    print(f"[+] Detailed logs saved to: {json_path}")

    df = pd.DataFrame(final_results)
    
    # 6.2 Calculate and save pairwise summary
    summary_data = []
    pairs = df.groupby(['method_1', 'method_2'])
    
    for (m1, m2), group in pairs:
        total = len(group)
        m1_wins = len(group[group['winner'] == m1])
        m2_wins = len(group[group['winner'] == m2])
        ties = len(group[group['winner'] == 'Tie'])
        
        summary_data.append({
            "Pair": f"{m1} vs {m2}",
            "Total_Matches": total,
            f"{m1}_Win_Rate": f"{(m1_wins/total)*100:.2f}%",
            f"{m2}_Win_Rate": f"{(m2_wins/total)*100:.2f}%",
            "Tie_Rate": f"{(ties/total)*100:.2f}%"
        })

    csv_pairwise_path = f"{output_base_path}_pairwise_summary.csv"
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(csv_pairwise_path, index=False)
    print(f"[+] Pairwise summary saved to: {csv_pairwise_path}")

    # 6.3 Calculate and save global leaderboard
    global_stats = defaultdict(lambda: {"total_matches": 0, "wins": 0, "losses": 0, "ties": 0})
    
    for res in final_results:
        m1 = res["method_1"]
        m2 = res["method_2"]
        winner = res["winner"]
        
        global_stats[m1]["total_matches"] += 1
        global_stats[m2]["total_matches"] += 1
        
        if winner == m1:
            global_stats[m1]["wins"] += 1
            global_stats[m2]["losses"] += 1
        elif winner == m2:
            global_stats[m2]["wins"] += 1
            global_stats[m1]["losses"] += 1
        else:
            global_stats[m1]["ties"] += 1
            global_stats[m2]["ties"] += 1
            
    leaderboard_data = []
    for method, stats in global_stats.items():
        total = stats["total_matches"]
        win_rate = (stats["wins"] / total) * 100 if total > 0 else 0.0
        
        leaderboard_data.append({
            "Method": method,
            "Total_Matches": total,
            "Wins": stats["wins"],
            "Losses": stats["losses"],
            "Ties": stats["ties"],
            "Overall_Win_Rate": f"{win_rate:.2f}%"
        })
        
    # Sort leaderboard by win rate (descending)
    leaderboard_data.sort(key=lambda x: float(x["Overall_Win_Rate"].strip('%')), reverse=True)
    
    csv_global_path = f"{output_base_path}_global_leaderboard.csv"
    leaderboard_df = pd.DataFrame(leaderboard_data)
    leaderboard_df.to_csv(csv_global_path, index=False)
    print(f"[+] Global leaderboard saved to: {csv_global_path}")

# ==========================================
# MAIN EXECUTION 
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge reports and run LLM Arena")
    parser.add_argument("--dataset_file", type=str, required=True, help="Path to original .jsonl dataset file")
    parser.add_argument("--report_files", type=str, nargs='+', required=True, help="Paths to one or more report .json files")
    parser.add_argument("--scraped_dir", type=str, required=True, help="Path to the directory containing scraped HTML/text files")
    parser.add_argument("--methods", type=str, nargs='+', required=True, help="List of methods to compare")
    parser.add_argument("--output_prefix", type=str, default="./arena_output", help="Prefix for output files")
    parser.add_argument("--judge_model", type=str, default="meta-llama/Meta-Llama-3-70B-Instruct", help="vLLM model path or HF id")
    parser.add_argument("--tensor_parallel", type=int, default=1, help="Number of GPUs for tensor parallelism")

    args = parser.parse_args()

    # 1. Load and merge all data
    arena_entries = load_and_merge_data(args.dataset_file, args.report_files)
    
    # 2. Prepare the balanced pairwise comparisons
    balanced_arena_data = prepare_balanced_arena(arena_entries, args.methods, args.scraped_dir)
    
    # 3. Initialize LLM
    judge_model, judge_params = initialize_judge_model(
        model_id=args.judge_model, 
        tensor_parallel_size=args.tensor_parallel
    )
    
    # 4. Run Evaluations (Limited to 10 for debug)
    final_results = run_arena_evaluations(balanced_arena_data, judge_model, judge_params)
    
    # 5. Save Results
    save_arena_results(final_results, args.output_prefix)