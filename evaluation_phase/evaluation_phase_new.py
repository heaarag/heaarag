import json
import torch
import torch.nn as nn
import numpy as np
import gc
import os
import glob
from abc import ABC, abstractmethod
from typing import List, Dict, Tuple
from tqdm import tqdm
from sklearn.cluster import KMeans
from sklearn.metrics import average_precision_score, roc_auc_score
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import argparse
import re

# ==========================================
# 0. TEXT NORMALIZATION & UTILS
# ==========================================
def normalize_text(text: str) -> str:
    """
    Normalizes unicode punctuation to standard ASCII and cleans whitespace.
    Does NOT split sentences.
    """
    if not isinstance(text, str):
        return str(text)
    
    text = text.replace('\u2019', "'").replace('\u2018', "'")
    text = text.replace('\u201c', '"').replace('\u201d', '"')
    text = text.replace('`', "'").replace('´', "'")
    text = " ".join(text.split())
    
    return text.strip()

def clear_vram(*objects):
    """
    Deletes objects and violently clears PyTorch CUDA cache to free VRAM.
    """
    for obj in objects:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# ==========================================
# 1. SELECTION STRATEGIES
# ==========================================
class SelectionStrategy(ABC):
    @abstractmethod
    def select(self, sentence_scores: Dict[str, float]) -> List[str]:
        pass

class KMeansSelector(SelectionStrategy):
    def select(self, sentence_scores: Dict[str, float]) -> List[str]:
        if not sentence_scores: return []
        sentences = list(sentence_scores.keys())
        vals = np.array(list(sentence_scores.values())).reshape(-1, 1)
        if len(vals) < 2: return [sentences[0]]
        kmeans = KMeans(n_clusters=2, random_state=42, n_init=10).fit(vals)
        high_cluster = np.argmax(kmeans.cluster_centers_)
        return [sentences[i] for i, label in enumerate(kmeans.labels_) if label == high_cluster]

class TopKSelector(SelectionStrategy):
    def __init__(self, k: int):
        self.k = k
    def select(self, sentence_scores: Dict[str, float]) -> List[str]:
        sorted_sentences = [s[0] for s in sorted(sentence_scores.items(), key=lambda x: x[1], reverse=True)]
        return sorted_sentences[:self.k]

# ==========================================
# 2. EVALUATORS (SPLIT FOR VRAM MANAGEMENT)
# ==========================================
class StaticMetricsEvaluator:
    """Handles metrics that do not require neural models."""
    @staticmethod
    def calculate_metrics(gold: List[str], pred: List[str]) -> Tuple[float, float, float]:
        if not pred and not gold: return 1.0, 1.0, 1.0
        if not pred or not gold: return 0.0, 0.0, 0.0
        
        matched_gold_indices = set()
        matched_pred_indices = set()
        
        for p_idx, p in enumerate(pred):
            for g_idx, g in enumerate(gold):
                if p in g or g in p:
                    matched_pred_indices.add(p_idx)
                    matched_gold_indices.add(g_idx)
                    
        prec = len(matched_pred_indices) / len(pred)
        rec = len(matched_gold_indices) / len(gold)
        f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        return float(prec), float(rec), float(f1)

    @staticmethod
    def calculate_ranking_metrics(gold_sentences: List[str], sentence_scores: Dict[str, float]) -> Tuple[float, float, float]:
        if not sentence_scores or not gold_sentences:
            return 0.0, 0.0, 0.0
            
        all_sentences = list(sentence_scores.keys())
        scores = list(sentence_scores.values())
        y_true = [1 if any(s in g or g in s for g in gold_sentences) else 0 for s in all_sentences]
        y_scores = scores

        if len(set(y_true)) < 2: return 0.0, 0.0, 0.0

        try:
            auprc = average_precision_score(y_true, y_scores)
            auroc = roc_auc_score(y_true, y_scores)
            
            sorted_indices = np.argsort(y_scores)[::-1]
            sorted_y_true = np.array(y_true)[sorted_indices]
            
            dcg = sum([rel / np.log2(i + 2) for i, rel in enumerate(sorted_y_true) if rel > 0])
            idcg = sum([rel / np.log2(i + 2) for i, rel in enumerate(sorted(y_true, reverse=True)) if rel > 0])
            ndcg = dcg / idcg if idcg > 0 else 0.0

            return float(auprc), float(auroc), float(ndcg)
        except ValueError:
            return 0.0, 0.0, 0.0

class NLIEvaluator:
    def __init__(self, model_id="google/t5_xxl_true_nli_mixture", cache_dir="./cache"):
        print(f"\n[+] Loading NLI Model: {model_id} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir, local_files_only=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="auto", 
            cache_dir=cache_dir, local_files_only=True
        )
        self.model.eval()
        self.token_1_id = self.tokenizer.encode("1", add_special_tokens=False)[0]
        self.token_0_id = self.tokenizer.encode("0", add_special_tokens=False)[0]

    def run(self, premise: str, hypothesis: str) -> float:
        if not premise.strip() or not hypothesis.strip(): return 0.0
        input_text = f"premise: {premise} hypothesis: {hypothesis}"
        
        inputs = self.tokenizer(input_text, return_tensors="pt", truncation=True, max_length=1024).to(self.model.device)
        decoder_input_ids = torch.tensor([[self.model.config.decoder_start_token_id]]).to(self.model.device)

        with torch.no_grad():
            outputs = self.model(input_ids=inputs.input_ids, attention_mask=inputs.attention_mask, decoder_input_ids=decoder_input_ids)
            first_token_logits = outputs.logits[0, 0, :]
            probs = torch.softmax(torch.tensor([first_token_logits[self.token_0_id], first_token_logits[self.token_1_id]], dtype=torch.float32), dim=0)
        return float(probs[1].item())

class BARTScoreEvaluator:
    def __init__(self, model_id="facebook/bart-large-cnn", cache_dir="./cache"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"\n[+] Loading BARTScore Model: {model_id} on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir, local_files_only=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, cache_dir=cache_dir, local_files_only=True
        ).to(self.device)
        self.model.eval()
        self.loss_fct = nn.CrossEntropyLoss(reduction='none', ignore_index=self.model.config.pad_token_id)

    def run(self, source_evidence: str, target_result: str) -> float:
        if not source_evidence.strip() or not target_result.strip(): return 0.0

        encoded_src = self.tokenizer(source_evidence, max_length=1024, truncation=True, return_tensors='pt').to(self.device)
        encoded_tgt = self.tokenizer(target_result, max_length=1024, truncation=True, return_tensors='pt').to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids=encoded_src.input_ids, attention_mask=encoded_src.attention_mask, labels=encoded_tgt.input_ids)
            logits = outputs.logits
            labels = encoded_tgt.input_ids
            
            loss = self.loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
            loss = loss.view(labels.size())
            
            valid_tokens_mask = (labels != self.model.config.pad_token_id)
            log_likelihood = -loss.sum(dim=1) / valid_tokens_mask.sum(dim=1)
            
        return float(log_likelihood.item())

class LogDropEvaluator:
    def __init__(self, model_id="facebook/bart-large-cnn", cache_dir="./cache"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"\n[+] Loading LogDrop Model: {model_id} on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir, local_files_only=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, cache_dir=cache_dir, local_files_only=True
        ).to(self.device)
        self.model.eval()
        self.loss_fct = nn.CrossEntropyLoss(reduction='none', ignore_index=self.model.config.pad_token_id)

    def run(self, premise: str, hypothesis: str) -> float:
        if not premise.strip() or not hypothesis.strip(): return 0.0

        encoded_src_with = self.tokenizer(premise, max_length=1024, truncation=True, return_tensors='pt').to(self.device)
        encoded_tgt = self.tokenizer(hypothesis, max_length=1024, truncation=True, return_tensors='pt').to(self.device)

        encoded_src_without = self.tokenizer("", max_length=1024, truncation=True, return_tensors='pt').to(self.device)

        with torch.no_grad():
            outputs_with = self.model(input_ids=encoded_src_with.input_ids, attention_mask=encoded_src_with.attention_mask, labels=encoded_tgt.input_ids)
            loss_with = self.loss_fct(outputs_with.logits.view(-1, outputs_with.logits.size(-1)), encoded_tgt.input_ids.view(-1))
            loss_with = loss_with.view(encoded_tgt.input_ids.size())
            
            valid_mask = (encoded_tgt.input_ids != self.model.config.pad_token_id)
            log_prob_with = -loss_with.sum(dim=1) / valid_mask.sum(dim=1)

            outputs_without = self.model(input_ids=encoded_src_without.input_ids, attention_mask=encoded_src_without.attention_mask, labels=encoded_tgt.input_ids)
            loss_without = self.loss_fct(outputs_without.logits.view(-1, outputs_without.logits.size(-1)), encoded_tgt.input_ids.view(-1))
            loss_without = loss_without.view(encoded_tgt.input_ids.size())
            
            log_prob_without = -loss_without.sum(dim=1) / valid_mask.sum(dim=1)

        log_drop = (log_prob_with - log_prob_without).item()
        
        return float(log_drop)

# ==========================================
# 3. TWO-PASS ORCHESTRATOR
# ==========================================
def run_benchmark_pipeline(results_dir: str, output_file: str, cache_dir: str, has_gold_sentences: bool = True):  
    """
    Args:
        has_gold_sentences (bool): If True, calculates Ranking and Selection metrics (NDCG, F1, etc.).
                                   If False, only evaluates reference-free generative metrics (NLI, BARTScore).
    """
    strategies = {
        "kmeans": KMeansSelector(),
        "top_1": TopKSelector(k=1),
        "top_3": TopKSelector(k=3)
    }

    batch_files = glob.glob(os.path.join(results_dir, "**", "*.json"), recursive=True)
    if not batch_files:
        print(f"[!] No batch files found in {results_dir}")
        return

    # STEP 1: CONSOLIDATE DATA
    print(f"[-] Consolidating {len(batch_files)} batch files into memory...")
    consolidated_data = {}
    method_names = set()
    
    for file_path in batch_files:
        method_name = os.path.basename(os.path.dirname(file_path))
        method_names.add(method_name)
        with open(file_path, 'r', encoding='utf-8') as f:
            for entry in json.load(f):
                entry_id = entry.get("id")
                if not entry_id: continue
                if entry_id not in consolidated_data:
                    consolidated_data[entry_id] = {
                        "response": entry.get("response", ""),
                        "gold_sentences": [normalize_text(g) for g in entry.get("gold_sentences", [])],
                        "methods": {}
                    }
                consolidated_data[entry_id]["methods"][method_name] = {normalize_text(k): v for k, v in entry.get("scores", {}).items()}

    # STEP 2: PRE-COMPUTE STRATEGIES & FIND UNIQUE PAIRS
    print(f"[-] Pre-computing strategies (Gold Sentences Required: {has_gold_sentences})...")
    static_eval = StaticMetricsEvaluator()
    precomputed_structure = []
    unique_evaluation_pairs = set()

    for entry_id, data in tqdm(consolidated_data.items(), desc="Pre-processing Data"):
        gold = data["gold_sentences"]
        clean_resp = re.sub(r'\[\d+(?:,\s*\d+)*\]', '', data["response"]).strip()
        item_results = {"id": entry_id, "methods": {}}

        for m_name, scores in data["methods"].items():
            if not scores: continue
            
            # If gold sentences are required but missing, skip this method for this entry
            if has_gold_sentences and not gold: continue
            
            # Calculate ranking metrics only if gold sentences exist
            if has_gold_sentences:
                auprc, auroc, ndcg = static_eval.calculate_ranking_metrics(gold, scores)
            else:
                auprc, auroc, ndcg = 0.0, 0.0, 0.0
                
            item_results["methods"][m_name] = {
                "raw_ranking_metrics": {"auprc": auprc, "auroc": auroc, "ndcg": ndcg},
                "strategies": {}
            }

            for s_name, strategy in strategies.items():
                pred_evidence = strategy.select(scores)
                
                # Calculate selection metrics only if gold sentences exist
                if has_gold_sentences:
                    prec, rec, f1 = static_eval.calculate_metrics(gold, pred_evidence)
                else:
                    prec, rec, f1 = 0.0, 0.0, 0.0
                
                premise_text = " ".join(pred_evidence)
                unique_evaluation_pairs.add((premise_text, clean_resp))
                
                item_results["methods"][m_name]["strategies"][s_name] = {
                    "predicted": pred_evidence,
                    "premise_text": premise_text,
                    "clean_response": clean_resp,
                    "metrics": {"prec": prec, "rec": rec, "f1": f1}
                }
        precomputed_structure.append(item_results)

    print(f"[-] Total unique (Premise, Hypothesis) pairs to evaluate: {len(unique_evaluation_pairs)}")

    # STEP 3: PASS 1 - NLI (T5)
    nli_cache = {}
    nli_model = NLIEvaluator(cache_dir=cache_dir)
    for premise, response in tqdm(unique_evaluation_pairs, desc="Pass 1/2: NLI (T5)"):
        nli_cache[(premise, response)] = nli_model.run(premise, response)
    clear_vram(nli_model)

    # STEP 4: PASS 2 - BARTScore
    bart_cache = {}
    bart_model = BARTScoreEvaluator(cache_dir=cache_dir)
    for premise, response in tqdm(unique_evaluation_pairs, desc="Pass 2/2: BARTScore"):
        bart_cache[(premise, response)] = bart_model.run(premise, response)
    clear_vram(bart_model)

    logdrop_cache = {}
    logdrop_model = LogDropEvaluator(model_id="google/flan-t5-large", cache_dir=cache_dir)
    for premise, response in tqdm(unique_evaluation_pairs, desc="Pass 3/3: LogDrop"):
        logdrop_cache[(premise, response)] = logdrop_model.run(premise, response)
    clear_vram(logdrop_model)
    # STEP 5: ASSEMBLE FINAL RESULTS & AGGREGATE
    print("\n[-] Assembling final metrics...")
    summary_stats = {m: {s: {"prec": 0, "rec": 0, "f1": 0, "nli": 0, "bartscore": 0, "logdrop": 0} for s in strategies.keys()} for m in method_names}
    ranking_stats = {m: {"auprc": 0, "auroc": 0, "ndcg": 0} for m in method_names}
    total_samples = {m: 0 for m in method_names}
    final_results = []

    for item in precomputed_structure:
        clean_item = {"id": item["id"], "methods": {}}
        
        for m_name, m_data in item["methods"].items():
            total_samples[m_name] += 1
            raw_rank = m_data["raw_ranking_metrics"]
            
            if has_gold_sentences:
                ranking_stats[m_name]["auprc"] += raw_rank["auprc"]
                ranking_stats[m_name]["auroc"] += raw_rank["auroc"]
                ranking_stats[m_name]["ndcg"] += raw_rank["ndcg"]
            
            clean_item["methods"][m_name] = {"raw_ranking_metrics": raw_rank, "strategies": {}}

            for s_name, s_data in m_data["strategies"].items():
                pair_key = (s_data["premise_text"], s_data["clean_response"])
                
                n_score = nli_cache.get(pair_key, 0.0)
                b_score = bart_cache.get(pair_key, 0.0)
                l_score = logdrop_cache.get(pair_key, 0.0) 

                clean_item["methods"][m_name]["strategies"][s_name] = {
                    "predicted": s_data["predicted"],
                    "metrics": {
                        "prec": s_data["metrics"]["prec"],
                        "rec": s_data["metrics"]["rec"],
                        "f1": s_data["metrics"]["f1"],
                        "nli": n_score,
                        "bartscore": b_score,
                        "logdrop": l_score
                    }
                }
                
                if has_gold_sentences:
                    summary_stats[m_name][s_name]["prec"] += s_data["metrics"]["prec"]
                    summary_stats[m_name][s_name]["rec"] += s_data["metrics"]["rec"]
                    summary_stats[m_name][s_name]["f1"] += s_data["metrics"]["f1"]
                    
                summary_stats[m_name][s_name]["nli"] += n_score
                summary_stats[m_name][s_name]["bartscore"] += b_score
                summary_stats[m_name][s_name]["logdrop"] += l_score
                
        final_results.append(clean_item)

    summary_report = {}
    ranking_report = {}
    for m_name in method_names:
        t = total_samples[m_name]
        if t == 0: continue
        
        summary_report[m_name] = {}
        for s_name, vals in summary_stats[m_name].items():
            summary_report[m_name][s_name] = {
                "nli": vals["nli"] / t,
                "bartscore": vals["bartscore"] / t,
                "logdrop": vals["logdrop"] / t
            }
            if has_gold_sentences:
                summary_report[m_name][s_name].update({
                    "prec": vals["prec"] / t,
                    "rec": vals["rec"] / t,
                    "f1": vals["f1"] / t
                })
                
        if has_gold_sentences:
            ranking_report[m_name] = {k: v / t for k, v in ranking_stats[m_name].items()}
        else:
            ranking_report[m_name] = {"auprc": 0.0, "auroc": 0.0, "ndcg": 0.0}
            
        ranking_report[m_name]["total_samples_evaluated"] = t

    report = {"summary": summary_report, "ranking_summary": ranking_report, "details": final_results}
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=4)
    
    print(f"[-] Pipeline successfully finished. Report saved to: {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Attribution Strategies")
    
    parser.add_argument("--results_dir", type=str, required=True, 
                        help="Directory containing the batch attribution results (JSON files).")
    parser.add_argument("--output_file", type=str, required=True, 
                        help="Path to save the final comparative JSON report.")
    parser.add_argument("--cache_dir", type=str, default="", 
                        help="HuggingFace model cache directory.")
    parser.add_argument("--no_gold_sentences", action="store_true", 
                        help="Include this flag if gold sentences are missing (disables ranking/precision/recall metrics).")

    args = parser.parse_args()

    has_gold = not args.no_gold_sentences

    run_benchmark_pipeline(
        results_dir=args.results_dir,
        output_file=args.output_file,
        cache_dir=args.cache_dir,
        has_gold_sentences=has_gold
    )