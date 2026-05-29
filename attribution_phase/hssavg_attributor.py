import torch
import torch.nn.functional as F
import numpy as np
import gc
from typing import List, Dict
from pipeline import Attributor

class HiddenStateAttributor(Attributor):
    def __init__(self, model, tokenizer, layer_idx: int = 16, theta: float = 0.5, max_window_len: int = 80):
        """
        Implements the Hidden State Attribution algorithm matching the paper's specs.
        
        Args:
            model: The loaded LLM (e.g., Llama-3.1).
            tokenizer: The LLM's tokenizer.
            layer_idx: Hidden layer to extract embeddings from (Middle layers recommended).
            theta: Threshold for identifying extractive tokens (Sub-task 1).
            max_window_len: Max length 'L' for sliding window exploration (Sub-task 2).
        """
        self.model = model
        self.tokenizer = tokenizer
        self.layer_idx = layer_idx
        self.theta = theta
        self.max_window_len = max_window_len
        
        self.model.config.output_hidden_states = True
        
        # ---------------------------------------------------------------------
        # DYNAMIC MODEL TYPE DETECTION
        # ---------------------------------------------------------------------
        self.model_type = getattr(model.config, "model_type", "llama")

    def get_sentence_scores(self, query: str, answer: str, documents: List[str], top_k_anchors: int = 15) -> Dict[str, float]:
        if not documents or not answer.strip():
            return {}

        doc_text = " ".join(documents)
        
        if "qwen" in self.model_type:
            doc_prefix = "<|im_start|>user\nDocument:\n"
            middle_str = (
                "\n\nBased on the information contained in the document, answer the question "
                "with details to the best of your abilities. Think step by step and explain "
                "your answer if that will help better understand the answer.\n"
                f"Question: {query}<|im_end|>\n<|im_start|>assistant\n"
            )
        elif "gemma" in self.model_type:
            doc_prefix = "<start_of_turn>user\nDocument:\n"
            middle_str = (
                "\n\nBased on the information contained in the document, answer the question "
                "with details to the best of your abilities. Think step by step and explain "
                "your answer if that will help better understand the answer.\n"
                f"Question: {query}<end_of_turn>\n<start_of_turn>model\n"
            )
        elif "mistral" in self.model_type:
            doc_prefix = "<s>[INST] Document:\n"
            middle_str = (
                "\n\nBased on the information contained in the document, answer the question "
                "with details to the best of your abilities. Think step by step and explain "
                "your answer if that will help better understand the answer.\n"
                f"Question: {query} [/INST]"
            )
        elif "phi" in self.model_type.lower():
            doc_prefix = "<|user|>\nDocument:\n"
            middle_str = (
                "\n\nBased on the information contained in the document, answer the question "
                "with details to the best of your abilities. Think step by step and explain "
                "your answer if that will help better understand the answer.\n"
                f"Question: {query}<|end|>\n<|assistant|>\n"
            )
        else: # Default to Llama
            doc_prefix = "<|start_header_id|>user<|end_header_id|>\n\nDocument:\n"
            middle_str = (
                "\n\nBased on the information contained in the document, answer the question "
                "with details to the best of your abilities. Think step by step and explain "
                "your answer if that will help better understand the answer.\n"
                f"Question: {query}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            )
        
        print(f"[*] PROMPT CHECK -> Model: '{self.model_type}' | Prefix: {repr(doc_prefix)}")
        doc_prefix_ids = self.tokenizer.encode(doc_prefix, add_special_tokens=True)
        
        # Tokenize document sentences to track exact ranges for evidence spans
        doc_token_ids = []
        sentence_ranges = []
        curr_idx = len(doc_prefix_ids)
        for sent in documents:
            s_ids = self.tokenizer.encode(sent + " ", add_special_tokens=False)
            doc_token_ids.extend(s_ids)
            sentence_ranges.append((curr_idx, curr_idx + len(s_ids)))
            curr_idx += len(s_ids)

        middle_ids = self.tokenizer.encode(middle_str, add_special_tokens=False)
        ans_ids = self.tokenizer.encode(answer, add_special_tokens=False)

        input_ids = doc_prefix_ids + doc_token_ids + middle_ids + ans_ids
        input_tensor = torch.tensor([input_ids], device=self.model.device)

        doc_start = len(doc_prefix_ids)
        doc_end = doc_start + len(doc_token_ids)
        ans_start = doc_end + len(middle_ids)
        ans_end = ans_start + len(ans_ids)

        try:
            with torch.inference_mode():
                outputs = self.model(input_tensor, output_hidden_states=True)
                # Cast to float32 to avoid BFloat16 precision issues during similarity calculation
                layer_hidden = outputs.hidden_states[self.layer_idx][0].to(torch.float32)

            H_D = layer_hidden[doc_start:doc_end] 
            H_A = layer_hidden[ans_start:ans_end] 

            if H_D.shape[0] == 0 or H_A.shape[0] == 0:
                return {}

            H_D_norm = F.normalize(H_D, p=2, dim=1)
            H_A_norm = F.normalize(H_A, p=2, dim=1)
            
            # ----------------------------------------------------------------
            # SUB-TASK 1: Identifying extractive output tokens
            # ----------------------------------------------------------------
            sim_matrix = torch.matmul(H_A_norm, H_D_norm.T) 
            max_sims_per_a, _ = torch.max(sim_matrix, dim=1)
            
            # Apply threshold theta to isolate copied tokens
            extractive_mask = max_sims_per_a > self.theta
            self.last_extractive_mask = extractive_mask.cpu().numpy().astype(int)
            
            # Group extractive tokens into contiguous spans
            spans = []
            current_span = []
            for i, is_ext in enumerate(extractive_mask):
                if is_ext:
                    current_span.append(i)
                else:
                    if current_span:
                        spans.append(current_span)
                        current_span = []
            if current_span:
                spans.append(current_span)

            # Fallback if the LLM hallucinated entirely and no tokens pass the threshold
            if not spans:
                spans = [list(range(len(ans_ids)))]

            # ----------------------------------------------------------------
            # SUB-TASK 2: Attributing Extractive Spans via Anchor Tokens
            # ----------------------------------------------------------------
            span_reps = []
            for span_indices in spans:
                h_S = torch.mean(H_A_norm[span_indices], dim=0, keepdim=True) 
                h_S_norm = F.normalize(h_S, p=2, dim=1)
                span_reps.append(h_S_norm)

            sentence_score_map = {sent: 0.0 for sent in documents}

            # Evaluate each identified span against the document
            for h_S_norm in span_reps:
                # 1. Identify Anchor Tokens across the entire document
                sim_to_doc = torch.matmul(h_S_norm, H_D_norm.T).squeeze(0)
                
                # Safely get the top K anchor indices
                k = min(top_k_anchors, sim_to_doc.shape[0])
                _, anchor_indices = torch.topk(sim_to_doc, k) 
                anchor_indices = anchor_indices.tolist()
                
                # 2. Map anchors to their respective sentences (evidence spans 'e')
                for idx, (start_idx, end_idx) in enumerate(sentence_ranges):
                    rel_start = start_idx - doc_start
                    rel_end = end_idx - doc_start
                    
                    if rel_start >= rel_end or rel_start >= H_D.shape[0]:
                        continue
                        
                    rel_end = min(rel_end, H_D.shape[0])
                    
                    # Check which anchor tokens fall into this specific sentence
                    sentence_anchors = [a for a in anchor_indices if rel_start <= a < rel_end]
                    
                    if not sentence_anchors:
                        continue # Skip generating windows if there are no anchors in this sentence
                        
                    sentence_hidden = H_D_norm[rel_start:rel_end]
                    sent_len = sentence_hidden.shape[0]
                    max_score_for_sentence = sentence_score_map[documents[idx]]
                    
                    # 3. Explore sliding windows ONLY around the anchor tokens
                    for anchor in sentence_anchors:
                        rel_anchor = anchor - rel_start # Position of anchor relative to sentence start
                        
                        # Explore windows up to max_window_len that CONTAIN the anchor token
                        for w_len in range(1, min(self.max_window_len + 1, sent_len + 1)): 
                            w_start_min = max(0, rel_anchor - w_len + 1)
                            w_start_max = min(sent_len - w_len, rel_anchor)
                            
                            for w_start in range(w_start_min, w_start_max + 1):
                                w_end = w_start + w_len
                                h_W = torch.mean(sentence_hidden[w_start:w_end], dim=0, keepdim=True) 
                                h_W_norm = F.normalize(h_W, p=2, dim=1)
                                
                                sim = torch.matmul(h_S_norm, h_W_norm.T).item()
                                if sim > max_score_for_sentence:
                                    max_score_for_sentence = sim 
                                    
                    # Update the global score for this sentence (evidence span 'e')
                    if max_score_for_sentence > sentence_score_map[documents[idx]]:
                        sentence_score_map[documents[idx]] = max_score_for_sentence 

            return sentence_score_map

        except Exception as e:
            print(f"[!] Hidden State Attribution Failed: {e}")
            return {}
        finally:
            if 'outputs' in locals(): del outputs
            if 'layer_hidden' in locals(): del layer_hidden
            gc.collect()
            torch.cuda.empty_cache()