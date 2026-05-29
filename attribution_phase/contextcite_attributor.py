import torch
import numpy as np
import traceback
import gc
from typing import List, Dict
from pipeline import Attributor
from context_cite import ContextCiter

# --- contextcite_attributor.py ---

class ContextCiteAttributor(Attributor):
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.max_tokens = 128000

        # --- GEMMA 3 SPECIFIC PATCH: Missing PyTorch Autocast Function ---
        model_type = getattr(model.config, "model_type", "").lower()
        if model_type == "gemma3" and not hasattr(torch, "get_autocast_dtype"):
            torch.get_autocast_dtype = lambda device_type: torch.bfloat16
        # -----------------------------------------------------------------

    def get_sentence_scores(self, query: str, answer: str, documents: List[str]) -> Dict[str, float]:
        sentence_score_map = {}
        full_context_str = "\n\n".join([doc.strip() for doc in documents])
        
        # Token limit check for Llama 3.1
        tokens = self.tokenizer.encode(full_context_str, add_special_tokens=False)
        if len(tokens) > self.max_tokens:
            full_context_str = self.tokenizer.decode(tokens[:self.max_tokens])

        try:
            # We pass the answer to the 'provided_response' argument we created
            cc = ContextCiter(
                self.model, 
                self.tokenizer, 
                full_context_str, 
                query, 
                num_ablations=64,
                provided_response=answer # BYPASSES GENERATION
            )
            
            # This call now uses the 'answer' indices directly in the surrogate model
            attribution_scores = cc.get_attributions(as_dataframe=False)
            scores = np.nan_to_num(np.array(attribution_scores), nan=0.0)
            
            for src, score in zip(cc.sources, scores):
                clean_text = " ".join(str(src).split())
                if len(clean_text) > 5:
                    sentence_score_map[clean_text] = max(
                        sentence_score_map.get(clean_text, 0.0), 
                        float(score)
                    )
                    
        except Exception as e:
            print(f"[!] ContextCite Attribution Failed: {e}")
            # --- GEMMA 3 SPECIFIC DEBUGGING ---
            model_type = getattr(self.model.config, "model_type", "").lower()
            if model_type == "gemma3":
                import traceback
                traceback.print_exc() 
                print("[DEBUG] Gemma 3 encountered NaN values inside ContextCite regression.")
            # -----------------------------------
        finally:
            if 'cc' in locals(): del cc
            torch.cuda.empty_cache()
            
        return sentence_score_map