import torch
import numpy as np
import gc
from typing import List, Dict
from pipeline import Attributor

class TokenShapleyAttributor(Attributor):
    """
    TokenShapley: Token Level Context Attribution with Shapley Value.
    Refined for exact alignment with arXiv:2507.05261v2 experimental settings.
    """
    def __init__(self, model, tokenizer, M=10, gamma=1.0):
        self.model = model
        self.tokenizer = tokenizer
        self.M = M  # Number of neighbors to update (Paper Section 4.3)
        self.gamma = gamma # RBF kernel parameter
        self.device = model.device
        
        # ---------------------------------------------------------------------
        # DYNAMIC MODEL TYPE DETECTION
        # ---------------------------------------------------------------------
        self.model_type = getattr(model.config, "model_type", "llama")

    def _get_hidden_states(self, text: str):
        """
        Extracts hidden states from the middle layer as specified in 
        Appendix B.
        """
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)
            # Using middle layer for balanced semantic/syntactic info 
            num_layers = len(outputs.hidden_states)
            middle_layer_idx = num_layers // 2
            hidden_states = outputs.hidden_states[middle_layer_idx][0]
        return hidden_states, inputs.input_ids[0]

    def _build_datastore(self, context: str):
        """
        Constructs the (key, value) datastore (Paper Section 4.1).
        """
        hidden_states, input_ids = self._get_hidden_states(context)
        # Key is hidden representation of prefix, Value is the token itself
        keys = hidden_states[:-1] 
        values = input_ids[1:]    
        return keys, values

    def _compute_exact_1nn_weights(self, N: int, M: int) -> np.ndarray:
        """
        Calculates exact Shapley weights for K=1. 
        For a sorted list of neighbors, the weight of the j-th neighbor 
        is (1/N) * sum_{i=j}^N (1/i).
        """
        alphas = np.zeros(M + 1)
        suffix_sum = 0.0
        # Contribution decreases as rank increases
        for i in range(N, 0, -1):
            suffix_sum += 1.0 / i
            if i <= M:
                alphas[i] = suffix_sum / N
        return alphas

    def get_sentence_scores(self, query: str, answer: str, context_documents: List[str]) -> Dict[str, float]:
        """
        Main entry point for Token -> Sentence attribution.
        """
        if not context_documents or not answer.strip():
            return {}

        sentence_scores = {}

        try:
            context_text = " ".join(context_documents)
            keys, values = self._build_datastore(context_text)
            N = len(keys)
            M_actual = min(self.M, N)

            if "qwen" in self.model_type:
                full_prompt = (
                    f"<|im_start|>user\nContext:\n{context_text}\n\n"
                    f"Question: {query}<|im_end|>\n"
                    f"<|im_start|>assistant\n{answer}"
                )
            elif "gemma" in self.model_type:
                full_prompt = (
                    f"<start_of_turn>user\nContext:\n{context_text}\n\n"
                    f"Question: {query}<end_of_turn>\n"
                    f"<start_of_turn>model\n{answer}"
                )
            elif "mistral" in self.model_type:
                full_prompt = (
                    f"<s>[INST] Context:\n{context_text}\n\n"
                    f"Question: {query} [/INST]{answer}"
                )
            elif "phi" in self.model_type.lower():
                full_prompt = (
                    f"<|user|>\nContext:\n{context_text}\n\n"
                    f"Question: {query}<|end|>\n"
                    f"<|assistant|>\n{answer}"
                )
            else: # Default to Llama
                full_prompt = (
                    f"<|start_header_id|>user<|end_header_id|>\n\nContext:\n{context_text}\n\n"
                    f"Question: {query}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n{answer}"
                )
            
            print(f"[*] PROMPT CHECK -> Model: '{self.model_type}' | Prefix: {repr(full_prompt[:100])}...")
            resp_h, resp_ids = self._get_hidden_states(full_prompt)
            
            # Isolate the response tokens only
            answer_ids = self.tokenizer(answer, add_special_tokens=False).input_ids
            num_ans = len(answer_ids)
            
            # Response keys (prefixes) and values (target tokens)
            response_keys = resp_h[-(num_ans + 1):-1]
            response_values = torch.tensor(answer_ids).to(self.device)

            token_scores = np.zeros(N)
            alphas = self._compute_exact_1nn_weights(N, M_actual)

            for t in range(num_ans):
                h_hat = response_keys[t].unsqueeze(0)
                y_hat = response_values[t].item()

                # L2 Distance for RBF Kernel
                dists = torch.norm(keys - h_hat, dim=1)
                _, top_indices = torch.topk(dists, M_actual, largest=False)

                # Utility check for K=1: v(S) = I[y_1 == y_hat]
                y_prev_match = 0
                for rank in range(1, M_actual + 1):
                    idx = top_indices[rank - 1].item()
                    y_i = values[idx].item()
                    
                    y_curr_match = 1 if y_i == y_hat else 0
                    marginal_contribution = y_curr_match - y_prev_match
                    
                    # Apply weight based on neighbor rank
                    token_scores[idx] += alphas[rank] * marginal_contribution
                    y_prev_match = y_curr_match

            # Accumulate scores per sentence (Paper Section 4.4)
            curr = 0
            for doc in context_documents:
                doc_len = len(self.tokenizer(doc, add_special_tokens=False).input_ids)
                # Summing individual token Shapley values
                score = np.sum(token_scores[curr : curr + doc_len])
                sentence_scores[doc] = float(score)
                curr += doc_len

        except Exception as e:
            print(f"[!] TokenShapley Attribution Failed: {e}")
            sentence_scores = {}
        finally:
            gc.collect()
            torch.cuda.empty_cache()

        return sentence_scores