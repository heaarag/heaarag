import nltk
import torch
import gc
from typing import List, Dict, Any
from context_attribution import attributor, tree

class AttriBoTAttributor:
    def __init__(self, model: Any, tokenizer: Any, keep_groups: int = 4):
        self.model = model
        self.tokenizer = tokenizer
        self.keep_groups = keep_groups
        self.attribot = attributor.HierarchicalAttributor(
            model=self.model, 
            tokenizer=self.tokenizer, 
            use_cache=True,
            keep_paragraphs=self.keep_groups
        )

        # ---------------------------------------------------------------------
        # DYNAMIC PROMPT TEMPLATE SELECTION BASED ON MODEL ARCHITECTURE
        # ---------------------------------------------------------------------
        self.model_type = getattr(model.config, "model_type", "llama")

        if "qwen" in self.model_type:
            self.prompt_template = "<|im_start|>user\nContext:\n{context}\n\nQuestion: {question}<|im_end|>\n<|im_start|>assistant\n" 
        elif "gemma" in self.model_type:
            self.prompt_template = "<start_of_turn>user\nContext:\n{context}\n\nQuestion: {question}<end_of_turn>\n<start_of_turn>model\n"
        elif "mistral" in self.model_type:
            self.prompt_template = "<s>[INST] Context:\n{context}\n\nQuestion: {question} [/INST]"
        elif "phi" in self.model_type.lower():
            self.prompt_template = "<|user|>\nContext:\n{context}\n\nQuestion: {question}<|end|>\n<|assistant|>\n"
        else: # Default to Llama
            self.prompt_template = "<|start_header_id|>user<|end_header_id|>\n\nContext:\n{context}\n\nQuestion: {question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        
        print(f"[*] PROMPT CHECK -> Model: '{self.model_type}' | Prefix: {repr(self.prompt_template[:100])}...")
    def _build_context_tree(self, sentences: List[str]) -> tree.Tree:
        num_total_sentences = len(sentences)
        root = tree.Tree()

        # Grouping a few sentences (e.g., 10) together facilitates efficient hierarchical attribution
        chunk_size = 10 

        for i in range(0, num_total_sentences, chunk_size):
            chunk = sentences[i:i + chunk_size]
            paragraph_node = tree.Tree({"separator": "\n\n"})
            for s in chunk:
                sentence_node = tree.Tree({"text": s, "separator": " "})
                paragraph_node.children.append(sentence_node)
            root.children.append(paragraph_node)
                
        return root

    def get_sentence_scores(self, query: str, answer: str, documents: List[str]) -> Dict[str, float]:
        if not documents or not answer.strip():
            return {}
            
        gc.collect()
        torch.cuda.empty_cache()

        all_sentences = []
        for doc in documents:
            raw_sentences = nltk.sent_tokenize(doc)
            all_sentences.extend([s.strip() for s in raw_sentences if len(s.strip()) > 5])
        
        # Deduplicating input to avoid masking LOO importance
        seen = set()
        dedup_sentences = []
        for s in all_sentences:
            if s not in seen:
                seen.add(s)
                dedup_sentences.append(s)

        if not dedup_sentences: return {}

        full_tree = self._build_context_tree(dedup_sentences)
        context_tree_dict = full_tree.to_dict()

        ans_ids = self.tokenizer.encode(answer, add_special_tokens=False)
        response_ids = [ans_ids]

        sentence_score_map = {}

        # --- GEMMA 3 SPECIFIC PATCH: Force 2-tuple output ---
        is_gemma3 = getattr(self.model.config, "model_type", "").lower() == "gemma3"
        orig_forward = self.model.forward
        
        if is_gemma3:
            def _tuple_forward(*args, **kwargs):
                out = orig_forward(*args, **kwargs)
                loss = getattr(out, "loss", None)
                logits = getattr(out, "logits", None)
                if loss is None and isinstance(out, tuple) and len(out) >= 2:
                    return out[:2]
                return (loss, logits)
        # ----------------------------------------------------

        try:
            torch.cuda.empty_cache()
            with torch.inference_mode():
                if is_gemma3:
                    self.model.forward = _tuple_forward 
                    
                # First computes LOO error for each source group, retains the highest scoring groups, 
                # then computes LOO for sentences in the shortened context
                result_tree = self.attribot.run(query, context_tree_dict, self.prompt_template, response_ids)
            
            for paragraph in result_tree.get('children', []):
                for sentence in paragraph.get('children', []):
                    data = sentence.get('data', {})
                    if 'attribution_score' in data:
                        text = data['text'].strip()
                        score = float(data['attribution_score'])
                        sentence_score_map[text] = max(sentence_score_map.get(text, 0.0), score)

        except Exception as e:
            print(f"[!] AttriBoT Error: {e}")
        finally:
            if is_gemma3:
                self.model.forward = orig_forward
            gc.collect()
            torch.cuda.empty_cache()
            
        return sentence_score_map