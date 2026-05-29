import os
import json
import gc
import numpy as np
import torch
from typing import List, Dict

from pipeline import Attributor

import mirage_github.mirage as mirage
import mirage_github.utils as utils

import inseq
from inseq.commands.attribute_context.attribute_context import AttributeContextArgs, attribute_context_with_model

class MirageGitHubAttributor(Attributor):
    def __init__(self, model, tokenizer, cti_threshold=1.0, cci_threshold=-5, tmp_dir=""):
        self.model = model
        self.tokenizer = tokenizer
        self.cti_threshold = cti_threshold
        self.cci_threshold = cci_threshold
        self.tmp_dir = tmp_dir
        
        # ---------------------------------------------------------------------
        # DYNAMIC MODEL TYPE DETECTION
        # ---------------------------------------------------------------------
        self.model_type = getattr(model.config, "model_type", "llama")
        
        if not os.path.exists(self.tmp_dir):
            os.makedirs(self.tmp_dir)

        def get_single_id(token_id):
            return token_id[0] if isinstance(token_id, list) else token_id

        if hasattr(self.model.config, "eos_token_id") and self.model.config.eos_token_id is not None:
            self.model.config.eos_token_id = get_single_id(self.model.config.eos_token_id)
        if hasattr(self.model.config, "pad_token_id") and self.model.config.pad_token_id is not None:
            self.model.config.pad_token_id = get_single_id(self.model.config.pad_token_id)
        else:
            self.model.config.pad_token_id = self.model.config.eos_token_id

        if hasattr(self.model, "generation_config"):
            if hasattr(self.model.generation_config, "eos_token_id") and self.model.generation_config.eos_token_id is not None:
                self.model.generation_config.eos_token_id = get_single_id(self.model.generation_config.eos_token_id)
            if hasattr(self.model.generation_config, "pad_token_id") and self.model.generation_config.pad_token_id is not None:
                self.model.generation_config.pad_token_id = get_single_id(self.model.generation_config.pad_token_id)
            else:
                self.model.generation_config.pad_token_id = self.model.generation_config.eos_token_id
            
        print("\n[-] Loading INSEQ model for MIRAGE GitHub Wrapper (Lossless Full-Context Mode)...")
        self.mirage_model = inseq.load_model(
            self.model,
            "saliency",
            tokenizer_kwargs={"use_fast": True} 
        )

    def get_sentence_scores(self, query: str, answer: str, documents: List[str]) -> Dict[str, float]:
        all_sentences = documents 
        
        safe_answer = " ".join(answer.split())
        if not all_sentences or len(safe_answer) < 5:
            return {}

        gc.collect()
        torch.cuda.empty_cache()

        separator = " ^ " 
        input_context_text = separator.join(all_sentences)
        
        # ---------------------------------------------------------------------
        # DYNAMIC PROMPT TEMPLATE SELECTION FOR MIRAGE
        # ---------------------------------------------------------------------
        special_tokens = []
        if "qwen" in self.model_type.lower():
            input_template = "<|im_start|>user\nContext:\n{context}\n\nQuestion: {current}<|im_end|>\n<|im_start|>assistant\n"
            contextless_input_current_text = "<|im_start|>user\nQuestion: {current}<|im_end|>\n<|im_start|>assistant\n"
            special_tokens = ["<|im_start|>", "<|im_end|>"]
        elif self.model_type == "gemma2":
            input_template = "<start_of_turn>user\nContext:\n{context}\n\nQuestion: {current}<end_of_turn>\n<start_of_turn>model\n"
            contextless_input_current_text = "<start_of_turn>user\nQuestion: {current}<end_of_turn>\n<start_of_turn>model\n"
        elif "mistral" in self.model_type:
            input_template = "<s>[INST] Context:\n{context}\n\nQuestion: {current} [/INST]"
            contextless_input_current_text = "<s>[INST] Question: {current} [/INST]"
            special_tokens = ["<s>", "[INST]", "[/INST]"]
        elif "phi" in self.model_type.lower():
            input_template = "<|user|>\nContext:\n{context}\n\nQuestion: {current}<|end|>\n<|assistant|>\n"
            contextless_input_current_text = "<|user|>\nQuestion: {current}<|end|>\n<|assistant|>\n"
            special_tokens = ["<|user|>", "<|end|>", "<|assistant|>"]
        else: # Default to Llama
            input_template = "<|start_header_id|>user<|end_header_id|>\n\nContext:\n{context}\n\nQuestion: {current}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            contextless_input_current_text = "<|start_header_id|>user<|end_header_id|>\n\nQuestion: {current}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            special_tokens = ["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"]

        save_path = os.path.join(self.tmp_dir, "temp_mirage_github_internal.json")

        model_name = getattr(self.model.config, "_name_or_path", "local_model")

        lm_rag_prompting_example = AttributeContextArgs(
            model_name_or_path=model_name,
            input_context_text=input_context_text,
            input_current_text=query,
            output_template="{current}",
            input_template=input_template,
            contextless_input_current_text=contextless_input_current_text,
            show_intermediate_outputs=False,
            attributed_fn="kl_divergence", 
            context_sensitivity_std_threshold=0,
            output_current_text=safe_answer,
            attribution_method="saliency",
            attribution_kwargs={}, 
            save_path=save_path,
            tokenizer_kwargs={"use_fast": True},
            generation_kwargs={
                "max_new_tokens": 1024,
                "eos_token_id": getattr(self.model.config, "eos_token_id", None),
                "pad_token_id": getattr(self.model.config, "pad_token_id", None)
            },
            decoder_input_output_separator="",
            special_tokens_to_keep=special_tokens,
            show_viz=False,
        )

        sentence_score_map = {sent: 0.0 for sent in all_sentences}

        try:
            attribute_context_with_model(lm_rag_prompting_example, self.mirage_model)
            
            with open(save_path, 'r') as r:
                res_mirage = json.load(r)
                
            if self.cti_threshold >= 0:
                cti_thresh_val = np.mean(res_mirage["cti_scores"]) + self.cti_threshold * np.std(res_mirage["cti_scores"])
            else:
                cti_thresh_val = 0

            doc_seps = np.array(['^' in tok for tok in res_mirage["input_context_tokens"]])
            
            start_pos = 0
            end_pos = len(res_mirage.get("output_current_tokens", self.tokenizer.tokenize(safe_answer)))
            
            if start_pos < end_pos:
                res_mirage["cci_scores"] = sorted(
                    res_mirage["cci_scores"], 
                    key=lambda x: x["cti_score"], 
                    reverse=True
                )
                
                cite_result_mirage = mirage.mirage_cite(
                    res_mirage=res_mirage, 
                    cti_threshold=cti_thresh_val, 
                    start_pos_sent=start_pos, 
                    end_pos_sent=end_pos, 
                    topk_CCI=self.cci_threshold, 
                    doc_seps=doc_seps
                )
                
                for idx, score in enumerate(cite_result_mirage):
                    if idx < len(all_sentences):
                        sentence_score_map[all_sentences[idx]] = score

        except Exception as e:
            print(f"[!] GitHub MIRAGE Execution Failed: {e}")
            error_str = str(e).lower()
            error_type = str(type(e)).lower()
            
            if "out of memory" in error_str or "outofmemory" in error_type:
                print("[-] OOM detected. Clearing scores.")
            sentence_score_map = {} 

        finally:
            if os.path.exists(save_path):
                os.remove(save_path)
            gc.collect()
            torch.cuda.empty_cache()

        return sentence_score_map