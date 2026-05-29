import json
import torch
import os
import time
import argparse

from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ["HF_HUB_CACHE"] = ""

def load_hf_token(file_path=""):
    try:
        with open(file_path, 'r') as f:
            return f.read().strip()
    except FileNotFoundError:
        print(f"[!] Error: {file_path} file not found!")
        return None

token = load_hf_token()

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

from contextcite_attributor import ContextCiteAttributor
from hssavg_attributor import HiddenStateAttributor
from attribot_attributor import AttriBoTAttributor
from attnuniondep_attributor import AttnUnionDepAttributor
from mirage_attributor import MirageGitHubAttributor
from tokenshapley_attributor import TokenShapleyAttributor

import nltk
from nltk.tokenize import sent_tokenize

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# ==========================================
# DYNAMIC ATTENTION MODULE SWAPPER
# ==========================================
class AttentionModuleSwapper:
    def __init__(self, model, layer_idx):
        self.model = model
        self.layer_idx = layer_idx
        self.model_type = getattr(model.config, "model_type", "").lower()

        if self.model_type == "gemma3":
            print(f"[-] Swapper accessing Gemma 3 language_model layers at index {layer_idx}")
            self.flash_attn_module = model.model.language_model.layers[layer_idx].self_attn
        else:
            print(f"[-] Swapper accessing standard model layers at index {layer_idx}")
            self.flash_attn_module = model.model.layers[layer_idx].self_attn

        if self.model_type == "llama":
            from transformers.models.llama.modeling_llama import LlamaSdpaAttention
            self.sdpa_module = LlamaSdpaAttention(config=model.config, layer_idx=layer_idx)
        elif self.model_type == "qwen2":
            from transformers.models.qwen2.modeling_qwen2 import Qwen2SdpaAttention
            self.sdpa_module = Qwen2SdpaAttention(config=model.config, layer_idx=layer_idx)
        elif self.model_type == "phi3":
            # Phi-3 specific SDPA attention
            from transformers.models.phi3.modeling_phi3 import Phi3SdpaAttention
            self.sdpa_module = Phi3SdpaAttention(config=model.config, layer_idx=layer_idx)
        elif self.model_type == "mistral":
            # Mistral specific SDPA attention
            from transformers.models.mistral.modeling_mistral import MistralSdpaAttention
            self.sdpa_module = MistralSdpaAttention(config=model.config, layer_idx=layer_idx)
        elif self.model_type == "gemma3":
            from transformers.models.gemma3.modeling_gemma3 import Gemma3Attention
            import copy
            
            target_config = copy.deepcopy(model.config.text_config)
            target_config._attn_implementation = "eager"
            self.sdpa_module = Gemma3Attention(config=target_config, layer_idx=layer_idx)
            
            # Instance-Level override for the eager module
            orig_eager_forward = getattr(self.sdpa_module.__class__, "forward")
            
            def _forced_eager_forward(self_instance, *args, **kwargs):
                kwargs["output_attentions"] = True
                out = orig_eager_forward(self_instance, *args, **kwargs)
                if isinstance(out, tuple) and len(out) >= 2:
                    return out[:2]
                return out
                
            import types
            self.sdpa_module.forward = types.MethodType(_forced_eager_forward, self.sdpa_module)
        elif "gemma" in self.model_type: 
            from transformers.models.gemma.modeling_gemma import GemmaSdpaAttention
            self.sdpa_module = GemmaSdpaAttention(config=model.config, layer_idx=layer_idx)
        else:
            raise ValueError(f"Unsupported model type for swapping: {self.model_type}")
            
        self._sync_weights()
        self.sdpa_module.to(model.device)

        if self.model_type == "gemma3":
            self.set_to_sdpa()
        
    def _sync_weights(self):
        source = self.flash_attn_module
        target = self.sdpa_module

        if hasattr(source, 'qkv_proj'):
            target.qkv_proj.weight.data = source.qkv_proj.weight.data.clone()
            target.o_proj.weight.data = source.o_proj.weight.data.clone()
            
            for proj_name in ['qkv_proj', 'o_proj']:
                source_proj = getattr(source, proj_name)
                target_proj = getattr(target, proj_name)
                if hasattr(source_proj, 'bias') and source_proj.bias is not None:
                    if target_proj.bias is None:
                        target_proj.bias = torch.nn.Parameter(source_proj.bias.data.clone())
                    else:
                        target_proj.bias.data = source_proj.bias.data.clone()
        
        else:
            target.q_proj.weight.data = source.q_proj.weight.data.clone()
            target.k_proj.weight.data = source.k_proj.weight.data.clone()
            target.v_proj.weight.data = source.v_proj.weight.data.clone()
            target.o_proj.weight.data = source.o_proj.weight.data.clone()
            
            for proj in ['q_proj', 'k_proj', 'v_proj', 'o_proj']:
                source_proj = getattr(source, proj)
                target_proj = getattr(target, proj)
                if hasattr(source_proj, 'bias') and source_proj.bias is not None:
                    if target_proj.bias is None:
                        target_proj.bias = torch.nn.Parameter(source_proj.bias.data.clone())
                    else:
                        target_proj.bias.data = source_proj.bias.data.clone()

    def set_to_sdpa(self):
        if self.model_type == "gemma3":
            self.model.model.language_model.layers[self.layer_idx].self_attn = self.sdpa_module
        else:
            self.model.model.layers[self.layer_idx].self_attn = self.sdpa_module

    def set_to_flash(self):
        if self.model_type == "gemma3":
            self.model.model.language_model.layers[self.layer_idx].self_attn = self.flash_attn_module
        else:
            self.model.model.layers[self.layer_idx].self_attn = self.flash_attn_module

def build_url_mapping_from_txt(txt_folder_path):
    url_to_filename = {}
    for filename in os.listdir(txt_folder_path):
        if not filename.endswith(".txt"):
            continue
            
        filepath = os.path.join(txt_folder_path, filename)
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                for _ in range(5): 
                    line = f.readline().strip()
                    if line.startswith("URL:"):
                        url = line.replace("URL:", "").strip()
                        if url:
                            url_to_filename[url] = filename
                    elif line.startswith("Final URL:"):
                        final_url = line.replace("Final URL:", "").strip()
                        if final_url:
                            url_to_filename[final_url] = filename
        except Exception as e:
            print(f"[!] Error reading {filename}: {e}")
            
    return url_to_filename

def load_evaluation_dataset(main_jsonl_path, txt_folder_path):
    print("[-] Building URL to TXT mapping directly from text files...")
    url_map = build_url_mapping_from_txt(txt_folder_path)
    print(f"[-] Mapped {len(url_map)} unique URLs.")

    entries = []
    missing_docs = 0

    with open(main_jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
                
            data = json.loads(line)
            raw_documents = []
            seen_urls = set() 
            
            for citation in data.get("citations", []):
                url = citation.get("link_target")
                if url and url not in seen_urls and url in url_map:
                    seen_urls.add(url)
                    txt_path = os.path.join(txt_folder_path, url_map[url])
                    if os.path.exists(txt_path):
                        with open(txt_path, 'r', encoding='utf-8') as txt_file:
                            raw_documents.append(txt_file.read())
            
            if not raw_documents:
                missing_docs += 1
                continue
                
            data['raw_documents'] = raw_documents
            entries.append(data)
            
    print(f"[-] Successfully loaded {len(entries)} valid entries (Skipped {missing_docs} due to missing texts).")
    return entries

def clean_and_segment_documents(raw_documents: list) -> list:
    all_clean_sentences = []
    for doc in raw_documents:
        lines = doc.split('\n')
        start_idx = 0
        
        for i, line in enumerate(lines):
            stripped_line = line.strip()
            if (stripped_line.startswith("URL:") or 
                stripped_line.startswith("Final URL:") or 
                stripped_line.startswith("Main Body Source:") or 
                not stripped_line):
                continue
            else:
                start_idx = i
                break
                
        content = '\n'.join(lines[start_idx:])
        clean_doc = content.replace('^', ' ')
        raw_lines = [line.strip() for line in clean_doc.split('\n') if line.strip()]
        
        for line in raw_lines:
            sents = sent_tokenize(line)
            for sent in sents:
                sent = sent.strip()
                if len(sent.split()) >= 3 and len(sent) > 15:
                    all_clean_sentences.append(sent)
                    
    return all_clean_sentences

def extract_gold_sentences(entry_dict: dict):
    gold_sentences = set()
    statement_annotations = entry_dict.get('annotation', {}).get('statement_to_annotation', {})
    
    for stmt, details in statement_annotations.items():
        citation_annotations = details.get('citation_annotations')
        if citation_annotations:
            for cite_ann in citation_annotations:
                valid_support_levels = [
                    "Citation Completely Supports Statement", 
                    "Citation Partially Supports Statement"
                ]
                if cite_ann.get('citation_supports') in valid_support_levels and cite_ann.get('evidence'):
                    clean_evidence = " ".join(cite_ann['evidence'].split())
                    gold_sentences.add(clean_evidence)
                    
    return list(gold_sentences)

def print_gpu_vram(tag=""):
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(0) / (1024 ** 3)
        reserved = torch.cuda.memory_reserved(0) / (1024 ** 3)
        total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"\n[VRAM - {tag}] Allocated: {allocated:.2f} GB | Reserved: {reserved:.2f} GB | Total: {total:.2f} GB")

def load_memory_optimized_model(model_id, local_files_only=False):
    print(f"[-] Loading {model_id} with Flash Attention 2 (Local Only: {local_files_only})...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        local_files_only=local_files_only
    )
    
    model_type = getattr(model.config, "model_type", "").lower()

    if model_type == "gemma3":
        total_layers = model.config.text_config.num_hidden_layers
        print(f"[-] Gemma 3 architecture detected. Layers: {total_layers}")
        
        # 1. Alias layers
        if hasattr(model.model, "language_model"):
            model.model.layers = model.model.language_model.layers
            
        # 2. Transparent Autocast Patch (No dtype forcing, no data loss)
        if not hasattr(torch, "_autocast_patched"):
            torch._autocast_patched = True
            torch._orig_is_enabled = torch.is_autocast_enabled
            torch.is_autocast_enabled = lambda *a, **kw: torch._orig_is_enabled()

        # 3. Gradient Checkpointing
        model.config.use_cache = False
        if hasattr(model.config, "text_config"):
            model.config.text_config.use_cache = False
        try:
            model.gradient_checkpointing_enable()
        except:
            pass

        # 4. Safe Instance-Level Forward Override (Bypasses C++ Hook Stripping)
        if not hasattr(model, "_forward_patched"):
            model._forward_patched = True
            
            # Fetch the original class forward method to prevent recursion
            orig_forward = getattr(model.__class__, "forward")
            
            class SafeModelOutput(tuple):
                def __new__(cls, out):
                    loss = getattr(out, "loss", None)
                    logits = getattr(out, "logits", None)
                    return super().__new__(cls, (loss, logits))
                def __init__(self, out):
                    self._out = out
                def __getattr__(self, name):
                    return getattr(self._out, name)
            
            def _patched_forward(self, *args, **kwargs):
                import traceback
                stack = " ".join([f.filename.lower() for f in traceback.extract_stack()])
                
                if "attnuniondep" in stack:
                    kwargs["output_attentions"] = True
                    
                out = orig_forward(self, *args, **kwargs)
                
                # Apply SafeModelOutput ONLY for AttriBoT
                if "attribot" in stack and hasattr(out, "loss") and hasattr(out, "logits"):
                    return SafeModelOutput(out)
                        
                return out

            import types
            # Bind the function directly to the instance, overriding the class method safely
            model.forward = types.MethodType(_patched_forward, model)
            print("[-] Core Patches: MethodType Override + Transparent Output Proxy")
    elif model_type == "phi3":
        total_layers = model.config.num_hidden_layers
        print(f"[-] Phi-3 architecture detected. Layers: {total_layers}")
    elif model_type == "mistral":
        total_layers = model.config.num_hidden_layers
        print(f"[-] Mistral architecture detected. Layers: {total_layers}")
    else:
        total_layers = getattr(model.config, "num_hidden_layers", 
                    getattr(model.config, "num_layers", 28)) 
        print(f"[-] Standard architecture ({model_type}) detected. Layers: {total_layers}")
    target_layer_idx = (total_layers // 2) + 1
    
    model.eval()
    return model, tokenizer, target_layer_idx

def run_attribution(args):
    BATCH_SIZE = 20
    print("[-] Loading Consolidated Dataset...")
    data_entries = load_evaluation_dataset(args.dataset_jsonl, args.dataset_txt_dir) 

    start = args.start_idx
    end = args.end_idx if args.end_idx is not None else len(data_entries)
    data_entries = data_entries[start:end]
    
    model, tokenizer, target_layer = load_memory_optimized_model(args.model_id, args.local_files_only)
    swapper = AttentionModuleSwapper(model, target_layer)

    print(f"[-] Initializing Requested Attributors: {args.methods}...")
    attributors = {}
    
    if "cc" in args.methods:
        attributors["cc"] = ContextCiteAttributor(model=model, tokenizer=tokenizer)
    if "hssavg" in args.methods:
        attributors["hssavg"] = HiddenStateAttributor(model=model, tokenizer=tokenizer)
    if "attribot" in args.methods:
        attributors["attribot"] = AttriBoTAttributor(model=model, tokenizer=tokenizer)
    if "attnuniondep" in args.methods:
        attributors["attnuniondep"] = AttnUnionDepAttributor(model=model, tokenizer=tokenizer, layer_idx=target_layer)
    if "mirage" in args.methods:
        attributors["mirage"] = MirageGitHubAttributor(model=model, tokenizer=tokenizer)
    if "tokenshapley" in args.methods:
        attributors["tokenshapley"] = TokenShapleyAttributor(model=model, tokenizer=tokenizer, M=10)

    for name in attributors.keys():
        attr_dir = os.path.join(args.output_dir, name)
        os.makedirs(attr_dir, exist_ok=True)
        metrics_path = os.path.join(attr_dir, "hardware_metrics.jsonl")
        open(metrics_path, 'w').close()

    data_buffers = {name: [] for name in attributors.keys()}
    processed_count = args.start_idx

    for entry in tqdm(data_entries, desc="Comparative Attribution"):
        query = entry.get("query")
        response = entry.get("response")
        system_name = entry.get("system_name")
        entry_id = entry.get("id")
        
        if not query or not response:
            continue

        cleaned_sentences = clean_and_segment_documents(entry.get("raw_documents", []))
        gold_sentences = extract_gold_sentences(entry)
        
        context_text = " ".join(cleaned_sentences)
        full_prompt_text = f"Context: {context_text}\n\nQuestion: {query}\n\nAnswer: {response}"
        total_tokens = len(tokenizer(full_prompt_text).input_ids)
        
        for name, attr_engine in attributors.items():
            if name == "attnuniondep":
                swapper.set_to_sdpa()
            else:
                swapper.set_to_flash()

            torch.cuda.reset_peak_memory_stats(0) 
            current_device = torch.cuda.current_device()
            vram_start_allocated = torch.cuda.memory_allocated(current_device) / (1024 ** 3)
            time_start = time.time()
            
            error_msg = None
            scores = {}
            is_oom = False
            
            try:
                scores = attr_engine.get_sentence_scores(query, response, cleaned_sentences)
            except torch.cuda.OutOfMemoryError as oom_e:
                print(f"[!] OOM Error on {name} for ID {entry_id}")
                error_msg = "CUDA Out of Memory"
                is_oom = True
                torch.cuda.empty_cache() 
            except Exception as e:
                print(f"[!] {name} failed for ID {entry_id}: {e}")
                error_msg = str(e)
            
            time_end = time.time()
            duration_sec = time_end - time_start
            
            vram_peak_allocated = torch.cuda.max_memory_allocated(current_device) / (1024 ** 3)
            vram_end_allocated = torch.cuda.memory_allocated(current_device) / (1024 ** 3)
            
            metric_data = {
                "id": entry_id,
                "time_seconds": round(duration_sec, 2),
                "vram_start_gb": round(vram_start_allocated, 2),
                "vram_peak_gb": round(vram_peak_allocated, 2),
                "vram_end_gb": round(vram_end_allocated, 2),
                "context_sentence_count": len(cleaned_sentences),
                "total_token_count": total_tokens,
                "status": "OOM" if is_oom else ("Error" if error_msg else "Success"),
                "error": error_msg
            }
            
            attr_metrics_path = os.path.join(args.output_dir, name, "hardware_metrics.jsonl")
            with open(attr_metrics_path, 'a', encoding='utf-8') as mf:
                f_json = json.dumps(metric_data)
                mf.write(f_json + "\n")

            if not is_oom and not error_msg:
                result_item = {
                    "id": entry_id,
                    "query": query,
                    "response": response,
                    "gold_sentences": gold_sentences,
                    "scores": scores,
                    "system_name": system_name
                }
                data_buffers[name].append(result_item)

        processed_count += 1
        torch.cuda.empty_cache() 

        if processed_count % BATCH_SIZE == 0:
            items_in_buffer = len(data_buffers[list(attributors.keys())[0]])
            start_idx = processed_count - items_in_buffer + 1
            print(f"\n[-] Saving checkpoint for items {start_idx} to {processed_count}...")
            for name in attributors.keys():
                if data_buffers[name]: 
                    file_path = os.path.join(args.output_dir, name, f"batch_{start_idx:04d}_{processed_count:04d}.json")
                    with open(file_path, 'w', encoding='utf-8') as f:
                        json.dump(data_buffers[name], f, indent=4)
                    data_buffers[name] = []

    remaining = processed_count % BATCH_SIZE
    if remaining > 0:
        start_idx = processed_count - remaining + 1
        print(f"\n[-] Saving final checkpoint for items {start_idx} to {processed_count}...")
        for name in attributors.keys():
            if data_buffers[name]:
                file_path = os.path.join(args.output_dir, name, f"batch_{start_idx:04d}_{processed_count:04d}.json")
                with open(file_path, 'w', encoding='utf-8') as f:
                    json.dump(data_buffers[name], f, indent=4)

    print(f"\n[-] Attribution complete. All files saved under {args.output_dir}/")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run LLM Attribution Pipeline")
    parser.add_argument("--model_id", type=str, required=True, help="HuggingFace model ID or local path")
    parser.add_argument("--dataset_jsonl", type=str, required=True, help="Path to the main JSONL dataset file")
    parser.add_argument("--dataset_txt_dir", type=str, required=True, help="Path to the directory containing scraped TXT files")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save the attribution results")
    parser.add_argument("--methods", nargs='+', required=True, 
                        choices=["cc", "hssavg", "attribot", "attnuniondep", "mirage", "tokenshapley"], 
                        help="List of attribution methods to run")
    parser.add_argument("--local_files_only", action="store_true", help="Force loading models only from local cache/paths")
    parser.add_argument("--start_idx", type=int, default=0, help="Starting index of the dataset to process")
    parser.add_argument("--end_idx", type=int, default=None, help="Ending index of the dataset to process (exclusive)")
    
    args = parser.parse_args()
    run_attribution(args)