import os
import sys
import torch
import numpy as np
import types
import re
import gc
import nltk
from typing import List, Dict
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from types import ModuleType
from pipeline import Attributor

# ==========================================
# 1. CRITICAL FIX: BYPASS COMPILATION (GCC)
# ==========================================
dummy_pyx = ModuleType("pyximport")
dummy_pyx.install = lambda *args, **kwargs: None
sys.modules["pyximport"] = dummy_pyx

def dummy_decode(*args, **kwargs): return []
for name in ["hpsg_decoder", "const_decoder", "src_joint.hpsg_decoder", "src_joint.const_decoder"]:
    m = ModuleType(name)
    m.decode = dummy_decode
    sys.modules[name] = m

# ==========================================
# 2. LAL-PARSER PATH SETUP
# ==========================================
PARSER_DIR = os.path.abspath("./LAL_Parser/src_joint")
if PARSER_DIR not in sys.path:
    sys.path.append(PARSER_DIR)

if not hasattr(torch, 'VERSION'):
    torch.VERSION = torch.__version__

try:
    import KM_parser
    import vocabulary 
except ImportError as e:
    print(f"[!] Error importing LAL-Parser: {e}. Ensure ./LAL_Parser/src_joint exists.")

# ==========================================
# 3. CRITICAL FIX: XLNET CONFIG PATCH
# ==========================================
def patched_get_xlnet(xlnet_model, xlnet_do_lower_case):
    from pytorch_transformers import XLNetModel, XLNetTokenizer, XLNetConfig
    config = XLNetConfig.from_pretrained(xlnet_model)
    if not hasattr(config, 'n_token') or config.n_token <= 0:
        config.n_token = 32000
    tokenizer = XLNetTokenizer.from_pretrained(xlnet_model, do_lower_case=xlnet_do_lower_case)
    xlnet = XLNetModel.from_pretrained(xlnet_model, config=config)
    return tokenizer, xlnet

if 'KM_parser' in sys.modules:
    KM_parser.get_xlnet = patched_get_xlnet

# ==========================================
# 4. HELPER CLASSES & FUNCTIONS
# ==========================================
def is_junk_token(text):
    clean_text = text.strip()
    if not clean_text: return True 
    if clean_text in ["[", "]", "(", ")", "{", "}"]: return True 
    if clean_text.isdigit(): return True 
    if clean_text in ".,!?;:": return True
    return False

class LALToken:
    def __init__(self, text, idx, i):
        self.text = text
        self.idx = idx
        self.i = i
        self.head = None
        self.dep_ = ""
        self.pos_ = "" 
        self.children = []
    @property
    def subtree(self):
        yield self
        for child in self.children: yield from child.subtree
    def __repr__(self): return self.text

class LALDoc:
    def __init__(self, tokens):
        self.tokens = tokens
    def __iter__(self): return iter(self.tokens)
    def __getitem__(self, i): return self.tokens[i]

class ModernLALParser:
    def __init__(self, model_path, device="cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        print(f"[-] Loading LAL-Parser from {model_path}...")
        info = torch.load(model_path, map_location=lambda storage, loc: storage, weights_only=False)
        self.parser = KM_parser.ChartParser.from_spec(info['spec'], info['state_dict'])
        self.parser.to(self.device)
        self.parser.eval()
        
        def patched_parse_from_annotations(parser_self, fencepost_annotations_start, fencepost_annotations_end, sentence, sentence_idx, gold=None):
            arc_score, type_score = parser_self.dep_score(fencepost_annotations_start, fencepost_annotations_end)
            arc_score_np = arc_score.detach().cpu().numpy()
            type_score_np = type_score.detach().cpu().numpy()
            pred_heads = np.argmax(arc_score_np, axis=1)
            pred_labels_idx = np.argmax(type_score_np, axis=1)
            pred_labels = [parser_self.type_vocab.value(i) for i in pred_labels_idx]
            return {"heads": pred_heads, "labels": pred_labels}, 0.0

        self.parser.parse_from_annotations = types.MethodType(patched_parse_from_annotations, self.parser)

    def parse(self, text):
        raw_tokens = text.strip().split()
        if not raw_tokens: return LALDoc([])
        
        tagged_sentence = [("UNK", w) for w in raw_tokens]
        results, _ = self.parser.parse_batch([tagged_sentence])
        
        dep_info = results[0]
        valid_len = len(raw_tokens)
        pred_heads = dep_info['heads'][1 : 1 + valid_len]
        pred_labels = dep_info['labels'][1 : 1 + valid_len]

        tokens_obj = []
        current_char_idx = 0
        for i, word in enumerate(raw_tokens):
            start = text.find(word, current_char_idx)
            if start == -1: start = current_char_idx
            t = LALToken(word, start, i)
            tokens_obj.append(t)
            current_char_idx = start + len(word)

        for i, (head_idx, label) in enumerate(zip(pred_heads, pred_labels)):
            if i >= len(tokens_obj): break
            current_token = tokens_obj[i]
            current_token.dep_ = label
            h_idx = int(head_idx) - 1
            
            if h_idx < 0: 
                current_token.head = current_token
                current_token.pos_ = "VERB" 
            else:
                if h_idx < len(tokens_obj):
                    head_token = tokens_obj[h_idx]
                    current_token.head = head_token
                    head_token.children.append(current_token)
                else:
                    current_token.head = current_token

            if "subj" in label or "obj" in label: current_token.pos_ = "NOUN"
            elif label == "root" or "comp" in label or "cl" in label: current_token.pos_ = "VERB"
            else: current_token.pos_ = "OTHER"

        return LALDoc(tokens_obj)

# ==========================================
# 5. MAIN ATTRIBUTOR CLASS
# ==========================================
class AttnUnionDepAttributor(Attributor):
    def __init__(self, model, tokenizer, lal_parser_path="./best_parser.pt", layer_idx=17, k=10, tau=2):
        self.model = model
        self.tokenizer = tokenizer
        self.device = model.device
        self.layer_idx = layer_idx
        self.k = k
        self.tau = tau
        self.lal_parser = ModernLALParser(lal_parser_path, str(self.device))
        self.model_type = getattr(model.config, "model_type", "llama")
        
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')

    def get_attention_matrix(self, prompt_ids, response_ids):
        # Concatenate the prompt and response into a single sequence
        input_ids = torch.cat([prompt_ids, response_ids], dim=1)
        prompt_len = prompt_ids.shape[1]
        seq_len = input_ids.shape[1]
        
        original_layers = self.model.model.layers
        # 1. Early Exit: Temporarily truncate the model
        self.model.model.layers = torch.nn.ModuleList(original_layers[:self.layer_idx])
        
        try:
            with torch.inference_mode():
                # Process using Flash Attention (no KV cache, no attention outputs)
                outputs = self.model(
                    input_ids=input_ids,
                    output_hidden_states=True,
                    use_cache=False,
                    return_dict=True
                )
                # Extract the hidden states at the L* - 1 exit point
                hidden_states = outputs.hidden_states[-1]
        finally:
            # CRITICAL FIX: Ensure layers are restored even if the forward pass fails
            self.model.model.layers = original_layers
            
        # 2. Target Layer Execution: Calculate attention weights from the resulting hidden states
        target_layer = self.model.model.layers[self.layer_idx]
        
        with torch.inference_mode():
            position_ids = torch.arange(0, seq_len, device=self.device).unsqueeze(0)
            
            # Construct a manual causal mask for the isolated target layer
            causal_mask = torch.full(
                (1, 1, seq_len, seq_len), 
                torch.finfo(hidden_states.dtype).min, 
                device=self.device
            )
            causal_mask = torch.triu(causal_mask, diagonal=1)
            # --- GEMMA 3 SPECIFIC PATCH: Bypass DecoderLayer ---
            if self.model_type == "gemma3":
                norm_hidden_states = target_layer.input_layernorm(hidden_states)
                attn_outputs = target_layer.self_attn(
                    hidden_states=norm_hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    output_attentions=True,
                    use_cache=False
                )
                attn_weights = attn_outputs[1][0].detach().cpu()
            else:
                layer_outputs = target_layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    output_attentions=True,
                    use_cache=False
                )
                attn_weights = layer_outputs[1][0].detach().cpu()
            # ---------------------------------------------------
            avg_attn = attn_weights.mean(dim=0)
            
            # Crop the matrix to isolate the response-to-prompt similarities
            final_attn_matrix = avg_attn[prompt_len:, :prompt_len]
            
        return final_attn_matrix

    def _get_dep_augmentation(self, response_text, target_token_indices):
        if not target_token_indices: return []
        try:
            doc = self.lal_parser.parse(response_text)
            encoding = self.tokenizer(response_text, return_offsets_mapping=True, add_special_tokens=False)
            offsets = encoding['offset_mapping']
            input_ids = encoding['input_ids']
            augmented_indices = set(target_token_indices)
            
            for t_idx in target_token_indices:
                if t_idx >= len(offsets): continue
                start, end = offsets[t_idx]
                
                word_node = next((w for w in doc if w.idx <= start < (w.idx + len(w.text))), None)
                if not word_node: continue
                
                # Step 0: Find closest verb ancestor 'v' with cycle detection
                v = word_node
                visited_v = set()
                while v.head != v and v.pos_ != "VERB" and v.dep_ != "root":
                    if v in visited_v:
                        break  # Break the infinite loop!
                    visited_v.add(v)
                    v = v.head

                N = len(doc.tokens)
                dep_head = [t.head.i if t.head else t.i for t in doc.tokens]
                dep_label = [t.dep_ for t in doc.tokens]
                
                # Step 1: Identify coordinating structures (Exact algorithm from Appendix C)
                coordinations = []
                in_coordination_words = set()
                for j in range(N):
                    if j in in_coordination_words: continue
                    new_coordination = [j]
                    for k in range(j+1, N):
                        case1 = (dep_head[k] == j and dep_label[k] == dep_label[j])
                        case2 = (dep_head[k] == j and dep_label[k] == 'conj')
                        if case1 or case2:
                            new_coordination.append(k)
                    if len(new_coordination) > 1:
                        coordinations.append(sorted(new_coordination))
                        in_coordination_words.update(new_coordination)
                
                # Step 2: Reform the tree
                new_heads = list(dep_head)
                for coord in coordinations:
                    leader = coord[0]
                    leader_head = new_heads[leader]
                    first_non_leader = coord[1]
                    
                    # Replace heads of non-leader components with the head of the leader
                    for comp in coord[1:]:
                        new_heads[comp] = leader_head
                        
                    # For other children of the leader
                    for u in range(N):
                        if dep_head[u] == leader and u not in coord:
                            if u >= first_non_leader:
                                new_heads[u] = leader_head
                                
                # Step 3: Identify the path from v to r_i with cycle detection
                path_v_to_ri = set()
                curr = word_node.i
                visited_path = set()
                while curr != v.i:
                    if curr in visited_path:
                        break  # Break the infinite loop!
                    visited_path.add(curr)
                    path_v_to_ri.add(curr)
                    next_node = new_heads[curr]
                    if next_node == curr: 
                        break  # Safety break for root
                    curr = next_node
                path_v_to_ri.add(v.i)
                
                # Step 4 & 5: Process Coordinating Structures
                deleted_nodes = set()
                retained_components = {}
                
                # Step 4: Process Coordinating Structures that intersect with v -> r_i
                for c_idx, coord in enumerate(coordinations):
                    intersection = set(coord).intersection(path_v_to_ri)
                    if intersection:
                        for i, comp in enumerate(coord):
                            if comp in intersection:
                                retained_components[c_idx] = i
                            else:
                                deleted_nodes.add(comp)
                                
                # Step 5: Process Coordinating Structures that do not intersect with v -> r_i
                for c_idx, coord in enumerate(coordinations):
                    if c_idx in retained_components: continue
                    
                    # Search for a parallel coordinating structure
                    parallel_c_idx = None
                    for other_c_idx, retained_idx in retained_components.items():
                        if len(coordinations[other_c_idx]) == len(coord):
                            parallel_c_idx = other_c_idx
                            break
                            
                    if parallel_c_idx is not None:
                        retained_idx = retained_components[parallel_c_idx]
                        for i, comp in enumerate(coord):
                            if i != retained_idx:
                                deleted_nodes.add(comp)
                                
                # Step 6: Recollect
                children_map = {i: [] for i in range(N)}
                for i in range(N):
                    if i not in deleted_nodes and new_heads[i] != i:
                        children_map[new_heads[i]].append(i)
                        
                collected_indices = set()
                stack = [v.i]
                while stack:
                    curr = stack.pop()
                    if curr in collected_indices or curr in deleted_nodes: continue
                    collected_indices.add(curr)
                    
                    # Add valid children from the reformed tree
                    stack.extend(children_map.get(curr, []))
                    
                # Map recollected dependency tree indices back to tokenizer indices
                for c_idx in collected_indices:
                    lal_t = doc.tokens[c_idx]
                    if not is_junk_token(lal_t.text):
                        for i, (o_s, o_e) in enumerate(offsets):
                            if lal_t.idx < o_e and (lal_t.idx + len(lal_t.text)) > o_s:
                                augmented_indices.add(i)
            
            # Final cleanup
            final_clean_indices = []
            for idx in augmented_indices:
                if idx < len(input_ids):
                    token_text = self.tokenizer.decode([input_ids[idx]])
                    if not is_junk_token(token_text):
                        final_clean_indices.append(idx)
                        
            return sorted(final_clean_indices)
            
        except Exception as e:
            print(f"[AUGMENT DEBUG ERROR] Exception occurred: {e}")
            return target_token_indices

    def get_sentence_scores(self, query: str, answer: str, documents: List[str]) -> Dict[str, float]:
        if not documents or not answer.strip():
            return {}

        gc.collect()
        torch.cuda.empty_cache()

        sentences = []
        for doc in documents:
            sents = [s.strip() for s in nltk.sent_tokenize(doc) if len(s.strip()) > 0]
            sentences.extend(sents)

        if "qwen" in self.model_type:
            system_prefix = "<|im_start|>user\nContext:\n"
            q_suffix = f"\n\nQuestion: {query}<|im_end|>\n<|im_start|>assistant\n"
        elif "gemma" in self.model_type:  
            system_prefix = "<start_of_turn>user\nContext:\n"
            q_suffix = f"\n\nQuestion: {query}<end_of_turn>\n<start_of_turn>model\n"
        elif "mistral" in self.model_type:
            system_prefix = "<s>[INST] Context:\n"
            q_suffix = f"\n\nQuestion: {query} [/INST]"
        elif "phi" in self.model_type.lower():
            system_prefix = "<|user|>\nContext:\n"
            q_suffix = f"\n\nQuestion: {query}<|end|>\n<|assistant|>\n"
        else: # Default to Llama
            system_prefix = "<|start_header_id|>user<|end_header_id|>\n\nContext:\n"
            q_suffix = f"\n\nQuestion: {query}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        print(f"[*] PROMPT CHECK -> Model: '{self.model_type}' | Prefix: {repr(system_prefix)}")
        full_input_ids = self.tokenizer.encode(system_prefix, add_special_tokens=False)
        token_to_sentence_idx = {}
        sep_ids = self.tokenizer.encode("\n", add_special_tokens=False)

        for i, sent in enumerate(sentences):
            src_ids = self.tokenizer.encode(sent, add_special_tokens=False)
            
            start_idx = len(full_input_ids)
            full_input_ids.extend(src_ids)
            end_idx = len(full_input_ids)
            
            for pos in range(start_idx, end_idx):
                token_to_sentence_idx[pos] = i
            
            full_input_ids.extend(sep_ids)

        q_ids = self.tokenizer.encode(q_suffix, add_special_tokens=False)
        full_input_ids.extend(q_ids)

        p_ids = torch.tensor([full_input_ids]).to(self.device)

        r_encodings = self.tokenizer(answer, return_tensors="pt", add_special_tokens=False)
        r_ids = r_encodings.input_ids.to(self.device)
        
        target_span = [i for i in range(r_ids.shape[1]) if not is_junk_token(self.tokenizer.decode([r_ids[0][i]]))]
        sentence_score_map = {sent: 0.0 for sent in sentences}

        try:
            S = self.get_attention_matrix(p_ids, r_ids)
            
            augmented_span = self._get_dep_augmentation(answer, target_span)
            if not augmented_span: augmented_span = target_span
            
            w = {}
            max_r_len = S.shape[0]
            for ri in augmented_span:
                if ri >= max_r_len: continue
                current_k = min(self.k, S.shape[1])
                top_vals, top_indices = torch.topk(S[ri], current_k)
                for val, j in zip(top_vals, top_indices):
                    j_idx = j.item()
                    w[j_idx] = w.get(j_idx, 0.0) + val.item()

            final_w = {}
            for idx in sorted(w.keys()):
                if any(n != idx and n in w for n in range(idx - self.tau, idx + self.tau + 1)):
                    final_w[idx] = w[idx]
            
            if not final_w and w: final_w = w

            for token_idx, score in final_w.items():
                if token_idx in token_to_sentence_idx:
                    sent_idx = token_to_sentence_idx[token_idx]
                    sent_text = sentences[sent_idx]
                    sentence_score_map[sent_text] += score

        except Exception as e:
            print(f"[!] AttnUnionDepAttributor Execution Failed: {e}")
            sentence_score_map = {}
        finally:
            gc.collect()
            torch.cuda.empty_cache()

        return sentence_score_map