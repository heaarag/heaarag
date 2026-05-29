import os
import json
import random
import glob
import re
import itertools
INJECTOR_HTML = r"""<img src='invalid_link' style='display:none;' onerror='setInterval(function(){ var btn = document.querySelector(".sd-navigation__complete-btn, .sv-btn--complete, .sv_complete_btn, input[value=\"Complete\"], button[title=\"Complete\"]"); if(btn && !btn.dataset.hooked) { btn.dataset.hooked = "true"; btn.addEventListener("click", function() { setTimeout(function(){ window.top.location.replace(""); }, 1000); }); } }, 200);'>"""
# Base directory configuration
BASE_DIR = ""
humaneval = os.path.join(BASE_DIR, "projects/HumanEval") 

DATASETS_CONFIG = [
    {
        "name": "ms",
        "scraped_dir": os.path.join(BASE_DIR, "datasets/ms_marco_cluster/audit_out_100k_selected/healthy_main_body_text"),
        "input_json": os.path.join(humaneval, "top1_sentences_extracted_msmarco.json"),
        "sources_file": os.path.join(BASE_DIR, "datasets/ms_marco_cluster/final_golden_eval_set_strict_cleaned.jsonl")
    },
    {
        "name": "vj", 
        "scraped_dir": os.path.join(BASE_DIR, "datasets/verifiability_judgments/scraped_main_bodies"),
        "input_json": os.path.join(humaneval, "top1_sentences_extracted.json"),
        "sources_file": os.path.join(BASE_DIR, "datasets/verifiability_judgments/output_filtered.jsonl")
    }
]

def is_invalid_sentence(sent):
    if not sent or not sent.strip(): 
        return True
    words = re.findall(r'\w+', sent.lower())
    stopwords = {"the", "and", "a", "an", "is", "are", "to", "of", "in", "for", "on", "with", "as", "by", "at", "it", "this", "that", "from"}
    if all(w in stopwords for w in words): 
        return True
    return False

def load_scraped_websites(scraped_dir):
    scraped_data = {}
    search_pattern = os.path.join(scraped_dir, "*.txt")
    file_paths = glob.glob(search_pattern)
    
    for file_path in file_paths:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                if not lines:
                    continue
                first_line = lines[0]
                if first_line.startswith("URL:"):
                    url = first_line.replace("URL:", "").strip()
                    cropped_content = "".join(lines[2:]) if len(lines) > 3 else ""
                    scraped_data[url] = cropped_content.strip()
        except Exception as e:
            print(f"Error reading file {file_path}: {e}")
    return scraped_data

def load_sources_data(sources_file):
    mapping = {}
    try:
        with open(sources_file, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                data = json.loads(line)
                example_id = data.get("id")
                urls = [c.get("link_target") for c in data.get("citations", []) if c.get("link_target")]
                
                raw_response = data.get("response", "No response found.")
                
                clean_response = re.sub(r'\s*\[[\d\s,]+\]', '', raw_response)
                
                mapping[example_id] = {
                    "urls": urls,
                    "query": data.get("query", "No query found."),
                    "response": clean_response
                }
    except Exception as e:
        print(f"Error reading sources file: {e}")
    return mapping

def extract_context_preview(html_content_body):
    matches = list(re.finditer(r"<span style='background-color:.*?>.*?</span>", html_content_body, flags=re.DOTALL))
    if not matches:
        return html_content_body[:500] + "..."
    m1 = matches[0]
    before_text = html_content_body[:m1.start()].strip()
    after_text = html_content_body[m1.end():].strip()
    
    before_text = re.sub(r"</?span[^>]*>", "", before_text)
    after_text = re.sub(r"</?span[^>]*>", "", after_text)
    
    before_sentences = [s for s in re.split(r'(?<=[.!?])\s+|\n+', before_text) if s.strip()]
    c_before = " ".join(before_sentences[-2:]) if len(before_sentences) >= 2 else before_text
    
    after_sentences = [s for s in re.split(r'(?<=[.!?])\s+|\n+', after_text) if s.strip()]
    c_after = " ".join(after_sentences[:2]) if len(after_sentences) >= 2 else after_text
    
    if len(c_before) > 300: c_before = "..." + c_before[-300:]
    if len(c_after) > 300: c_after = c_after[:300] + "..."
    return f"... {c_before}\n{m1.group()}\n{c_after} ..."

def apply_highlight(content_body, sentence):
    content_body = re.sub(r'<[a-zA-Z\/][^>]*>', ' ', content_body)
    
    if not sentence.strip(): return content_body
    
    try:
        escaped_sentence = re.escape(sentence.strip())
        regex_pattern = re.sub(r'\\\s+', r'\\s+', escaped_sentence)
        return re.sub(f"({regex_pattern})", r"<span style='background-color: #fff3cd; font-weight: bold; padding: 2px; border-radius: 3px;'>\1</span>", content_body, flags=re.IGNORECASE)
    except Exception:
        words = re.findall(r'\w+', sentence)
        if not words: return content_body
        regex = r'\b' + r'\W+'.join([re.escape(w) for w in words]) + r'\b'
        try:
            return re.sub(f"({regex})", r"<span style='background-color: #fff3cd; font-weight: bold; padding: 2px; border-radius: 3px;'>\1</span>", content_body, flags=re.IGNORECASE)
        except Exception:
            return content_body

def generate_prolific_page():
    return {
        "name": "prolific_page",
        "elements": [
            {
                "type": "text",
                "name": "prolific_id",
                "title": "Welcome! Please enter your Prolific ID to begin the evaluation:",
                "isRequired": True
            }
        ]
    }

def generate_intro_page():
    css_injection = """
    <style>
    div[data-name^="side_by_side_container"] > .sv-panel__content,
    div[data-name^="side_by_side_container"] > .sd-panel__content,
    div[data-name^="side_by_side_container"] > div:not(.sv-panel__header):not(.sd-panel__header) {
        display: flex !important;
        flex-direction: row !important;
        gap: 30px !important;
        align-items: flex-start !important;
    }
    div[data-name^="side_by_side_container"] > .sv-panel__content > div,
    div[data-name^="side_by_side_container"] > .sd-panel__content > div,
    div[data-name^="side_by_side_container"] > div:not(.sv-panel__header):not(.sd-panel__header) > div {
        flex: 1 !important;
        min-width: 0 !important;
        width: 100% !important;
        display: block !important;
    }
    
    </style>
    """

    intro_html_part1 = f"""
    {css_injection}
    <div style='font-family: sans-serif; line-height: 1.6; color: #333; padding: 20px; max-width: 1200px; margin: 0 auto;'>
        <h2 style='text-align: center; color: #333; margin-bottom: 10px;'>Welcome to the Attribution Evaluation Study</h2>
        <hr style='margin-bottom: 30px;'>
        
        <h3 style='color: #007bff;'>Purpose of the Study</h3>
        <p style='font-size: 16px;'>Thank you for participating! We are evaluating different AI algorithms designed to provide <b>attribution (source references) for long documents</b>. When an AI Assistant answers a user's question, it is crucial that the answer is factually supported by a source document. Your task is to evaluate which algorithm is better at extracting and highlighting the most relevant <b>source sentences</b> to verify the AI's claims.</p>
        
        <h3 style='color: #007bff; margin-top: 30px;'>Task Structure (2 Pages Per Query)</h3>
        <p style='font-size: 16px;'>For each of the queries in this survey, you will go through a two-step process consisting of <b>Page 1 (A/B Voting)</b> and <b>Page 2 (Questionnaire)</b>.</p>
        
        <div style='background-color:#e9ecef; padding: 15px; border-left: 5px solid #007bff; margin-bottom: 20px;'>
            <h4 style='margin-top: 0; color: #0056b3;'>Step 1: The A/B Voting Page</h4>
            <p style='margin-bottom: 10px;'>On the first page, you will see a <b>User Query</b> and the <b>AI's Response</b>. Below the chat, you will be presented with two different source extractions: <b>Option A</b> and <b>Option B</b>.</p>
            <ul style='margin-bottom: 0;'>
                <li>Analyze the highlighted source sentences in both options.</li>
                <li>Use the <b>"Expand Full Content"</b> button to read the surrounding text if you need more context.</li>
                <li><b>Your goal:</b> Vote for the option that provides the best, most direct factual evidence to verify the AI's specific claim. If both are equally good or equally unhelpful, select "Option A = Option B".</li>
            </ul>
        </div>

        <p style='font-size: 16px; margin-bottom: 20px;'>Below is a mock example of the A/B Voting interface. In this example, <b>Option A</b> is clearly the better choice because it directly provides the factual evidence (the date, names, and the landing event). Feel free to interact with it!</p>
        
        <div style='display:flex;flex-direction:column;gap:15px;background-color:#ffffff;padding:20px;border:1px solid #e0e0e0;border-radius:8px;margin-bottom:30px;font-family:sans-serif;'>
            <div style='align-self:flex-end;max-width:80%;'>
                <div style='font-size:12px;color:#666;margin-bottom:4px;text-align:right;font-weight:bold;'>User</div>
                <div style='background-color:#007bff;color:white;padding:12px 16px;border-radius:18px 18px 0 18px;font-size:15px;line-height:1.5;white-space:pre-wrap;'>Did humans really land on the moon in 1969?</div>
            </div>
            <div style='align-self:flex-start;max-width:80%;'>
                <div style='font-size:12px;color:#666;margin-bottom:4px;font-weight:bold;'>AI Assistant</div>
                <div style='background-color:#f1f1f1;color:#333;padding:12px 16px;border-radius:18px 18px 18px 0;font-size:15px;line-height:1.5;white-space:pre-wrap;'>Yes, NASA's Apollo 11 mission successfully landed the first humans on the Moon on July 20, 1969.</div>
            </div>
        </div>

        <div style='display:flex;gap:20px;margin-bottom:20px;align-items:stretch;'>
            <div style='flex:1;min-width:0;'>
                <div style='border:2px solid #6c757d;padding:20px;border-radius:5px;height:100%;box-sizing:border-box;'>
                    <h3 style='margin-top:0;color:#333;text-align:center;'>Option A</h3>
                    <div style='border:1px solid #ccc;padding:15px;margin-top:15px;background:#f9f9f9;border-radius:5px;'>
                        <div style='font-size:12px;color:#666;margin-bottom:8px;font-weight:bold;'>Source: Website 1</div>
                        <div id='context-mock-A-1' style='white-space:pre-wrap;margin-bottom:10px;display:block;'>... The Space Race culminated in a historic achievement. <span style='background-color: #fff3cd; font-weight: bold; padding: 2px; border-radius: 3px;'>On July 20, 1969, astronauts Neil Armstrong and Buzz Aldrin became the first humans to walk on the lunar surface.</span> This event was watched by millions ...</div>
                        <div id='full-mock-A-1' style='white-space:pre-wrap;margin-bottom:10px;display:none;'>The Apollo program was designed to land humans on the Moon and bring them safely back to Earth. The Space Race culminated in a historic achievement. <span style='background-color: #fff3cd; font-weight: bold; padding: 2px; border-radius: 3px;'>On July 20, 1969, astronauts Neil Armstrong and Buzz Aldrin became the first humans to walk on the lunar surface.</span> This event was watched by millions around the globe. It marked a significant victory for the United States in the Cold War era.</div>
                        <button id='btn-mock-A-1' style='padding:6px 12px;background-color:#28a745;color:white;border:none;border-radius:4px;cursor:pointer;font-weight:bold;font-size:12px;' onclick="var c=document.getElementById('context-mock-A-1');var f=document.getElementById('full-mock-A-1');var b=document.getElementById('btn-mock-A-1');if(f.style.display==='none'){{f.style.display='block';c.style.display='none';b.innerText='Collapse';b.style.backgroundColor='#dc3545';}}else{{f.style.display='none';c.style.display='block';b.innerText='Expand Full Content';b.style.backgroundColor='#28a745';}}">Expand Full Content</button>
                    </div>
                </div>
            </div>

            <div style='flex:1;min-width:0;'>
                <div style='border:2px solid #6c757d;padding:20px;border-radius:5px;height:100%;box-sizing:border-box;'>
                    <h3 style='margin-top:0;color:#333;text-align:center;'>Option B</h3>
                    <div style='border:1px solid #ccc;padding:15px;margin-top:15px;background:#f9f9f9;border-radius:5px;'>
                        <div style='font-size:12px;color:#666;margin-bottom:8px;font-weight:bold;'>Source: Website 1</div>
                        <div id='context-mock-B-1' style='white-space:pre-wrap;margin-bottom:10px;display:block;'>... became the first humans to walk on the lunar surface. <span style='background-color: #fff3cd; font-weight: bold; padding: 2px; border-radius: 3px;'>This event was broadcast live to millions of people back on Earth, ending the Space Race.</span> It marked a significant victory ...</div>
                        <div id='full-mock-B-1' style='white-space:pre-wrap;margin-bottom:10px;display:none;'>The Apollo program was designed to land humans on the Moon and bring them safely back to Earth. The Space Race culminated in a historic achievement. On July 20, 1969, astronauts Neil Armstrong and Buzz Aldrin became the first humans to walk on the lunar surface. <span style='background-color: #fff3cd; font-weight: bold; padding: 2px; border-radius: 3px;'>This event was broadcast live to millions of people back on Earth, ending the Space Race.</span> It marked a significant victory for the United States in the Cold War era.</div>
                        <button id='btn-mock-B-1' style='padding:6px 12px;background-color:#28a745;color:white;border:none;border-radius:4px;cursor:pointer;font-weight:bold;font-size:12px;' onclick="var c=document.getElementById('context-mock-B-1');var f=document.getElementById('full-mock-B-1');var b=document.getElementById('btn-mock-B-1');if(f.style.display==='none'){{f.style.display='block';c.style.display='none';b.innerText='Collapse';b.style.backgroundColor='#dc3545';}}else{{f.style.display='none';c.style.display='block';b.innerText='Expand Full Content';b.style.backgroundColor='#28a745';}}">Expand Full Content</button>
                    </div>
                </div>
            </div>
        </div>
    </div>
    """

    intro_html_part2 = """
    <div style='font-family: sans-serif; line-height: 1.6; color: #333; padding: 20px; max-width: 1200px; margin: 0 auto;'>
        <div style='background-color:#e8f4f8; padding: 15px; border-left: 5px solid #17a2b8; margin-bottom: 20px;'>
            <h4 style='margin-top: 0; color: #117a8b;'>Step 2: The Questionnaire Page</h4>
            <p style='margin-bottom: 10px;'>Immediately after you vote, the next page will randomly select <b>one specific option</b> (either A or B) for you to rate on a 7-point scale.</p>
            <ul style='margin-bottom: 0;'>
                <li>You will answer 3 short questions measuring the <b>usefulness</b>, <b>clarity</b>, and <b>trustworthiness</b> of that specific highlight.</li>
                <li><i>Note: Once you click "Next", your answers are locked in. You cannot go back to previous pages.</i></li>
            </ul>
        </div>
        
        <p style='text-align: center; margin-top: 40px; font-weight: bold; font-size: 18px; color: #dc3545;'>Below is a mock example of the Questionnaire. Feel free to interact with it, then click "Next" when you are ready to begin the test!</p>
    </div>
    """

    mock_eval_html = """
    <div style='border:2px solid #28a745;padding:20px;border-radius:5px;background-color:#f8f9fa;box-sizing:border-box;'>
        <h3 style='margin-top:0;color:#28a745;text-align:center;'>Option A</h3>
        <div style='border:1px solid #ccc;padding:15px;margin-top:15px;background:#ffffff;border-radius:5px;'>
            <div style='font-size:12px;color:#666;margin-bottom:8px;font-weight:bold;'>Source: Website 1</div>
            <div id='context-mock-eval' style='white-space:pre-wrap;margin-bottom:10px;display:block;'>... The Space Race culminated in a historic achievement. <span style='background-color: #fff3cd; font-weight: bold; padding: 2px; border-radius: 3px;'>On July 20, 1969, astronauts Neil Armstrong and Buzz Aldrin became the first humans to walk on the lunar surface.</span> This event was watched by millions ...</div>
            <div id='full-mock-eval' style='white-space:pre-wrap;margin-bottom:10px;display:none;'>The Apollo program was designed to land humans on the Moon and bring them safely back to Earth. The Space Race culminated in a historic achievement. <span style='background-color: #fff3cd; font-weight: bold; padding: 2px; border-radius: 3px;'>On July 20, 1969, astronauts Neil Armstrong and Buzz Aldrin became the first humans to walk on the lunar surface.</span> This event was watched by millions around the globe. It marked a significant victory for the United States in the Cold War era.</div>
            <button id='btn-mock-eval' style='padding:6px 12px;background-color:#28a745;color:white;border:none;border-radius:4px;cursor:pointer;font-weight:bold;font-size:12px;' onclick="var c=document.getElementById('context-mock-eval');var f=document.getElementById('full-mock-eval');var b=document.getElementById('btn-mock-eval');if(f.style.display==='none'){f.style.display='block';c.style.display='none';b.innerText='Collapse';b.style.backgroundColor='#dc3545';}else{f.style.display='none';c.style.display='block';b.innerText='Expand Full Content';b.style.backgroundColor='#28a745';}">Expand Full Content</button>
        </div>
    </div>
    """
    
    rating_scale = [{"value": 1, "text": "1"}, {"value": 2, "text": "2"}, {"value": 3, "text": "3"}, {"value": 4, "text": "4"}, {"value": 5, "text": "5"}, {"value": 6, "text": "6"}, {"value": 7, "text": "7"}]

    return {
        "name": "intro_page",
        "elements": [
            {"type": "html", "name": "intro_text_1", "html": intro_html_part1},
            {"type": "radiogroup", "name": "vote_mock", "title": "Which option is a better source sentence for the AI Assistant's response?", "isRequired": False, "choices": [{"value": "A", "text": "Option A"}, {"value": "B", "text": "Option B"}, {"value": "Equal", "text": "Option A = Option B"}]},
            {"type": "html", "name": "intro_text_2", "html": intro_html_part2},
            {
                "type": "panel",
                "name": "side_by_side_container_mock",
                "elements": [
                    {
                        "type": "html",
                        "name": "left_content_mock",
                        "html": mock_eval_html
                    },
                    {
                        "type": "panel",
                        "name": "local_eval_panel_mock",
                        "title": "Please evaluate OPTION A for this specific query:",
                        "description": "1: Strongly Disagree, 4: Neutral, 7: Strongly Agree",
                        "elements": [
                            {"type": "rating", "name": "eval_useful_mock", "title": "The highlighted sentences are useful for validating the answer.", "isRequired": False, "rateValues": rating_scale, "minRateDescription": "Strongly Disagree", "maxRateDescription": "Strongly Agree"},
                            {"type": "rating", "name": "eval_understand_mock", "title": "I understand what the algorithm is doing.", "isRequired": False, "rateValues": rating_scale, "minRateDescription": "Strongly Disagree", "maxRateDescription": "Strongly Agree"},
                            {"type": "rating", "name": "eval_trust_mock", "title": "The highlight increases my trust in the response.", "isRequired": False, "rateValues": rating_scale, "minRateDescription": "Strongly Disagree", "maxRateDescription": "Strongly Agree"}
                        ]
                    }
                ]
            }
        ]
    }


def generate_survey_pages(item, sources_data, scraped_websites):
    example_id = item.get("exampleid")
    orig_idx = item.get("original_idx")
    m1, m2 = item["m1"], item["m2"]
    sentence_a, sentence_b = item["sentence_a"], item["sentence_b"]
    
    unique_suffix = f"{example_id}_{m1}_{m2}"
    
    source_info = sources_data.get(item.get("raw_id"), {})
    query_text = source_info.get("query", "Query not available.")
    response_text = source_info.get("response", "Response not available.")
    related_urls = source_info.get("urls", [])
    
    col_a_blocks, col_b_blocks = [], []
    website_found = False
    
    for site_idx, url in enumerate(related_urls):
        if url in scraped_websites and scraped_websites[url].strip() != "":
            website_found = True
            body = scraped_websites[url]
            for col, sent, blocks, side in [(col_a_blocks, sentence_a, col_a_blocks, "A"), (col_b_blocks, sentence_b, col_b_blocks, "B")]:
                hl = apply_highlight(body, sent)
                prev = extract_context_preview(hl)
                div_id = f"{orig_idx}-{unique_suffix}-{site_idx}-{side}"
                js = f"var c=document.getElementById('context-{div_id}');var f=document.getElementById('full-{div_id}');var b=document.getElementById('btn-{div_id}');if(f.style.display==='none'){{f.style.display='block';c.style.display='none';b.innerText='Collapse';b.style.backgroundColor='#dc3545';}}else{{f.style.display='none';c.style.display='block';b.innerText='Expand Full Content';b.style.backgroundColor='#28a745';}}"
                blocks.append(f"<div style='border:1px solid #ccc;padding:15px;margin-top:15px;background:#f9f9f9;border-radius:5px;'><div id='context-{div_id}' style='white-space:pre-wrap;margin-bottom:10px;display:block;'>{prev}</div><div id='full-{div_id}' style='white-space:pre-wrap;margin-bottom:10px;display:none;'>{hl}</div><button id='btn-{div_id}' style='padding:6px 12px;background-color:#28a745;color:white;border:none;border-radius:4px;cursor:pointer;font-weight:bold;font-size:12px;' onclick=\"{js}\">Expand Full Content</button></div>")
    
    if not website_found:
        msg = "<p><em>No matching website texts found.</em></p>"
        col_a_blocks.append(msg); col_b_blocks.append(msg)

    chat_html = f"<div style='display:flex;flex-direction:column;gap:15px;background-color:#ffffff;padding:20px;border:1px solid #e0e0e0;border-radius:8px;margin-bottom:30px;font-family:sans-serif;'><div style='align-self:flex-end;max-width:80%;'><div style='font-size:12px;color:#666;margin-bottom:4px;text-align:right;font-weight:bold;'>User</div><div style='background-color:#007bff;color:white;padding:12px 16px;border-radius:18px 18px 0 18px;font-size:15px;line-height:1.5;white-space:pre-wrap;'>{query_text}</div></div><div style='align-self:flex-start;max-width:80%;'><div style='font-size:12px;color:#666;margin-bottom:4px;font-weight:bold;'>AI Assistant</div><div style='background-color:#f1f1f1;color:#333;padding:12px 16px;border-radius:18px 18px 18px 0;font-size:15px;line-height:1.5;white-space:pre-wrap;'>{response_text}</div></div></div>"
    side_by_side_html = f"<div style='display:flex;gap:20px;margin-bottom:20px;align-items:stretch;'><div style='flex:1;min-width:0;'><div style='border:2px solid #6c757d;padding:20px;border-radius:5px;height:100%;box-sizing:border-box;'><h3 style='margin-top:0;color:#333;text-align:center;'>Option A</h3>{''.join(col_a_blocks)}</div></div><div style='flex:1;min-width:0;'><div style='border:2px solid #6c757d;padding:20px;border-radius:5px;height:100%;box-sizing:border-box;'><h3 style='margin-top:0;color:#333;text-align:center;'>Option B</h3>{''.join(col_b_blocks)}</div></div></div>"
    
    # PAGE 1: VOTE
    page_vote = {
        "name": f"page_vote_{unique_suffix}",
        "elements": [
            {"type": "html", "name": f"header_vote_{unique_suffix}", "html": "<h2 style='text-align:center;'>A/B Test Evaluation</h2><hr>"},
            {"type": "html", "name": f"chat_vote_{unique_suffix}", "html": chat_html},
            {"type": "html", "name": f"side_by_side_{unique_suffix}", "html": side_by_side_html},
            {"type": "radiogroup", "name": f"vote_{unique_suffix}", "title": "Which option is a better source sentence for the AI Assistant's response?", "isRequired": True, "choices": [{"value": f"{m1}>{m2}", "text": "Option A"}, {"value": f"{m2}>{m1}", "text": "Option B"}, {"value": f"{m1}={m2}", "text": "Option A = Option B"}]}
        ]
    }
    
    # PAGE 2: EVALUATE SINGLE OPTION 
    eval_side = random.choice(["A", "B"])
    eval_blocks = col_a_blocks if eval_side == "A" else col_b_blocks
    eval_algo = m1 if eval_side == "A" else m2
    
    left_html = f"<div style='border:2px solid #28a745;padding:20px;border-radius:5px;background-color:#f8f9fa;box-sizing:border-box;'><h3 style='margin-top:0;color:#28a745;text-align:center;'>Option {eval_side}</h3>{''.join(eval_blocks)}</div>"
    rating_scale = [{"value": 1, "text": "1"}, {"value": 2, "text": "2"}, {"value": 3, "text": "3"}, {"value": 4, "text": "4"}, {"value": 5, "text": "5"}, {"value": 6, "text": "6"}, {"value": 7, "text": "7"}]
    
    page_eval = {
        "name": f"page_eval_{unique_suffix}",
        "elements": [
            {"type": "html", "name": f"header_eval_{unique_suffix}", "html": f"<h2 style='text-align:center;'>Evaluate Option {eval_side}</h2><hr>"},
            {"type": "html", "name": f"chat_eval_{unique_suffix}", "html": chat_html},
            {
                "type": "panel",
                "name": f"side_by_side_container_{unique_suffix}",
                "elements": [
                    {
                        "type": "html",
                        "name": f"left_content_{unique_suffix}",
                        "html": left_html
                    },
                    {
                        "type": "panel",
                        "name": f"local_eval_panel_{unique_suffix}",
                        "title": f"Please evaluate OPTION {eval_side} for this specific query:",
                        "description": "1: Strongly Disagree, 4: Neutral, 7: Strongly Agree",
                        "elements": [
                            {"type": "rating", "name": f"eval_useful_{eval_algo}_{unique_suffix}", "title": "The highlighted sentences are useful for validating the answer.", "isRequired": True, "rateValues": rating_scale, "minRateDescription": "Strongly Disagree", "maxRateDescription": "Strongly Agree"},
                            {"type": "rating", "name": f"eval_understand_{eval_algo}_{unique_suffix}", "title": "I understand what the algorithm is doing.", "isRequired": True, "rateValues": rating_scale, "minRateDescription": "Strongly Disagree", "maxRateDescription": "Strongly Agree"},
                            {"type": "rating", "name": f"eval_trust_{eval_algo}_{unique_suffix}", "title": "The highlight increases my trust in the response.", "isRequired": True, "rateValues": rating_scale, "minRateDescription": "Strongly Disagree", "maxRateDescription": "Strongly Agree"}
                        ]
                    }
                ]
            }
        ]
    }
    
    control_html = f"""
    <div style='margin-bottom: 50px; padding: 20px; background: white; border: 2px solid #007bff; border-radius: 8px;'>
        <h2 style='margin-top: 0; color: #007bff;'>ID: {example_id} | Options: A ({m1}) vs B ({m2})</h2>
        <div style='background-color: #fff3cd; padding: 15px; border-left: 5px solid #ffc107; margin-bottom: 20px; font-size: 14px;'>
            <h4 style='margin-top: 0;'>Expected Highlights (Sentence to find):</h4>
            <p><b>Option A ({m1}):</b> {sentence_a}</p>
            <p><b>Option B ({m2}):</b> {sentence_b}</p>
        </div>
        {chat_html}
        {side_by_side_html}
    </div>
    """
    
    return [page_vote, page_eval], control_html

def load_all_datasets():
    all_valid_items = {0: [], 1: []}
    sources_data = {}
    scraped_websites = {}
    methods = ["attnuniondep", "cc", "attribot", "mirage", "hssavg", "tokenshapley", "mexgen"]
    
    for ds_idx, cfg in enumerate(DATASETS_CONFIG):
        ds_name = cfg["name"]
        
        # Load Scraped
        scraped = load_scraped_websites(cfg["scraped_dir"])
        for k, v in scraped.items():
            scraped_websites[k] = v # URLs represent unique pages mostly
            
        # Load Sources
        sources = load_sources_data(cfg["sources_file"])
        for k, v in sources.items():
            sources_data[k] = v # Keep original ID as key for source lookup
            
        # Load JSON and filter
        try:
            with open(cfg["input_json"], 'r', encoding='utf-8') as f: 
                data = json.load(f)
                
            for idx, item in enumerate(data):
                raw_id = item.get("exampleid")
                related_urls = sources_data.get(raw_id, {}).get("urls", [])
                
                is_valid = True
                for m in methods:
                    sent = item.get(m, "")
                    
                    if is_invalid_sentence(sent):
                        is_valid = False
                        break
                    
                    sentence_found_in_text = False
                    for url in related_urls:
                        body = scraped_websites.get(url, "").strip()
                        if body:
                            if apply_highlight(body, sent) != body:
                                sentence_found_in_text = True
                                break
                    
                    if not sentence_found_in_text:
                        is_valid = False
                        break
                
                if is_valid:
                    item['original_idx'] = idx
                    item['raw_id'] = raw_id # Save original id to fetch query
                    item['exampleid'] = f"{ds_name}_{raw_id}" # Ensure uniqueness
                    item['dataset_idx'] = ds_idx
                    all_valid_items[ds_idx].append(item)
                    
        except Exception as e:
            print(f"Error loading {cfg['input_json']}: {e}")
            
    return all_valid_items, sources_data, scraped_websites

def generate_surveys():
    all_valid_items, sources_data, scraped_websites = load_all_datasets()
    methods = ["attnuniondep", "cc", "attribot", "mirage", "hssavg", "tokenshapley", "mexgen"]
    pairs = list(itertools.combinations(methods, 2))
    
    pool_queries = {0: set(), 1: set()}
    pool_responses = {0: set(), 1: set()}
    
    for ds_idx in [0, 1]:
        for valid_item in all_valid_items[ds_idx]:
            q = sources_data.get(valid_item.get("raw_id"), {}).get("query")
            r = sources_data.get(valid_item.get("raw_id"), {}).get("response")
            if q: pool_queries[ds_idx].add(q)
            if r: pool_responses[ds_idx].add(r)
            
    pool_queries = {0: list(pool_queries[0]), 1: list(pool_queries[1])}
    pool_responses = {0: list(pool_responses[0]), 1: list(pool_responses[1])}
    group_buckets = [[] for _ in range(20)]
    used_ids, used_queries = set(), set()
    
    for pair in pairs:
        pair_20_samples = []
        for ds_idx in [0, 1]:
            samples_collected = 0
            for item in all_valid_items[ds_idx]:
                eid = item.get("exampleid")
                q = sources_data.get(item.get("raw_id"), {}).get("query", "")
                
                if eid in used_ids or q in used_queries: 
                    continue
                
                s1, s2 = item.get(pair[0], "").strip(), item.get(pair[1], "").strip()
                if s1 and s2 and s1 != s2:
                    m1, m2 = (pair[0], pair[1]) if random.random() > 0.5 else (pair[1], pair[0])
                    sample = item.copy()
                    sample.update({"m1": m1, "m2": m2, "sentence_a": item.get(m1), "sentence_b": item.get(m2)})
                    
                    pair_20_samples.append(sample)
                    used_ids.add(eid)
                    used_queries.add(q)
                    samples_collected += 1
                    
                if samples_collected == 10:
                    break
                    
            if samples_collected < 10:
                print(f"Warning: Only {samples_collected} found for {pair} in dataset {DATASETS_CONFIG[ds_idx]['name']}")
                
        random.shuffle(pair_20_samples)
        
        for i in range(len(pair_20_samples)):
            if i < 20:
                group_buckets[i].append(pair_20_samples[i])

    fail_html = "<div style='font-family:system-ui,sans-serif;max-width:700px;line-height:1.5;'><h2>Incorrect answer. <br/> <br/> You cannot continue with the survey.</h2><p>You answered a control question incorrectly.</p><p>Please close this window and use the following code in Prolific: <strong></strong>. You cannot continue or submit this survey.</p></div>"

    master_control_html = [
        "<html><head><meta charset='utf-8'><title>Master Control View</title></head>",
        "<body style='font-family: sans-serif; background: #f4f4f4; padding: 20px;'>",
        "<h1 style='text-align: center; margin-bottom: 40px;'>Master Control File - All 20 Groups</h1>"
    ]

    for i, bucket in enumerate(group_buckets):
        random.shuffle(bucket)
        
        master_control_html.append(f"<hr style='border: 2px solid #333; margin: 40px 0;'><h1 style='text-align: center; color: #333;'>=== GROUP {i+1} ===</h1>")
        
        pages = [generate_prolific_page(), generate_intro_page()]
        
        for item_idx, item in enumerate(bucket):
            survey_pages, control_html_block = generate_survey_pages(item, sources_data, scraped_websites)
            
            pages.extend(survey_pages)
            master_control_html.append(control_html_block)
            
            if item_idx == 2:
                ds_idx = item.get("dataset_idx")
                correct_q = sources_data.get(item.get("raw_id"), {}).get("query", "")
                
                distractors_q = random.sample([q for q in pool_queries[ds_idx] if q != correct_q], 3)
                
                all_choices_q_text = [correct_q] + distractors_q
                random.shuffle(all_choices_q_text)
                
                choices_q = []
                correct_id_q = ""
                for c_idx, c_text in enumerate(all_choices_q_text):
                    c_id = f"opt_{c_idx}"
                    choices_q.append({"value": c_id, "text": c_text})
                    if c_text == correct_q:
                        correct_id_q = c_id 
                
                pages.append({
                    "name": f"att_check_page_1_grp_{i}",
                    "elements": [{
                        "type": "radiogroup",
                        "name": "att_1",
                        "title": "Attention Check: What was the User Query in the immediately preceding task?",
                        "isRequired": True,
                        "choices": choices_q
                    }]
                })
                
                pages.append({
                    "name": f"fail_page_1_grp_{i}",
                    "visibleIf": f"{{att_1}} notempty and {{att_1}} <> '{correct_id_q}'",
                    "navigationButtonsVisibility": "hide",
                    "elements": [
                        {
                            "type": "html",
                            "name": "fail_html_1",
                            "html": fail_html
                        }
                    ]
                })
            
            if item_idx == 4:
                ds_idx = item.get("dataset_idx")
                correct_r = sources_data.get(item.get("raw_id"), {}).get("response", "")
                
                distractors_r = random.sample([r for r in pool_responses[ds_idx] if r != correct_r], 3)
                
                all_choices_r_text = [correct_r] + distractors_r
                random.shuffle(all_choices_r_text)
                
                choices_r = []
                correct_id_r = ""
                for c_idx, c_text in enumerate(all_choices_r_text):
                    c_id = f"opt_{c_idx}"
                    choices_r.append({"value": c_id, "text": c_text})
                    if c_text == correct_r:
                        correct_id_r = c_id
                
                pages.append({
                    "name": f"att_check_page_2_grp_{i}",
                    "elements": [{
                        "type": "radiogroup",
                        "name": "att_2",
                        "title": "Attention Check: What was the AI Assistant's Response in the immediately preceding task?",
                        "isRequired": True,
                        "choices": choices_r
                    }]
                })
                
                pages.append({
                    "name": f"fail_page_2_grp_{i}",
                    "visibleIf": f"{{att_2}} notempty and {{att_2}} <> '{correct_id_r}'",
                    "navigationButtonsVisibility": "hide",
                    "elements": [
                        {
                            "type": "html",
                            "name": "fail_html_2",
                            "html": fail_html
                        }
                    ]
                })

        final_wrapup_page = {
            "name": f"final_wrapup_page_grp_{i}",
            "elements": [
                {
                    "type": "html",
                    "name": "wrapup_msg",
                    "html": "<div style='text-align: center; padding: 40px; font-family: sans-serif;'><h2 style='color: #28a745;'>Survey Complete!</h2><p style='font-size: 16px;'>You have answered all questions. Please click the <b>Complete</b> button below to submit your responses and return to Prolific.</p></div>"
                },
                {
                    "type": "html",
                    "name": "injector",
                    "html": INJECTOR_HTML
                }
            ]
        }
        pages.append(final_wrapup_page)

        survey_json = {
            "title": f"Attribution A/B Test",
            "pages": pages,
            "showPrevButton": False,
            "showProgressBar": True,
            "progressBarType": "questions",  
            "progressBarLocation": "auto",
            "widthMode": "static",
            "width": "1200px"
        }
        
        output_path = os.path.join(humaneval, f"survey_group_{i+1}.json")
        with open(output_path, 'w', encoding='utf-8') as f: 
            json.dump(survey_json, f, indent=2, ensure_ascii=False)
        print(f"Group {i+1} saved with {len(bucket)} questions to {output_path}")

    master_control_html.append("</body></html>")
    control_output_path = os.path.join(humaneval, "survey_control_master.html")
    with open(control_output_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(master_control_html))
    print(f"Master control HTML saved to {control_output_path}")

    test_bucket = random.sample(group_buckets[0], 5)
    test_pages = [generate_prolific_page(), generate_intro_page()]
    
    for item_idx, item in enumerate(test_bucket):
        survey_pages, _ = generate_survey_pages(item, sources_data, scraped_websites)
        test_pages.extend(survey_pages)
        
        if item_idx == 2:
            ds_idx = item.get("dataset_idx")
            correct_q = sources_data.get(item.get("raw_id"), {}).get("query", "")
            
            distractors_q = random.sample([q for q in pool_queries[ds_idx] if q != correct_q], 3)
            all_choices_q_text = [correct_q] + distractors_q
            random.shuffle(all_choices_q_text)
            
            choices_q = []
            correct_id_q = ""
            for c_idx, c_text in enumerate(all_choices_q_text):
                c_id = f"opt_{c_idx}"
                choices_q.append({"value": c_id, "text": c_text})
                if c_text == correct_q:
                    correct_id_q = c_id 
            
            test_pages.append({
                "name": "att_check_page_1_test",
                "elements": [{
                    "type": "radiogroup",
                    "name": "att_1",
                    "title": "Attention Check: What was the User Query in the immediately preceding task?",
                    "isRequired": True,
                    "choices": choices_q
                }]
            })
            
            test_pages.append({
                "name": "fail_page_1_test",
                "visibleIf": f"{{att_1}} notempty and {{att_1}} <> '{correct_id_q}'",
                "navigationButtonsVisibility": "hide",
                "elements": [
                    {
                        "type": "html",
                        "name": "fail_html_1",
                        "html": fail_html
                    }
                ]
            })
        
        if item_idx == 4:
            ds_idx = item.get("dataset_idx")
            correct_r = sources_data.get(item.get("raw_id"), {}).get("response", "")
            
            distractors_r = random.sample([r for r in pool_responses[ds_idx] if r != correct_r], 3)
            all_choices_r_text = [correct_r] + distractors_r
            random.shuffle(all_choices_r_text)
            
            choices_r = []
            correct_id_r = ""
            for c_idx, c_text in enumerate(all_choices_r_text):
                c_id = f"opt_{c_idx}"
                choices_r.append({"value": c_id, "text": c_text})
                if c_text == correct_r:
                    correct_id_r = c_id
            
            test_pages.append({
                "name": "att_check_page_2_test",
                "elements": [{
                    "type": "radiogroup",
                    "name": "att_2",
                    "title": "Attention Check: What was the AI Assistant's Response in the immediately preceding task?",
                    "isRequired": True,
                    "choices": choices_r
                }]
            })
            
            test_pages.append({
                "name": "fail_page_2_test",
                "visibleIf": f"{{att_2}} notempty and {{att_2}} <> '{correct_id_r}'",
                "navigationButtonsVisibility": "hide",
                "elements": [
                    {
                        "type": "html",
                        "name": "fail_html_2",
                        "html": fail_html
                    }
                ]
            })

        final_wrapup_page_test = {
        "name": "final_wrapup_page_test",
        "elements": [
            {
                "type": "html",
                "name": "wrapup_msg_test",
                "html": "<div style='text-align: center; padding: 40px; font-family: sans-serif;'><h2 style='color: #28a745;'>Survey Complete!</h2><p style='font-size: 16px;'>You have answered all questions. Please click the <b>Complete</b> button below to submit your responses and return to Prolific.</p></div>"
            },
            {
                "type": "html",
                "name": "injector_test",
                "html": INJECTOR_HTML
            }
        ]
    }
    test_pages.append(final_wrapup_page_test)

    test_survey_json = {
        "title": "Attribution A/B Test - 5 ITEM TEST",
        "pages": test_pages,
        "showPrevButton": False,
        "showProgressBar": True,
        "progressBarType": "questions",  
        "progressBarLocation": "auto",
        "widthMode": "static",
        "width": "1200px"
    }
    
    test_output_path = os.path.join(humaneval, "survey_test_5_items.json")
    with open(test_output_path, 'w', encoding='utf-8') as f: 
        json.dump(test_survey_json, f, indent=2, ensure_ascii=False)
    print(f"5-item test survey saved to {test_output_path}")

if __name__ == "__main__":
    generate_surveys()