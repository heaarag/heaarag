# Attribution in Practice: A Human-Grounded Evaluation of RAG Citation Methods

This repository contains the official implementation, benchmarking pipeline, and human evaluation framework for our paper: **"Attribution in Practice: A Human-Grounded Evaluation of RAG Citation Methods"**. 

We present a large-scale evaluation of six context attribution methods across five large language models, four datasets, and three evidence selection strategies using a multi-axis framework that combines automated metrics, computational efficiency profiling, and human evaluation (N = 300).

## 📂 Repository Structure

Our pipeline is modularized into four distinct phases, covering everything from the extraction of source sentences to human and LLM-based evaluations.

* **`attribution_phase/`**
    Contains the core implementations of all evaluated context attribution baselines (White-box and Black-box/Perturbation methods). To ensure exact reproducibility, this directory includes integrated versions of the original repositories, utilized largely "as is" with minor modifications for pipeline compatibility:
    * `context_attribution/` (for **AttriBoT**)
    * `context_cite/` (for **ContextCite**)
    * `LAL_Parser/` (for **AttnUnionDep**)
    * `mirage_github/` (for **MIRAGE**)
    * *(Native implementations are also included here).*
* **`evaluation_phase/`**
    Contains the scripts for calculating automated Reference-based metrics (AUPRC, AUROC, NDCG, F1), Reference-free metrics (NLI, BARTScore, LogDrop), and computational efficiency profiling (Runtime, Peak VRAM, OOM Rates).
* **`human_evaluation_phase/`**
    Contains the codebase to generate dynamic, interactive A/B testing surveys via SurveyJS. These templates are designed for deployment on crowdsourcing platforms like Prolific to gather human judgments on *Understandability*, *Usefulness*, *Trust*, and pairwise *Performance*.
* **`llm-as-a-judge_phase/`**
    Contains the vLLM-optimized pipeline for running pairwise LLM-as-a-Judge (LaaJ) evaluations using judge models (e.g., Llama-3.3-70B-Instruct). Our study shows LaaJ strongly correlates (r=0.99) with human judgments.

## ⚙️ Setup and Environments

Instead of a single global environment, dependencies are isolated per phase to prevent version conflicts among the different attribution methods and evaluation models. 

Navigate to the specific phase directory and install its version-critical libraries using its dedicated requirements file (e.g., `requirements_<env_name>.txt`). For example:

    cd attribution_phase
    pip install -r requirements_attribution.txt

*(Note: The `human_evaluation_phase/` contains only structural web generation scripts and does not require a dedicated Python environment).*

### 🚨 Critical Dependency: LAL-Parser (`best_parser.pt`)
If you plan to run the **AttnUnionDep** attribution method, you must download the pre-trained LAL-Parser model weights.
* **Direct Download Link:** [best_parser.pt (Archive.org)](https://archive.org/download/neuraladobe-ucsdparser/best_parser.pt)
* Place the downloaded `best_parser.pt` file directly into the `attribution_phase/` directory (or update the path in your script arguments accordingly).

## 📚 Datasets

Our evaluation spans four diverse long-context question-answering corpora. The original datasets referenced in our study can be accessed via their official repositories:

* **Verifiability Judgments (VJ):** [evaluating-verifiability-in-generative-search-engines](https://github.com/nelson-liu/evaluating-verifiability-in-generative-search-engines)
* **MS MARCO (MS):** [microsoft/msmarco](https://github.com/microsoft/msmarco)
* **ExpertQA (EQA):** [chaitanyamalaviya/ExpertQA](https://github.com/chaitanyamalaviya/ExpertQA)
* **ASQA:** [din0s/asqa (HuggingFace)](https://huggingface.co/datasets/din0s/asqa)

## 🚀 Execution Flow

1. **Attribution Phase:** Run the respective attributor scripts inside the `attribution_phase/` directory. Each script processes the prompt through the target LLMs (Llama-3.1-8B, Mistral-7B, Qwen2.5-7B/32B, Phi-3-Medium) and outputs a JSON containing the continuous token/sentence-level importance scores.
2. **Automated Evaluation:** Navigate to `evaluation_phase/` and run the evaluation pipeline on the generated attribution outputs to compute standard metrics across different selection strategies (Top-1, Top-3, K-Means).
3. **Human Evaluation Generation:** Use the scripts in `human_evaluation_phase/` to sample balanced pairs from your results and generate SurveyJS templates for crowdworker annotation.
4. **LLM-as-a-Judge Arena:** Navigate to `llm-as-a-judge_phase/` to run large-scale pairwise evaluations automatically using vLLM to replicate human preference rankings.