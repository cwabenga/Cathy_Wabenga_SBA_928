# SBA 928: Enhancing Market Research with AI Prompt Engineering

An official Per Scholas Skills-Based Assessment showcasing data-grounded market research prompt engineering, generative fine-tuning of `google/flan-t5-small`, supplementary DistilBERT query routing, and counterfactual bias/fairness evaluation inside a `uv`-managed Python package. Full project files, datasets, and structured export logs can be reviewed in the repository.

## Repository Overview
* **Data & Grounding:** Features the UCI Online Retail dataset slice (`data/uci_online_retail_2010_12_01.csv`), curated prompts, and 72 verified prompt-response splits (`train.jsonl`, `validation.jsonl`, `test.jsonl`).
* **Core Modules (`src/sba_928/`):** Ingestion (`data_preparation.py`), generative fine-tuning (`fine_tuning.py`), prompt engineering and fairness checks (`prompt_and_bias.py`), and pipeline orchestration with a DistilBERT router (`market_research.py`).
* **Artifacts & Configuration:** Exported CSV/JSON metrics stored in `results/` and environment templates via `.env.example`.

## Key Experimental Highlights
1. **Controlled Prompt Improvement:** Grounding prompts in verified UCI Online Retail figures (`£700.57` total revenue, `£63.69` AOV, `51.41%` UK share, `10.0%` cancellation rate) curbed price hallucinations and structured outputs.
2. **Generative Fine-Tuning (`google/flan-t5-small`, 6 Epochs):** Training loss improved from `3.6995` to `0.6541` (validation `2.6647` to `0.1825`), lifting Token-Overlap F1 from `0.3008` to `0.9178` and data-limitation awareness from `8.3%` to `91.7%`.
3. **Supplementary Query Router:** `distilbert-base-uncased` achieved `80.0%` accuracy (`0.8054` Macro F1) across 15 unseen test queries.
4. **Counterfactual Bias & Fairness:** Evaluated skincare and demographic prompts across Urban vs. Rural labels, accounting for dataset regional skews.

## Setup & Execution Instructions

1. **Clone the repository and install dependencies:**
   ```bash
   git clone https://github.com
   cd Cathy_Wabenga_SBA_928
   uv sync
   ```

2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   # Add your GROQ_API_KEY inside .env
   ```

3. **Run the pipeline:**
   ```bash
   uv run sba-928
   ```
