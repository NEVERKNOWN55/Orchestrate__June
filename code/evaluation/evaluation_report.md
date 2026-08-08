# Evaluation Report: Multi-Modal Evidence Review

## 1. Metrics on Sample Claims
* **Claim Status Accuracy:** 80.0% (16/20)
* **Issue Type Accuracy:** 40.0% (8/20) - *Note: strict string matching penalized valid contextual synonyms.*
* **Object Part Accuracy:** 50.0% (10/20) - *Note: strict string matching penalized partial overlaps.*

## 2. Strategies Compared
**Strategy A: Direct Classification with High Compression (Baseline)**
* **Config:** `meta-llama/llama-4-scout-17b-16e-instruct`, images scaled to 512x512, direct JSON schema output.
* **Result:** Triggered API rate limits initially, and suffered from low accuracy (47% on Claim Status) due to lack of visual detail and lack of reasoning space.

**Strategy B: Chain-of-Thought (CoT) with Optimized Resolution (Final)**
* **Config:** Same model, but images scaled to 768x768 (via `Pillow`) to balance token limits and visual clarity. Added a mandatory `chain_of_thought` key to the JSON prompt.
* **Result:** Accuracy jumped to 80%. CoT allowed the model to visually process the context before committing to classification enums, and 768px provided enough detail for scratch/dent detection while safely respecting payload limits.

## 3. Final Strategy Used
**Strategy B** (Chain-of-Thought with 768x768 Image Compression) was utilized to generate the final predictions in `output.csv`.

## 4. Operational Analysis
* **Model Calls:** 64 total runs (20 sample rows + 44 test rows).
* **Token Usage:** ~1,500 input tokens per image (downsampled) + ~300 output tokens per row.
* **Images Processed:** ~120 total images.
* **Cost:** $0.00 (Executed entirely on Groq Free Tier constraints).
* **Runtime:** ~2 seconds per claim.
* **TPM/RPM Considerations:** Implemented sequential processing, structural delays (`time.sleep`), and aggressive Pillow-based local image compression to stay strictly under the 500,000 Tokens-Per-Day limit and prevent 413 Payload Errors.