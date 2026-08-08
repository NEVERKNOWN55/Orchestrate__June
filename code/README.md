# Multi-Modal Evidence Review Engine

## Overview
This solution processes damage claims using a multi-modal AI approach. It validates images, cross-references user claim history, and ensures minimum evidence requirements are met before outputting structured JSON evaluations.

## Architecture & Optimizations
* **Vision Model:** Utilizes `meta-llama/llama-4-scout-17b-16e-instruct` via Groq.
* **Image Pre-processing:** Implements dynamic image compression (resizing to 768px via Pillow) to strictly prevent API 413 payload limits and 400 invalid data errors.
* **Chain of Thought (CoT):** Forces the model to explicitly reason about the image contents prior to outputting classification enums, significantly boosting zero-shot accuracy.
* **Rate Limit Mitigation:** Processes records sequentially to respect token-per-minute (TPM) limits on cloud infrastructure.

## Usage
To generate predictions (from the repo root):
```bash
python code/main.py