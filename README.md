# ModelLens — Quantization Benchmark Dashboard

Compare original (FP32) vs quantized (INT8) transformer models across latency, accuracy, and size — with AI-generated explanations.

## Results (DistilBERT on i5-1245U CPU)

| Model | FP32 Latency | INT8 Latency | Speedup | Accuracy Drop |
|-------|--------------|--------------|---------|---------------|
| DistilBERT SST-2 | 39.2 ms | 6.3 ms | **6.3x** | 1.5% |

## Architecture

```
User selects model → Benchmark FP32 → Export ONNX → Quantize INT8 → Benchmark INT8 → JSON results → Dashboard + LLM explanation
```

## Tech Stack

| Component | Tool |
|-----------|------|
| Models & Benchmarking | PyTorch, Hugging Face Transformers, Datasets |
| Quantization | ONNX Runtime, Optimum |
| Dashboard | Streamlit, Plotly |
| Explanations | Ollama (local) / TinyLlama (deployed) |
| Deployment | Hugging Face Spaces |

## Quick Start

```bash
# 1. Clone & setup
git clone https://github.com/yourusername/modellens.git
cd modellens
python -m venv .venv && .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Run benchmark (DistilBERT included)
python quantize.py
python benchmark.py

# 3. Launch dashboard
streamlit run app.py
```

## Add Custom Models

**Option 1: Hugging Face Hub** — Paste any text classification model ID in the sidebar (e.g., `cardiffnlp/twitter-roberta-base-sentiment-latest`).

**Option 2: Upload ONNX** — Upload a pre-quantized INT8 `.onnx` file + tokenizer HF ID.

## Project Structure

```
modellens/
├── app.py              # Streamlit dashboard
├── benchmark.py        # FP32 + INT8 benchmarking
├── quantize.py         # ONNX export + INT8 quantization
├── explain.py          # LLM explanation generator
├── models.json         # Predefined model list
├── results/            # Generated JSON results
├── requirements.txt
└── README.md
```

## Deployment (Hugging Face Spaces)

1. Create new Space → Streamlit SDK
2. Push repo (ensure `requirements.txt` has no `bitsandbytes`)
3. In `explain.py`, Ollama is auto-swapped to `transformers.pipeline("text-generation", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")`

## Key Learnings

- ONNX dynamic INT8 quantization: **2-6x CPU speedup** with **<2% accuracy loss** for classification
- CPU-only deployment works — no GPU required
- LLM explanations grounded in actual benchmark numbers (not hallucinated)

## License

MIT