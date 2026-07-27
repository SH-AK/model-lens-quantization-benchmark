# explain.py
import json
from pathlib import Path

def build_prompt(fp32_path: str, int8_path: str) -> str:
    fp32 = json.loads(Path(fp32_path).read_text())
    int8 = json.loads(Path(int8_path).read_text())
    
    # Ensure both have size_mb for accurate comparison
    if "size_mb" not in fp32 and "params_m" in fp32:
        fp32["size_mb"] = round(fp32["params_m"] * 4, 1)
        
    return f"""
Compare these benchmark results for DistilBERT sentiment classification:

Original (FP32 PyTorch): {fp32}
Quantized (INT8 ONNX): {int8}

Write 3-4 sentences explaining:
1. What changed in latency, size, and accuracy
2. Why INT8 is faster/smaller
3. Whether the accuracy trade-off is acceptable for production
""".strip()

def generate_explanation(fp32_path: str, int8_path: str) -> str:
    # Local dev: use Ollama
    try:
        import ollama
        prompt = build_prompt(fp32_path, int8_path)
        resp = ollama.generate(model="qwen2.5:0.5b", prompt=prompt)
        return resp["response"].strip()
    except Exception:
        # Fallback: template explanation
        fp32 = json.loads(Path(fp32_path).read_text())
        int8 = json.loads(Path(int8_path).read_text())
        speedup = fp32["latency_ms"] / int8["latency_ms"]
        acc_drop = fp32["accuracy_pct"] - int8["accuracy_pct"]
        fp32_size = fp32.get("size_mb", fp32.get("params_m", 0) * 4)
        int8_size = int8.get("size_mb", 0)
        size_reduction = fp32_size / int8_size if int8_size > 0 else 4.0
        return (
            f"INT8 quantization reduced latency from {fp32['latency_ms']:.1f}ms to {int8['latency_ms']:.1f}ms "
            f"({speedup:.1f}x speedup) and shrunk the model size from {fp32_size:.1f}MB to {int8_size:.1f}MB "
            f"({size_reduction:.1f}x compression) with only {acc_drop:.1f}% accuracy drop. "
            f"The {acc_drop:.1f}% drop is typical for INT8 and usually acceptable for production sentiment classification."
        )

if __name__ == "__main__":
    print(generate_explanation("results/distilbert_fp32.json", "results/distilbert_int8.json"))