# benchmark.py
import time, json, sys
from pathlib import Path
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from datasets import load_dataset
from sklearn.metrics import accuracy_score

def benchmark_pytorch(model_name: str, batch_size=1, max_length=128):
    device = "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
    model.eval()

    ds = load_dataset("glue", "sst2", split="validation[:200]")
    texts, labels = ds["sentence"], ds["label"]

    latencies, preds = [], []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
        start = time.perf_counter()
        with torch.no_grad():
            logits = model(**inputs).logits
        latencies.append((time.perf_counter() - start) * 1000 / batch_size)
        preds.extend(logits.argmax(-1).cpu().tolist())

    acc = accuracy_score(labels, preds)
    return {
        "model": model_name,
        "latency_ms": round(sum(latencies) / len(latencies), 2),
        "accuracy_pct": round(acc * 100, 2),
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        "size_mb": round(sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6, 1)
    }

def benchmark_onnx(model_path: str, tokenizer_name: str, batch_size=1, max_length=128):
    import onnxruntime as ort
    from transformers import AutoTokenizer
    from datasets import load_dataset
    from sklearn.metrics import accuracy_score
    import numpy as np

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    input_names = [i.name for i in session.get_inputs()]

    ds = load_dataset("glue", "sst2", split="validation[:200]")
    texts, labels = ds["sentence"], ds["label"]

    latencies, preds = [], []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="np")
        ort_inputs = {k: inputs[k] for k in input_names if k in inputs}
        start = time.perf_counter()
        logits = session.run(None, ort_inputs)[0]
        latencies.append((time.perf_counter() - start) * 1000 / batch_size)
        preds.extend(logits.argmax(-1).tolist())

    acc = accuracy_score(labels, preds)
    safe_name = Path(model_path).parent.name
    return {
        "model": safe_name,
        "latency_ms": round(sum(latencies) / len(latencies), 2),
        "accuracy_pct": round(acc * 100, 2),
        "size_mb": round(Path(model_path).stat().st_size / 1e6, 1)
    }

if __name__ == "__main__":
    Path("results").mkdir(exist_ok=True)
    
    # CLI args: model_name onnx_path
    if len(sys.argv) < 3:
        print("Usage: python benchmark.py <model_name> <onnx_path>")
        sys.exit(1)
    
    model_name = sys.argv[1]
    onnx_path = sys.argv[2]
    safe_name = model_name.replace("/", "_")

    print("Benchmarking FP32 PyTorch...")
    res_fp32 = benchmark_pytorch(model_name)
    with open(f"results/{safe_name}_fp32.json", "w") as f:
        json.dump(res_fp32, f, indent=2)
    print(json.dumps(res_fp32, indent=2))

    if Path(onnx_path).exists():
        print("\nBenchmarking INT8 ONNX...")
        res_int8 = benchmark_onnx(onnx_path, model_name)
        with open(f"results/{safe_name}_int8.json", "w") as f:
            json.dump(res_int8, f, indent=2)
        print(json.dumps(res_int8, indent=2))
    else:
        print(f"\nINT8 model not found at {onnx_path}")
        sys.exit(1)